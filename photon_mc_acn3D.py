#!/usr/bin/env python3
"""
Photon-transport modeling for 3D-printed alginate/Pt@g-CN hexagonal lattices
(ACN-2 / ACN-4 / ACN-6) using a *pure Python* analog Monte Carlo simulator.

VERSION: STL-COUPON 2MM
-----------------------
This version reads your **actual printed coupon geometries** from the uploaded
`ACN-2.stl`, `ACN-4.stl`, and `ACN-6.stl` files, projects each to the XY plane,
reconstructs the honeycomb wall network (including truncated edge cells), and
**extrudes to 2.0 mm height for photon-transport simulation** (as you just
confirmed: all printed coupons have ~2 mm wall height). The STL files encode a
thin ~0.41 mm shell; we override that in the voxel build so that optical
pathlength matches the experimental constructs used in H₂ evolution tests.

No external Monte Carlo engines (MCX/MMC, MMCLAB, pyxopto) are used. Everything
runs in pure Python + NumPy. Accuracy is *qualitative* (suitable for manuscript
figures, trend analysis, and discussion) rather than high-precision dosimetry.

Key capabilities
----------------
• Load & voxelize full coupon footprints from STL (honeycomb tiling auto-derived).
• Extrude to user-settable height (default 2.0 mm) irrespective of STL Z.
• Monte Carlo photon walk with absorption & scattering (Henyey–Greenstein).
• Depth-resolved absorbed weight profiles; overlay vs. experimental H₂ rates.
• Lightweight plotting that does not require pyvista or trimesh (beyond STL read).

Command-line examples
---------------------
# Run all geometries using STL footprints, 2 mm height, 100k photons each
python photon_mc_acn.py --use_stl --photons 100000 --vox_um 75

# Run only ACN-4 at finer voxels & more photons
python photon_mc_acn.py --use_stl --geom ACN-4 --photons 250000 --vox_um 50

# Run parametric single ideal hex cell (fallback, ignore STL)
python photon_mc_acn.py --geom ACN-4 --vox_um 25 --single_cell

-------------------------------------------------------------------------------
"""

from __future__ import annotations
from pathlib import Path
import argparse, sys, math, gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional imports ------------------------------------------------------------
try:
    import shapely.geometry as sgeom
    import shapely.prepared as sprepared
    import shapely.ops as sops
    HAS_SHAPELY = True
except Exception:  # pragma: no cover
    HAS_SHAPELY = False

try:
    import trimesh
    HAS_TRIMESH = True
except Exception:  # pragma: no cover
    HAS_TRIMESH = False

# =============================================================================
# Monte Carlo engine (analog, voxel-domain)
# =============================================================================
class PythonMC:
    """Minimal analog Monte Carlo photon transport in a voxel domain.

    Parameters
    ----------
    volume : (nx,ny,nz) uint8 array
        Integer material ID per voxel (0=background, 1=material, ...).
    voxel_size_cm : float
        Edge length of a voxel in cm.
    media_props : list of dict
        media_props[i] = {"mua":cm^-1, "mus":cm^-1, "g":float, "n":float}.
    seed : int | None
        RNG seed.
    max_steps : int
        Safety cap on photon steps.
    weight_threshold, russian_roulette_chance : floats
        Standard roulette termination control.

    Notes
    -----
    • Fresnel reflection/refraction ignored (index mismatch small in hydrated gels).
    • Absorption deposited at collision events proportional to µa/µt.
    • Pathlength tally recorded (weight × step).
    • Intended for *relative* comparisons across geometries.
    """
    def __init__(self, volume, voxel_size_cm, media_props,
                 seed=None, max_steps=10000, weight_threshold=1e-4,
                 russian_roulette_chance=0.1):
        self.volume = np.asarray(volume, dtype=np.uint8)
        self.voxel_size_cm = float(voxel_size_cm)
        self.media_props = media_props
        self.rng = np.random.default_rng(seed)
        self.max_steps = int(max_steps)
        self.weight_threshold = float(weight_threshold)
        self.russian_roulette_chance = float(russian_roulette_chance)

        self.absorption = np.zeros_like(self.volume, dtype=np.float64)
        self.pathlength = np.zeros_like(self.volume, dtype=np.float64)

        self._sx, self._sy, self._sz = self.volume.shape
        self._inv_vs = 1.0 / self.voxel_size_cm

    # ------------------------------------------------------------------ utils
    def _in_bounds(self, ix, iy, iz):
        return ((0 <= ix < self._sx) and (0 <= iy < self._sy) and (0 <= iz < self._sz))

    def _props(self, ix, iy, iz):
        return self.media_props[self.volume[ix, iy, iz]]

    # ---------------------------------------------------------------- scatter
    def _hg(self, g: float):
        u = self.rng.random()
        if abs(g) < 1e-12:
            cost = 2.0 * u - 1.0
        else:
            s = (1 - g * g) / (1 - g + 2 * g * u)
            cost = (1 + g * g - s * s) / (2 * g)
            cost = float(np.clip(cost, -1.0, 1.0))
        sint = math.sqrt(max(0.0, 1.0 - cost * cost))
        phi = 2.0 * math.pi * self.rng.random()
        return cost, sint, phi

    def _scatter(self, g, ux, uy, uz):
        cost, sint, phi = self._hg(g)
        cphi = math.cos(phi); sphi = math.sin(phi)
        if abs(uz) > 0.9999:  # near-polar
            nx = sint * cphi
            ny = sint * sphi
            nz = math.copysign(cost, uz)
        else:
            denom = math.sqrt(max(1e-16, 1 - uz * uz))
            nx = (sint * (ux * uz * cphi - uy * sphi) / denom) + ux * cost
            ny = (sint * (uy * uz * cphi + ux * sphi) / denom) + uy * cost
            nz = (-sint * cphi * denom) + uz * cost
        # normalize
        norm = math.sqrt(nx*nx + ny*ny + nz*nz)
        return nx/norm, ny/norm, nz/norm

    # --------------------------------------------------------------- launching
    def _launch(self, bounds=None):
        """Launch photon uniformly across top surface (z=0), direction +z."""
        if bounds is None:
            xmin = 0.0; xmax = self._sx * self.voxel_size_cm
            ymin = 0.0; ymax = self._sy * self.voxel_size_cm
        else:
            xmin, xmax, ymin, ymax = bounds
        x = self.rng.uniform(xmin, xmax)
        y = self.rng.uniform(ymin, ymax)
        z = 0.0
        return np.array([x, y, z], dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)

    # --------------------------------------------------------------- transport
    def run(self, nphotons: int, launch_bounds=None):
        vs = self.voxel_size_cm; inv_vs = self._inv_vs
        for _ in range(int(nphotons)):
            pos, dirv = self._launch(launch_bounds)
            ux, uy, uz = dirv
            w = 1.0; steps = 0
            while w > 0.0 and steps < self.max_steps:
                steps += 1
                ix = int(pos[0] * inv_vs)
                iy = int(pos[1] * inv_vs)
                iz = int(pos[2] * inv_vs)
                if not self._in_bounds(ix, iy, iz):
                    break  # escaped domain
                props = self._props(ix, iy, iz)
                mua = props['mua']; mus = props['mus']; g = props['g']
                mu_t = mua + mus
                if mu_t <= 0.0:
                    # non-participating medium: hop out
                    pos += np.array([ux, uy, uz]) * 1e6 * vs
                    continue
                # sample exponential free path
                s = -math.log(self.rng.random()) / mu_t
                pos += s * np.array([ux, uy, uz])
                # pathlength tally (approx assign to starting voxel)
                self.pathlength[ix, iy, iz] += s * w
                # absorb
                absorb = w * (mua / mu_t)
                if absorb > 0.0:
                    self.absorption[ix, iy, iz] += absorb
                w -= absorb
                # russian roulette
                if w < self.weight_threshold:
                    if self.rng.random() <= self.russian_roulette_chance:
                        w /= self.russian_roulette_chance
                    else:
                        break
                # scatter
                ux, uy, uz = self._scatter(g, ux, uy, uz)
        return self.absorption, self.pathlength


# =============================================================================
# Geometry utilities
# =============================================================================

def _single_hex_outer(pitch_mm: float):
    """Return *outer* flat-top hex polygon with vertical face-to-face = pitch_mm."""
    R = pitch_mm / math.sqrt(3.0)  # circumradius to vertex in x-direction
    ang = np.linspace(0, 2*math.pi, 7)[:-1]
    return sgeom.Polygon([(R*math.cos(a), R*math.sin(a)) for a in ang])


def build_single_hex_ring_volume(pitch_mm: float, wall_mm: float, height_mm: float,
                                 voxel_pitch_um: float):
    """Analytic *single* hollow hex ring voxel grid (fallback when no STL)."""
    outer = _single_hex_outer(pitch_mm)
    inner = outer.buffer(-wall_mm, join_style=2)
    ring = outer.difference(inner)
    vox_mm = voxel_pitch_um / 1000.0
    minx, miny, maxx, maxy = ring.bounds
    sx = int(np.ceil((maxx - minx) / vox_mm))
    sy = int(np.ceil((maxy - miny) / vox_mm))
    sz = int(np.ceil(height_mm / vox_mm))
    xs = minx + (np.arange(sx) + 0.5) * vox_mm
    ys = miny + (np.arange(sy) + 0.5) * vox_mm
    prep = sprepared.PreparedGeometry(ring)
    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if prep.contains(sgeom.Point(x, y)):
                volume[i, j, :] = 1
    vox_cm = vox_mm / 10.0
    return volume, vox_cm, np.asarray(outer.exterior.coords), np.asarray(inner.exterior.coords)


# ---- STL coupon voxelization ------------------------------------------------

def _mesh_xy_union(mesh: 'trimesh.Trimesh'):
    """Project mesh faces to XY plane and unary-union into a 2D material polygon."""
    verts = mesh.vertices
    polys = []
    for tri in mesh.faces:
        pts = verts[tri][:, :2]
        poly = sgeom.Polygon(pts)
        if poly.is_valid and not poly.is_empty:
            polys.append(poly)
    return sops.unary_union(polys)


def build_coupon_from_stl(stl_path: Path, height_mm: float, voxel_pitch_um: float):
    """Voxelize *full coupon footprint* from STL and extrude to height_mm.

    The STL thickness is ignored; we use the 2D projection and specified height.
    Returns: volume, vox_cm, outer_xy, list_inner_xy
    """
    if not HAS_TRIMESH:
        raise RuntimeError("trimesh required for --use_stl mode")
    mesh = trimesh.load_mesh(str(stl_path), process=False)
    plate_poly = _mesh_xy_union(mesh)  # Polygon w/ holes (honeycomb voids)
    vox_mm = voxel_pitch_um / 1000.0
    minx, miny, maxx, maxy = plate_poly.bounds
    sx = int(np.ceil((maxx - minx) / vox_mm))
    sy = int(np.ceil((maxy - miny) / vox_mm))
    sz = int(np.ceil(height_mm / vox_mm))
    xs = minx + (np.arange(sx) + 0.5) * vox_mm
    ys = miny + (np.arange(sy) + 0.5) * vox_mm
    prep = sprepared.PreparedGeometry(plate_poly)
    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    pt = sgeom.Point
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if prep.contains(pt(x, y)):
                volume[i, j, :] = 1
    vox_cm = vox_mm / 10.0
    outer_xy = np.asarray(plate_poly.exterior.coords)
    inner_list = [np.asarray(r.coords) for r in plate_poly.interiors]
    return volume, vox_cm, outer_xy, inner_list


# =============================================================================
# Optical data handling
# =============================================================================

def extract_mu_a_from_csv(csv_path: Path, lambda_nm: float) -> float:
    """Interpolate µa (cm⁻¹) at wavelength from uploaded CSV spectrum."""
    df = pd.read_csv(csv_path)
    wl = pd.to_numeric(df[df.columns[0]], errors="coerce").to_numpy()
    mu_a_col = None
    for c in df.columns:
        lc = c.lower()
        if "alpha" in lc or "mua" in lc or "mu_a" in lc:
            mu_a_col = c; break
    if mu_a_col is None:
        raise ValueError("No µa column found in CSV.")
    mu = pd.to_numeric(df[mu_a_col], errors="coerce").to_numpy()
    return float(np.interp(lambda_nm, wl, mu, left=mu[0], right=mu[-1]))


# =============================================================================
# Plotting utilities
# =============================================================================
from matplotlib.patches import Polygon as MplPolygon


def plot_triptych(tag, absorption, vox_cm, fig_path, h2_df,
                  outer_xy=None, inner_list=None, title_a="Coupon Footprint"):
    """Generate 3‑panel figure: geometry, absorption slice, experimental H₂."""
    nz = absorption.shape[2]; mid = nz // 2
    plt.figure(figsize=(12, 4))

    # -- A: geometry ---------------------------------------------------------
    ax1 = plt.subplot(1, 3, 1)
    if outer_xy is not None:
        ax1.add_patch(MplPolygon(outer_xy[:, :2], closed=True,
                                 facecolor="lightsteelblue", edgecolor="k", lw=0.8))
        if inner_list:
            for inner_xy in inner_list:
                ax1.add_patch(MplPolygon(inner_xy[:, :2], closed=True,
                                         facecolor="white", edgecolor="k", lw=0.5))
        ax1.set_aspect("equal")
        ax1.set_xlabel("x (mm)"); ax1.set_ylabel("y (mm)")
        ax1.set_title(f"A: {title_a}")
        ax1.set_xlim(outer_xy[:,0].min(), outer_xy[:,0].max())
        ax1.set_ylim(outer_xy[:,1].min(), outer_xy[:,1].max())
    else:
        ax1.text(0.5, 0.5, "Geometry", ha="center", va="center")
        ax1.axis("off")

    # -- B: absorption slice -------------------------------------------------
    ax2 = plt.subplot(1, 3, 2)
    a_slice = absorption[:, :, mid].T
    vmax = np.percentile(a_slice[a_slice > 0], 99) if np.any(a_slice > 0) else 1.0
    extent = [0, absorption.shape[0]*vox_cm*10, 0, absorption.shape[1]*vox_cm*10]  # mm
    im = ax2.imshow(a_slice, vmin=0, vmax=vmax, cmap="inferno", extent=extent,
                    origin="lower", aspect="equal")
    ax2.set_title("B: Absorbed Weight (mid-Z)")
    ax2.set_xlabel("x (mm)"); ax2.set_ylabel("y (mm)")
    plt.colorbar(im, ax=ax2, shrink=0.7, label="Absorbed weight (arb.)")

    # -- C: experimental H₂ --------------------------------------------------
    ax3 = plt.subplot(1, 3, 3)
    sub = h2_df[h2_df.geom == tag]
    if not sub.empty:
        ax3.plot(sub.thick_mm, sub.rate, "o-", label="H₂ rate")
    ax3.set_xlabel("Thickness (mm)"); ax3.set_ylabel("H₂ rate (µmol h⁻¹)")
    ax3.set_title("C: Experimental Results")
    ax3.grid(True, ls="--", alpha=0.6); ax3.legend()

    plt.suptitle(tag, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(fig_path, dpi=300); plt.close()
    print(f"   ✔ Figure saved → {fig_path}")


def overlay_absorption(fig_name, absorbed_summary, h2_df):
    plt.figure(figsize=(6, 5))
    for tag, (thick_mm, cum_abs) in absorbed_summary.items():
        if np.max(cum_abs) > 0:
            plt.plot(thick_mm, cum_abs / np.max(cum_abs), "-", label=f"{tag} Sim Abs.")
        sub = h2_df[h2_df.geom == tag]
        if not sub.empty:
            vals = sub.rate / sub.rate.max()
            plt.scatter(sub.thick_mm, vals, s=60, edgecolors="k", label=f"{tag} Expt H₂")
    plt.xlabel("Thickness (mm)"); plt.ylabel("Normalized Value")
    plt.title("Simulated Absorption vs. Experimental H₂ Rate")
    plt.grid(True, ls="--", alpha=0.6); plt.legend()
    plt.tight_layout(); plt.savefig(fig_name, dpi=300); plt.close()
    print(f"✔ Overlay figure saved → {fig_name}")


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Pure-Python photon transport in 3D-printed ACN honeycomb coupons.")
    ap.add_argument("--lambda_nm", type=float, default=474.0, help="Wavelength for µa interpolation (nm).")
    ap.add_argument("--photons", type=int, default=100000, help="Number of photons to launch per geometry.")
    ap.add_argument("--vox_um", type=float, default=75.0, help="Voxel pitch (µm). Larger = faster.")
    ap.add_argument("--mu_s", type=float, default=10.0, help="Scattering coefficient µs (cm⁻¹).")
    ap.add_argument("--g", type=float, default=0.90, help="Scattering anisotropy g.")
    ap.add_argument("--n", type=float, default=1.34, help="Refractive index (unused; placeholder).")
    ap.add_argument("--height_mm", type=float, default=2.0, help="Extruded coupon height (mm).")
    ap.add_argument("--geom", type=str, default="ALL", help="Specific geometry (ACN-2, ACN-4, ACN-6) or ALL.")
    ap.add_argument("--use_stl", action="store_true", help="Use uploaded STL coupon footprints (recommended).")
    ap.add_argument("--single_cell", action="store_true", help="Simulate a single analytic hex ring (ignore STL).")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed.")
    ap.add_argument("--outdir", type=Path, default=Path("."), help="Output directory.")
    args = ap.parse_args()

    outdir = args.outdir; outdir.mkdir(parents=True, exist_ok=True)

    # Data paths (user uploads)
    data_dir = Path("/Users/aof_mac/Desktop/3DMC")  # adjust if needed
    mua_csv_path = data_dir / "absorption_coefficient_spectrum.csv"
    h2_csv_path = data_dir / "H2_rate_vs_thickness.csv"
    stl_paths = {
        "ACN-2": data_dir / "ACN-2.stl",
        "ACN-4": data_dir / "ACN-4.stl",
        "ACN-6": data_dir / "ACN-6.stl",
    }

    # geometry parameters (nominal pitch; wall thickness used only for single-cell mode)
    hex_pitch_mm = {"ACN-2": 2.0, "ACN-4": 4.0, "ACN-6": 6.0}
    hex_wall_mm = 0.20

    print("="*72)
    print("Pure Python Photon Transport Simulation (STL coupon mode)")
    print("="*72)

    # 1. µa extraction -------------------------------------------------------
    mu_a_val = extract_mu_a_from_csv(mua_csv_path, args.lambda_nm)
    print(f"[µa] {args.lambda_nm:.1f} nm → µa = {mu_a_val:.2f} cm⁻¹")

    # 2. Load H₂ dataset -----------------------------------------------------
    h2_df = pd.read_csv(h2_csv_path)

    # Which geometries? ------------------------------------------------------
    tags = [t for t in ("ACN-2","ACN-4","ACN-6") if args.geom in ("ALL", t)]

    absorbed_summary = {}

    for tag in tags:
        print(f"\n[▶] Processing {tag}")
        if args.use_stl and HAS_TRIMESH and HAS_SHAPELY and stl_paths[tag].exists():
            volume, vox_cm, outer_xy, inner_list = build_coupon_from_stl(
                stl_paths[tag], height_mm=args.height_mm, voxel_pitch_um=args.vox_um)
            title_a = "Coupon Footprint (from STL)"
        else:
            # fallback: single analytic ring (NOT tiled)
            print("   (fallback: analytic single-cell ring; STL unavailable or --use_stl not set)")
            volume, vox_cm, outer_xy, inner_xy = build_single_hex_ring_volume(
                pitch_mm=hex_pitch_mm[tag], wall_mm=hex_wall_mm,
                height_mm=args.height_mm, voxel_pitch_um=args.vox_um)
            inner_list = [inner_xy]; title_a = "Unit Cell"

        print(f"   Voxel grid: {volume.shape} vox | voxel={args.vox_um:.0f} µm | height={args.height_mm:.2f} mm")

        # optical props ------------------------------------------------------
        props_air = {"mua": 0.0, "mus": 0.0, "g": 1.0, "n": 1.0}
        props_mat = {"mua": mu_a_val, "mus": args.mu_s, "g": args.g, "n": args.n}
        media = [props_air, props_mat]

        # Monte Carlo --------------------------------------------------------
        mc = PythonMC(volume=volume, voxel_size_cm=vox_cm, media_props=media, seed=args.seed)
        absorption, pathlength = mc.run(args.photons)

        # Depth‑resolved absorption -----------------------------------------
        abs_z = absorption.sum(axis=(0,1))
        cum_abs_z = np.cumsum(abs_z)
        thick_mm = (np.arange(1, volume.shape[2]+1)) * vox_cm * 10.0
        absorbed_summary[tag] = (thick_mm, cum_abs_z)

        # Plot per‑geometry triptych ----------------------------------------
        fig_path = outdir / f"{tag}_python_mc_triptych.png"
        plot_triptych(tag, absorption, vox_cm, fig_path, h2_df,
                      outer_xy=outer_xy, inner_list=inner_list, title_a=title_a)

        # cleanup ------------------------------------------------------------
        del volume, absorption, pathlength; gc.collect()

    # Overlay comparison -----------------------------------------------------
    ov_path = outdir / "ACN_python_mc_overlay.png"
    overlay_absorption(ov_path, absorbed_summary, h2_df)

    print("\nDone.")


if __name__ == "__main__":
    main()
#Run all geometries (ACN-2, ACN-4, ACN-6) with the real STL coupons, 2 mm height, 75 µm voxels, 50k photons each:
#python photon_mc_acn3D.py --mode stl --photons 50000 --vox_um 75
#Higher accuracy (finer voxels, more photons):
#python photon_mc_acn.py --mode stl --photons 200000 --vox_um 50 --mu_s 12 --g 0.9
#Single geometry run (ACN-4 only):
#python photon_mc_acn.py --mode stl --geom ACN-4 --photons 100000 --vox_um 50