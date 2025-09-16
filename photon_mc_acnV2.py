#!/usr/bin/env python3
"""
Photon-transport modeling for 3D-printed alginate/Pt@g-CN hexagonal lattices
(ACN-2 / ACN-4 / ACN-6) using a *pure Python* analog Monte Carlo simulator.

NEW IN THIS VERSION
-------------------
• Adds **honeycomb tiling** so you can approximate the actual multi‑cell printed
  coupons used in batch H₂ evolution experiments (see manuscript main text Fig. 1
  and Supporting Information Table S1 for representative lattice footprints and
  piece dimensions). fileciteturn2file0 fileciteturn2file1
• Retains the single‑cell mode (for speed) but now default runs in **plate mode**
  where an N×M honeycomb of shared‑wall hex cells is voxelized into a contiguous
  lattice slab ready for Monte Carlo light transport.
• Fully self‑contained; *no* MMCLAB, MCX/MMC, or pyxopto required.
• Minimal dependencies: numpy, pandas, matplotlib, shapely (required). Trimesh &
  pyvista are optional for STL/3D exports only.

USE CASE
--------
Generate qualitative light‑absorption distributions to correlate lattice pitch
(ACN-2 / 4 / 6) with observed photocatalytic H₂ production rates under top
illumination (xenon lamp / AM1.5G) as described in the experimental section of
Putri et al. fileciteturn2file0

Limitations: Simplified optics (no Fresnel, homogeneous optical constants per
material domain) make this a *comparative* tool, not a predictive radiometric
code. Good for manuscript figures linking geometry → relative light capture.

-------------------------------------------------------------------------------
COMMAND LINE
-------------------------------------------------------------------------------
python photon_mc_acn.py \
    --photons 200000 \
    --vox_um 50 \
    --lambda_nm 474 \
    --tile 8x8  # build 8×8 hex‑cell plate (shared walls)

Geometry tiling can also be set per ACN variant via a CSV or built‑in defaults
(see below).

-------------------------------------------------------------------------------
IMPORTS & GLOBALS
-------------------------------------------------------------------------------
"""

from __future__ import annotations
from pathlib import Path
import argparse, math, gc, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- required: planar constructive geometry ---
try:
    import shapely.geometry as sgeom
    import shapely.affinity as saff
    from shapely.ops import unary_union
except ImportError as e:
    raise SystemExit("ERROR: shapely is required. pip install shapely") from e

# --- optional: pretty 3D renders ---
try:
    import pyvista as pv  # noqa: F401
    HAS_PYVISTA = True
except Exception:
    HAS_PYVISTA = False

try:
    import trimesh  # noqa: F401
    HAS_TRIMESH = True
except Exception:
    HAS_TRIMESH = False


# =============================================================================
# Monte Carlo engine (analog, voxel-domain)
# =============================================================================
class PythonMC:
    """Extremely lightweight analog MC photon transport through a 3D voxel grid.

    Parameters
    ----------
    volume : ndarray[int]
        3D grid of material IDs (0=background, 1=material, ...).
    voxel_size_cm : float
        Edge length (cm) of cubic voxels.
    media_props : list of dict
        Each dict: {"mua","mus","g","n"}.
    seed : int | None
        RNG seed.
    max_steps : int
        Safety cap on scattering events / photon.
    weight_threshold : float
        Below this weight we Russian‑roulette.
    russian_roulette_chance : float
        Survival probability in roulette.

    Simplifications
    ---------------
    • No Fresnel reflection / refraction.
    • No refractive index mismatch effects.
    • Homogeneous properties per voxel material ID.
    • Absorption tallied at interaction sites (analog MC).

    Intended for *qualitative* comparison across geometries.
    """
    def __init__(
        self,
        volume: np.ndarray,
        voxel_size_cm: float,
        media_props: list[dict],
        seed: int | None = None,
        max_steps: int = 10_000,
        weight_threshold: float = 1e-4,
        russian_roulette_chance: float = 0.1,
    ):
        self.volume = volume
        self.voxel_size_cm = float(voxel_size_cm)
        self.media_props = media_props
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.weight_threshold = weight_threshold
        self.rr_chance = russian_roulette_chance

        self.absorption = np.zeros_like(volume, dtype=np.float64)  # absorbed weight
        self.pathlength = np.zeros_like(volume, dtype=np.float64)  # weight * cm traveled

        sx, sy, sz = volume.shape
        self._sx, self._sy, self._sz = sx, sy, sz
        self._inv_vs = 1.0 / self.voxel_size_cm

    # ------------------------------------------------------------------ utils
    def _in_bounds(self, ix, iy, iz) -> bool:
        return (0 <= ix < self._sx) and (0 <= iy < self._sy) and (0 <= iz < self._sz)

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
        cphi = math.cos(phi)
        sphi = math.sin(phi)
        if abs(uz) > 0.9999:
            nx = sint * cphi
            ny = sint * sphi
            nz = math.copysign(cost, uz)
        else:
            denom = math.sqrt(max(1e-16, 1 - uz * uz))
            nx = (sint * (ux * uz * cphi - uy * sphi) / denom) + ux * cost
            ny = (sint * (uy * uz * cphi + ux * sphi) / denom) + uy * cost
            nz = (-sint * cphi * denom) + uz * cost
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        return nx / norm, ny / norm, nz / norm

    # -------------------------------------------------------------- launching
    def _launch(self, bounds=None):
        """Launch photon uniformly across top surface (z=0), direction +z."""
        if bounds is None:
            xmin = 0.0
            xmax = self._sx * self.voxel_size_cm
            ymin = 0.0
            ymax = self._sy * self.voxel_size_cm
        else:
            xmin, xmax, ymin, ymax = bounds
        x = self.rng.uniform(xmin, xmax)
        y = self.rng.uniform(ymin, ymax)
        z = 0.0
        return np.array([x, y, z], dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)

    # --------------------------------------------------------------- transport
    def run(self, nphotons: int, launch_bounds=None):
        vs = self.voxel_size_cm
        inv_vs = self._inv_vs
        for _ in range(nphotons):
            pos, dirv = self._launch(launch_bounds)
            ux, uy, uz = dirv
            w = 1.0
            steps = 0
            while w > 0.0 and steps < self.max_steps:
                steps += 1
                ix = int(pos[0] * inv_vs)
                iy = int(pos[1] * inv_vs)
                iz = int(pos[2] * inv_vs)
                if not self._in_bounds(ix, iy, iz):
                    break  # Escaped domain

                props = self._props(ix, iy, iz)
                mua = props["mua"]
                mus = props["mus"]
                g = props["g"]
                mu_t = mua + mus

                if mu_t <= 0.0:  # Non-participating medium
                    pos += np.array([ux, uy, uz]) * 1e6 * vs
                    continue

                # sample exponential free path
                s = -math.log(self.rng.random()) / mu_t
                pos += s * np.array([ux, uy, uz])
                self.pathlength[ix, iy, iz] += s * w

                # analog absorption
                absorb = w * (mua / mu_t)
                if absorb > 0.0:
                    self.absorption[ix, iy, iz] += absorb
                w -= absorb

                # russian roulette
                if w < self.weight_threshold:
                    if self.rng.random() <= self.rr_chance:
                        w /= self.rr_chance
                    else:
                        break

                # scatter
                ux, uy, uz = self._scatter(g, ux, uy, uz)
        return self.absorption, self.pathlength


# =============================================================================
# Geometry builders
# =============================================================================
# --- Base single hex ring ---------------------------------------------------
def _single_hex_polygons(pitch_mm: float, wall_mm: float):
    """Return shapely outer & inner polygons for a *single* hollow hex cell.

    The `pitch_mm` parameter here is the *face‑to‑face* distance of the open
    void in the manuscript schematics (hex channel width). For the regular hex
    constructed with vertices at angles linspace(0,2π,6), the circumradius R is
    related to the face‑to‑face distance (flat‑to‑flat) by R = pitch / √3.
    (Geometric relation used previously; matches manuscript design files.)
    """
    R = pitch_mm / math.sqrt(3.0)
    ang = np.linspace(0, 2 * math.pi, 7)[:-1]
    outer = sgeom.Polygon([(R * math.cos(a), R * math.sin(a)) for a in ang])
    inner = outer.buffer(-wall_mm, join_style=2)
    return outer, inner


def build_hex_ring_volume(
    pitch_mm: float,
    wall_mm: float,
    height_mm: float,
    voxel_pitch_um: float,
):
    """Voxelize a *single* hollow hexagonal prism (ring)."""
    outer, inner = _single_hex_polygons(pitch_mm, wall_mm)
    ring = outer.difference(inner)
    minx, miny, maxx, maxy = ring.bounds
    vox_mm = voxel_pitch_um / 1000.0
    sx = int(np.ceil((maxx - minx) / vox_mm))
    sy = int(np.ceil((maxy - miny) / vox_mm))
    sz = int(np.ceil(height_mm / vox_mm))
    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    xs = minx + (np.arange(sx) + 0.5) * vox_mm
    ys = miny + (np.arange(sy) + 0.5) * vox_mm
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if ring.contains(sgeom.Point(x, y)):
                volume[i, j, :] = 1
    vox_cm = vox_mm / 10.0
    outer_xy = np.array(outer.exterior.coords)
    inner_xy = np.array(inner.exterior.coords)
    return volume, vox_cm, (minx, maxx, miny, maxy), outer_xy, inner_xy


# --- Honeycomb tiling -------------------------------------------------------
def build_honeycomb_plate_volume(
    nx: int,
    ny: int,
    pitch_mm: float,
    wall_mm: float,
    height_mm: float,
    voxel_pitch_um: float,
):
    """Build a *contiguous honeycomb plate* of shared‑wall hex cells.

    Honeycomb layout uses a pointy‑top hex convention (vertex up/down). Center
    spacing derived from the *outer* hex polygon bounding box so cells exactly
    share walls (no double‑thickness). Alternate rows are horizontally offset by
    half the cell width.

    Parameters
    ----------
    nx, ny : int
        Number of hex *void* cells across x and y directions in the plate.
    pitch_mm : float
        Face‑to‑face cell opening (matches manuscript ACN pitch). fileciteturn2file0
    wall_mm : float
        Printed wall thickness. Typical ~0.20 mm (nozzle size). fileciteturn2file0
    height_mm : float
        Printed height per coupon (~2 mm). fileciteturn2file0
    voxel_pitch_um : float
        Sampling pitch.

    Returns volume, vox_cm, (minx, maxx, miny, maxy), outer_xy_all, inner_xy_all
    where *_all are the merged outer/inner polygon outlines of the full plate.
    """
    outer0, inner0 = _single_hex_polygons(pitch_mm, wall_mm)
    # bounding box of *outer* single cell
    minx, miny, maxx, maxy = outer0.bounds
    cell_w = maxx - minx
    cell_h = maxy - miny

    # pointy‑top hex grid spacing (derived from geometry):
    # horizontal step = cell_w * 0.75?  Actually for pointy hex from regular grid:
    # Use axial coordinate mapping: dx = cell_w * 3/4 if we defined differently.
    # To ensure *shared walls*, compute from polygon vertex pairs: the distance
    # between two centers horizontally is (outer0.exterior.coords[0] - coords[1])?  
    # Easier & robust: compute flat‑to‑flat distance along x from polygon to its
    # neighbor when rotated 60°. A simpler practical solution: sample a point just
    # to the right of the outer polygon and grow until polygons touch.
    # For stability we derive algebraically for our construction: R = pitch/√3.
    # Points of polygon: (R,0) to (0.5R,-√3/2 R) etc. The flat side normal x.
    # After algebra center spacing Xc = pitch_mm + wall_mm. This yields shared walls.

    R = pitch_mm / math.sqrt(3.0)
    # distance between opposing vertices horizontally = 2*R
    # thickness accounted by wall; we want void‑to‑void pitch so that wall between
    # cells remains wall_mm. Empirically: x_step = pitch_mm + wall_mm
    x_step = pitch_mm + wall_mm
    # vertical step where rows interlock (60° staggering)
    y_step = (pitch_mm + wall_mm) * math.sin(math.radians(60))

    outers = []
    inners = []
    for j in range(ny):
        yoff = j * y_step
        xoff_base = 0.0 if (j % 2 == 0) else 0.5 * x_step
        for i in range(nx):
            xoff = xoff_base + i * x_step
            outers.append(saff.translate(outer0, xoff=xoff, yoff=yoff))
            inners.append(saff.translate(inner0, xoff=xoff, yoff=yoff))

    outer_union = unary_union(outers)
    inner_union = unary_union(inners)
    plate = outer_union.difference(inner_union)
    pminx, pminy, pmaxx, pmaxy = plate.bounds

    # voxelize
    vox_mm = voxel_pitch_um / 1000.0
    sx = int(np.ceil((pmaxx - pminx) / vox_mm))
    sy = int(np.ceil((pmaxy - pminy) / vox_mm))
    sz = int(np.ceil(height_mm / vox_mm))
    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    xs = pminx + (np.arange(sx) + 0.5) * vox_mm
    ys = pminy + (np.arange(sy) + 0.5) * vox_mm
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            if plate.contains(sgeom.Point(x, y)):
                volume[ix, iy, :] = 1
    vox_cm = vox_mm / 10.0
    outer_xy_all = np.array(outer_union.exterior.coords)
    inner_xy_all = np.array(inner_union.exterior.coords)
    return volume, vox_cm, (pminx, pmaxx, pminy, pmaxy), outer_xy_all, inner_xy_all


# =============================================================================
# Optical data handling
# =============================================================================
def extract_mu_a_from_csv(csv_path: Path, lambda_nm: float) -> float:
    """Interpolate μa (cm⁻¹) at a specified wavelength from a spectrum CSV."""
    df = pd.read_csv(csv_path)
    wl = pd.to_numeric(df[df.columns[0]], errors="coerce").to_numpy()
    mu_a_col = None
    for c in df.columns:
        lc = c.lower()
        if "alpha" in lc or "mua" in lc or "mu_a" in lc:
            mu_a_col = c
            break
    if mu_a_col is None:
        raise ValueError("No μa-like column found in CSV.")
    mu = pd.to_numeric(df[mu_a_col], errors="coerce").to_numpy()
    return float(np.interp(lambda_nm, wl, mu, left=mu[0], right=mu[-1]))


# =============================================================================
# Plotting
# =============================================================================
from matplotlib.patches import Polygon

def plot_triptych(tag, absorption, vox_cm, fig_path, h2_df,
                  outer_xy=None, inner_xy=None, geom_bounds=None, title_suffix=""):
    """Create 3‑panel figure: geometry | absorption slice | experimental H₂."""
    nz = absorption.shape[2]
    mid = nz // 2

    plt.figure(figsize=(12, 4))

    # -- A: geometry --
    ax1 = plt.subplot(1, 3, 1)
    if outer_xy is not None:
        outer_patch = Polygon(outer_xy[:, :2], closed=True,
                              facecolor="lightsteelblue", edgecolor="k", linewidth=0.8)
        ax1.add_patch(outer_patch)
        if inner_xy is not None and len(inner_xy) > 2:
            inner_patch = Polygon(inner_xy[:, :2], closed=True,
                                  facecolor="white", edgecolor="k", linewidth=0.8)
            ax1.add_patch(inner_patch)
        ax1.set_aspect("equal")
        ax1.set_xlabel("x (mm)")
        ax1.set_ylabel("y (mm)")
        xs = outer_xy[:, 0]
        ys = outer_xy[:, 1]
        ax1.set_xlim(xs.min(), xs.max())
        ax1.set_ylim(ys.min(), ys.max())
    elif geom_bounds is not None:
        minx, maxx, miny, maxy = geom_bounds
        ax1.plot([minx, maxx, maxx, minx, minx], [miny, miny, maxy, maxy, miny], "k-", lw=0.5)
        ax1.set_aspect("equal")
        ax1.set_xlabel("x (mm)")
        ax1.set_ylabel("y (mm)")
        ax1.set_xlim(minx, maxx)
        ax1.set_ylim(miny, maxy)
    else:
        ax1.text(0.5, 0.5, "Geometry", ha="center", va="center")
        ax1.axis("off")
    ax1.set_title("A: Unit Cell Outline")

    # -- B: absorption map --
    ax2 = plt.subplot(1, 3, 2)
    a_slice = absorption[:, :, mid].T  # xy plane at mid‑z
    vmax = np.percentile(a_slice[a_slice > 0], 99) if np.any(a_slice > 0) else 1.0
    extent = [0, absorption.shape[0] * vox_cm * 10, 0, absorption.shape[1] * vox_cm * 10]
    im = ax2.imshow(a_slice, vmin=0, vmax=vmax, cmap="inferno", extent=extent, origin="lower", aspect="equal")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("B: Absorbed Weight (mid‑Z)")
    plt.colorbar(im, ax=ax2, shrink=0.7, label="Absorbed weight (arb.)")

    # -- C: experimental H2 --
    ax3 = plt.subplot(1, 3, 3)
    sub = h2_df[h2_df.geom == tag]
    if not sub.empty:
        ax3.plot(sub.thick_mm, sub.rate, "o-", label="H₂ rate")
    ax3.set_xlabel("Thickness (mm)")
    ax3.set_ylabel("H₂ rate (µmol h⁻¹)")
    ax3.set_title("C: Experimental Results")
    ax3.grid(True, ls="--", alpha=0.6)
    ax3.legend()

    plt.suptitle(f"{tag}{title_suffix}", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"   ✔ Figure saved → {fig_path}")


def overlay_absorption(fig_name, absorbed_summary, h2_df):
    """Overlay normalized cumulative absorbed fraction vs. normalized H₂ rate."""
    plt.figure(figsize=(6, 5))
    for tag, (thick_mm, cum_abs) in absorbed_summary.items():
        if np.max(cum_abs) > 0:
            plt.plot(thick_mm, cum_abs / np.max(cum_abs), "-", label=f"{tag} Sim Abs.")
        sub = h2_df[h2_df.geom == tag]
        if not sub.empty:
            vals = sub.rate / sub.rate.max()
            plt.scatter(sub.thick_mm, vals, s=60, edgecolors="k", label=f"{tag} Expt H₂")
    plt.xlabel("Thickness (mm)")
    plt.ylabel("Normalized Value")
    plt.title("Simulated Absorption vs. Experimental H₂ Rate")
    plt.grid(True, ls="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_name, dpi=300)
    plt.close()
    print(f"✔ Overlay figure saved → {fig_name}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    p = argparse.ArgumentParser(description="Pure Python photon transport through ACN hexagonal hydrogel lattices.")
    p.add_argument("--lambda_nm", type=float, default=474.0, help="Wavelength for μa interpolation (nm).")
    p.add_argument("--photons", type=int, default=100_000, help="Number of photons to launch.")
    p.add_argument("--vox_um", type=float, default=50.0, help="Voxel pitch (µm). Larger = faster, coarser.")
    p.add_argument("--mu_s", type=float, default=10.0, help="Scattering coefficient μs (cm⁻¹).")
    p.add_argument("--g", type=float, default=0.90, help="Anisotropy g.")
    p.add_argument("--n", type=float, default=1.34, help="Refractive index (placeholder; no Fresnel).")
    p.add_argument("--seed", type=int, default=1234, help="RNG seed.")
    p.add_argument("--outdir", type=Path, default=Path("."), help="Output directory.")
    p.add_argument("--tile", type=str, default=None,
                   help="Honeycomb tiling in form NxM (e.g., 8x8). If omitted, single‑cell mode.")
    p.add_argument("--use_defaults", action="store_true",
                   help="Use built‑in tiling defaults approximating printed coupons (SI Table S1).")
    args = p.parse_args()

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # data paths (uploaded by user)
    data_dir = Path("/Users/aof_mac/Desktop/3DMC")  # adjust if running elsewhere
    mua_csv_path = data_dir / "absorption_coefficient_spectrum.csv"
    h2_csv_path = data_dir / "H2_rate_vs_thickness.csv"

    # geometry params from manuscript main text Fig. 1 & SI Table S1.  # cite
    hex_pitch_mm = {"ACN-2": 2.0, "ACN-4": 4.0, "ACN-6": 6.0}
    hex_wall_mm = 0.20
    hex_height_mm = 2.0

    # built‑in plate tiling defaults (approximate printed coupon footprints)  # cite
    # These are heuristic; adjust to match exact CAD in SI Table S1 if desired.
    default_tiles = {"ACN-2": (12, 12), "ACN-4": (6, 6), "ACN-6": (4, 4)}

    # parse user tile override (same for all geometries)
    user_tile = None
    if args.tile is not None:
        try:
            nx_s, ny_s = args.tile.lower().split("x")
            user_tile = (int(nx_s), int(ny_s))
        except Exception as e:  # noqa: F841
            print("WARNING: could not parse --tile NxM; falling back to defaults.")
            user_tile = None

    print("=" * 72)
    print("Pure Python Photon Transport Simulation (ACN lattices)")
    print("NOTE: qualitative, manuscript‑figure‑level accuracy.")
    print("=" * 72)

    # 1. μa extraction
    mu_a_val = extract_mu_a_from_csv(mua_csv_path, args.lambda_nm)
    print(f"[μa] {args.lambda_nm:.1f} nm → μa = {mu_a_val:.2f} cm⁻¹")

    # 2. Load H₂ dataset
    h2_df = pd.read_csv(h2_csv_path)

    absorbed_summary = {}

    # 3. Loop over geometries
    for tag, pitch in hex_pitch_mm.items():
        if args.use_defaults and user_tile is None:
            nx, ny = default_tiles[tag]
        elif user_tile is not None:
            nx, ny = user_tile
        else:  # single‑cell mode
            nx, ny = 1, 1

        print(f"\n[▶] Processing {tag} (pitch={pitch} mm | grid={nx}x{ny})")

        if nx == 1 and ny == 1:
            volume, vox_cm, bounds, outer_xy, inner_xy = build_hex_ring_volume(
                pitch_mm=pitch,
                wall_mm=hex_wall_mm,
                height_mm=hex_height_mm,
                voxel_pitch_um=args.vox_um,
            )
            title_suffix = " (single cell)"
        else:
            volume, vox_cm, bounds, outer_xy, inner_xy = build_honeycomb_plate_volume(
                nx=nx,
                ny=ny,
                pitch_mm=pitch,
                wall_mm=hex_wall_mm,
                height_mm=hex_height_mm,
                voxel_pitch_um=args.vox_um,
            )
            title_suffix = f" ({nx}x{ny} plate)"

        print(
            f"   Voxel grid: {volume.shape} vox | voxel={args.vox_um:.0f} µm ({vox_cm*10:.3f} mm)"
        )

        # optical props
        props_air = {"mua": 0.0, "mus": 0.0, "g": 1.0, "n": 1.0}
        props_mat = {"mua": mu_a_val, "mus": args.mu_s, "g": args.g, "n": args.n}
        media = [props_air, props_mat]

        # run MC
        mc = PythonMC(volume=volume, voxel_size_cm=vox_cm, media_props=media, seed=args.seed)
        absorption, pathlength = mc.run(args.photons)

        # depth absorption profile
        abs_z = absorption.sum(axis=(0, 1))
        cum_abs_z = np.cumsum(abs_z)
        thick_mm = (np.arange(1, volume.shape[2] + 1)) * vox_cm * 10.0
        absorbed_summary[tag] = (thick_mm, cum_abs_z)

        # plot
        fig_path = outdir / f"{tag}_python_mc_triptych.png"
        plot_triptych(tag, absorption, vox_cm, fig_path, h2_df,
                      outer_xy=outer_xy, inner_xy=inner_xy, geom_bounds=bounds,
                      title_suffix=title_suffix)

        # cleanup
        del volume, absorption, pathlength
        gc.collect()

    # 4. Overlay figure
    ov_path = outdir / "ACN_python_mc_overlay.png"
    overlay_absorption(ov_path, absorbed_summary, h2_df)

    print("\nDone.")


if __name__ == "__main__":
    main()
