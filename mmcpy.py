#!/usr/bin/env python3
"""
Photon-transport modeling for 3D-printed alginate/Pt@g-CN hexagonal lattices
(ACN-2 / ACN-4 / ACN-6) using a *pure Python* analog Monte Carlo simulator.

Designed to produce illustrative light-distribution figures for the manuscript:
Tailoring Alginate and Graphitic Carbon Nitride Hydrogel Geometries via 3D Printing
for Efficient Photocatalytic Solar-driven Hydrogen Evolution.  (Putri et al.)  # cite
"""

from __future__ import annotations
from pathlib import Path
import argparse, math, gc, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- optional imports (graceful degradation) ---
try:
    import shapely.geometry as sgeom
    import shapely.affinity as saff
except ImportError as e:
    raise SystemExit("ERROR: shapely is required. pip install shapely") from e

try:
    import pyvista as pv
    HAS_PYVISTA = True
except Exception:
    HAS_PYVISTA = False

# trimesh is optional (STL export only); simulation runs from voxels
try:
    import trimesh
    HAS_TRIMESH = True
except Exception:
    HAS_TRIMESH = False


# =============================================================================
# Monte Carlo engine (analog, voxel-domain)
# =============================================================================
class PythonMC:
    """
    Extremely lightweight analog MC photon transport through a 3D voxel grid.
    - volume: 3D ndarray of ints (0=background, 1=material, ...).
    - voxel_size_cm: physical voxel edge length in cm.
    - media_props: list[dict] length >= max(volume)+1; each dict keys: mua, mus, g, n.
    Approximations:
      * No Fresnel reflection/refraction at internal or external boundaries.
      * Deposits absorption at sampled interaction sites (not along continuous path).
      * No variance reduction beyond simple Russian roulette.
    Intended for *qualitative* comparison across ACN geometries (manuscript figures),
    not for high-accuracy dosimetry.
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
        self.russian_roulette_chance = russian_roulette_chance

        # tallies
        self.absorption = np.zeros_like(volume, dtype=np.float64)  # weight deposited
        self.pathlength = np.zeros_like(volume, dtype=np.float64)  # weight * cm traveled

        # cached dims
        self._sx, self._sy, self._sz = volume.shape
        self._inv_vs = 1.0 / self.voxel_size_cm

    # -- utility --------------------------------------------------------------
    def _in_bounds(self, ix, iy, iz) -> bool:
        return (
            (0 <= ix < self._sx)
            and (0 <= iy < self._sy)
            and (0 <= iz < self._sz)
        )

    def _props(self, ix, iy, iz):
        return self.media_props[self.volume[ix, iy, iz]]

    # -- scattering -----------------------------------------------------------
    def _hg(self, g: float):
        """Sample cos(theta) from Henyey-Greenstein."""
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
        # normalize
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        return nx / norm, ny / norm, nz / norm

    # -- launch ---------------------------------------------------------------
    def _launch(self, bounds=None):
        """
        Launch photon at top (z=0), direction +z.
        bounds: (xmin, xmax, ymin, ymax) in cm; default = full grid.
        """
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

    # -- main transport loop --------------------------------------------------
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
                    break  # escaped domain

                props = self._props(ix, iy, iz)
                mua = props["mua"]
                mus = props["mus"]
                g = props["g"]
                mu_t = mua + mus

                if mu_t <= 0.0:
                    # Vacuum / non-participating medium: take huge step outward.
                    pos += np.array([ux, uy, uz]) * 1e6 * vs
                    continue

                # sample exponential free path length
                s = -math.log(self.rng.random()) / mu_t
                pos += s * np.array([ux, uy, uz])
                # accumulate pathlength-weight tally (approx deposit in current voxel)
                self.pathlength[ix, iy, iz] += s * w

                # analog absorption
                absorb = w * (mua / mu_t)
                if absorb > 0.0:
                    self.absorption[ix, iy, iz] += absorb
                w -= absorb

                # Russian roulette
                if w < self.weight_threshold:
                    if self.rng.random() <= self.russian_roulette_chance:
                        w /= self.russian_roulette_chance
                    else:
                        break

                # scatter
                ux, uy, uz = self._scatter(g, ux, uy, uz)
        return self.absorption, self.pathlength


# =============================================================================
# Geometry: analytic hollow hexagonal prism → voxel grid
# =============================================================================
def build_hex_ring_volume(
    pitch_mm: float,
    wall_mm: float,
    height_mm: float,
    voxel_pitch_um: float,
):
    """
    Generate a 3D voxel grid representing a single hollow hexagonal prism (ring)
    with face-to-face outer distance = pitch_mm, constant wall thickness = wall_mm,
    and height = height_mm.

    Returns
    -------
    volume : (nx, ny, nz) uint8 array (1=material, 0=background)
    vox_cm : voxel edge length in cm
    """
    vox_mm = voxel_pitch_um / 1000.0
    # hex geometry
    R = pitch_mm / math.sqrt(3.0)  # circumradius for given face-to-face
    ang = np.linspace(0, 2 * np.pi, 7)[:-1]
    outer = sgeom.Polygon([(R * math.cos(a), R * math.sin(a)) for a in ang])
    inner = outer.buffer(-wall_mm, join_style=2)
    ring = outer.difference(inner)

    minx, miny, maxx, maxy = ring.bounds
    sx = int(np.ceil((maxx - minx) / vox_mm))
    sy = int(np.ceil((maxy - miny) / vox_mm))
    sz = int(np.ceil(height_mm / vox_mm))

    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    xs = minx + (np.arange(sx) + 0.5) * vox_mm
    ys = miny + (np.arange(sy) + 0.5) * vox_mm
    # fill ring region
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if ring.contains(sgeom.Point(x, y)):
                volume[i, j, :] = 1

    vox_cm = vox_mm / 10.0
    return volume, vox_cm, (minx, maxx, miny, maxy)


# =============================================================================
# Optical data handling
# =============================================================================
def extract_mu_a_from_csv(csv_path: Path, lambda_nm: float) -> float:
    """
    Interpolate μa (cm^-1) at a specified wavelength from an uploaded CSV spectrum.
    CSV expected columns: wavelength_nm, absorbance, alpha_cm^-1 (actual file matches).
    """
    df = pd.read_csv(csv_path)
    wl = pd.to_numeric(df[df.columns[0]], errors="coerce").to_numpy()
    mu_a_col = None
    for c in df.columns:
        lc = c.lower()
        if "alpha" in lc or "mua" in lc or "mu_a" in lc:
            mu_a_col = c
            break
    if mu_a_col is None:
        raise ValueError("No μa column found in CSV.")
    mu = pd.to_numeric(df[mu_a_col], errors="coerce").to_numpy()
    return float(np.interp(lambda_nm, wl, mu, left=mu[0], right=mu[-1]))


# =============================================================================
# Plotting
# =============================================================================
def plot_triptych(tag, absorption, vox_cm, fig_path, h2_df, geom_bounds=None):
    """
    Panel A: simple outline render of hex cross-section (if pyvista and trimesh available)
    Panel B: absorption slice (mid-Z)
    Panel C: experimental H2 rate vs. thickness
    """
    nz = absorption.shape[2]
    mid = nz // 2

    plt.figure(figsize=(12, 4))

    # -- A: geometry --
    ax1 = plt.subplot(1, 3, 1)
    if geom_bounds is not None:
        minx, maxx, miny, maxy = geom_bounds
        # quick hex outline
        ax1.plot([minx, maxx, maxx, minx, minx], [miny, miny, maxy, maxy, miny], "k-", lw=0.5)
        ax1.set_aspect("equal")
        ax1.set_title("A: Unit Cell Outline")
        ax1.set_xlabel("x (mm)")
        ax1.set_ylabel("y (mm)")
        # scale to mm
        ax1.set_xlim(minx, maxx)
        ax1.set_ylim(miny, maxy)
    else:
        ax1.text(0.5, 0.5, "Geometry", ha="center", va="center")
        ax1.axis("off")

    # -- B: absorption map --
    ax2 = plt.subplot(1, 3, 2)
    a_slice = absorption[:, :, mid].T  # xy plane at mid-z
    vmax = np.percentile(a_slice[a_slice > 0], 99) if np.any(a_slice > 0) else 1.0
    extent = [
        0,
        absorption.shape[0] * vox_cm * 10,
        0,
        absorption.shape[1] * vox_cm * 10,
    ]  # mm
    im = ax2.imshow(
        a_slice,
        vmin=0,
        vmax=vmax,
        cmap="inferno",
        extent=extent,
        origin="lower",
        aspect="equal",
    )
    ax2.set_title("B: Absorbed Weight (mid-Z)")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    plt.colorbar(im, ax=ax2, shrink=0.7, label="Absorbed weight (arb.)")

    # -- C: Experimental H2 --
    ax3 = plt.subplot(1, 3, 3)
    sub = h2_df[h2_df.geom == tag]
    if not sub.empty:
        ax3.plot(sub.thick_mm, sub.rate, "o-", label="H₂ rate")
    ax3.set_xlabel("Thickness (mm)")
    ax3.set_ylabel("H₂ rate (µmol h⁻¹)")
    ax3.set_title("C: Experimental Results")
    ax3.grid(True, ls="--", alpha=0.6)
    ax3.legend()

    plt.suptitle(tag, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"   ✔ Figure saved → {fig_path}")


def overlay_absorption(fig_name, absorbed_summary, h2_df):
    """
    Overlay normalized cumulative absorbed fraction vs. experimental H2 rate (normalized).
    """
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
# Main
# =============================================================================
def main():
    p = argparse.ArgumentParser(
        description="Pure Python photon transport through ACN hexagonal hydrogel lattices."
    )
    p.add_argument("--lambda_nm", type=float, default=474.0, help="Wavelength for μa interpolation (nm).")
    p.add_argument("--photons", type=int, default=100_000, help="Number of photons to launch.")
    p.add_argument("--vox_um", type=float, default=50.0, help="Voxel pitch (µm). Larger = faster, coarser.")
    p.add_argument("--mu_s", type=float, default=10.0, help="Scattering coefficient μs (cm⁻¹).")
    p.add_argument("--g", type=float, default=0.90, help="Anisotropy g.")
    p.add_argument("--n", type=float, default=1.34, help="Refractive index (unused; placeholder).")
    p.add_argument("--seed", type=int, default=1234, help="RNG seed.")
    p.add_argument("--outdir", type=Path, default=Path("."), help="Output directory.")
    args = p.parse_args()

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # file paths (uploaded by user)
    data_dir = Path("/Users/aof_mac/Desktop/3DMC")  # adjust if needed
    mua_csv_path = data_dir / "absorption_coefficient_spectrum.csv"
    h2_csv_path = data_dir / "H2_rate_vs_thickness.csv"

    # geometry params from manuscript + SI Table S1 (face-to-face pitches).  # cite
    hex_pitch_mm = {"ACN-2": 2.0, "ACN-4": 4.0, "ACN-6": 6.0}
    hex_wall_mm = 0.20
    hex_height_mm = 2.0  # printable height used in manuscript Fig. 1a  # cite

    print("=" * 72)
    print("Pure Python Photon Transport Simulation (ACN lattices)")
    print("NOTE: qualitative, manuscript-figure-level accuracy.")
    print("=" * 72)

    # 1. μa extraction
    mu_a_val = extract_mu_a_from_csv(mua_csv_path, args.lambda_nm)
    print(f"[μa] {args.lambda_nm:.1f} nm → μa = {mu_a_val:.2f} cm⁻¹")

    # 2. Load H₂ dataset
    h2_df = pd.read_csv(h2_csv_path)

    absorbed_summary = {}

    # 3. Loop over geometries
    for tag, pitch in hex_pitch_mm.items():
        print(f"\n[▶] Processing {tag} (pitch={pitch} mm)")
        volume, vox_cm, bounds = build_hex_ring_volume(
            pitch_mm=pitch,
            wall_mm=hex_wall_mm,
            height_mm=hex_height_mm,
            voxel_pitch_um=args.vox_um,
        )
        print(
            f"   Voxel grid: {volume.shape} vox  |  voxel={args.vox_um:.0f} µm  "
            f"({vox_cm*10:.3f} mm)"
        )

        # define media optical props
        props_air = {"mua": 0.0, "mus": 0.0, "g": 1.0, "n": 1.0}
        props_mat = {"mua": mu_a_val, "mus": args.mu_s, "g": args.g, "n": args.n}
        media = [props_air, props_mat]

        # 4. Run MC
        mc = PythonMC(
            volume=volume,
            voxel_size_cm=vox_cm,
            media_props=media,
            seed=args.seed,
        )
        absorption, pathlength = mc.run(args.photons)

        # 5. Depth-resolved absorption (per-slice, cumsum)
        abs_z = absorption.sum(axis=(0, 1))
        cum_abs_z = np.cumsum(abs_z)
        # convert slice index → mm
        thick_mm = (np.arange(1, volume.shape[2] + 1)) * vox_cm * 10.0
        absorbed_summary[tag] = (thick_mm, cum_abs_z)

        # 6. Plot triptych
        fig_path = outdir / f"{tag}_python_mc_triptych.png"
        plot_triptych(tag, absorption, vox_cm, fig_path, h2_df, geom_bounds=bounds)

        # cleanup
        del volume, absorption, pathlength
        gc.collect()

    # 7. Overlay figure
    ov_path = outdir / "ACN_python_mc_overlay.png"
    overlay_absorption(ov_path, absorbed_summary, h2_df)

    print("\nDone.")


if __name__ == "__main__":
    main()