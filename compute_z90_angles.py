#!/usr/bin/env python3
"""
Compute z90 (depth to 90% cumulative absorption) along arbitrary angles by
projecting the 3D absorption field from photon_mc_acn_combined.py results.

This is a post-process on existing absorption tallies (no re-sim). It computes
s = x*u_x + y*u_y + z*u_z for voxel centers and aggregates absorbed weight as a
function of s, then finds the s where cumulative absorption reaches 90%.

Note: This reports z90 with respect to a chosen direction vector u. For fully
accurate oblique-illumination z90, re-run the simulation with a tilted source.

Usage:
  python compute_z90_angles.py --outdir results_365nm_h041_v25_ms10_g08 \
    --geoms ACN-2,ACN-4,ACN-6 --angles 80,60,45 --phi 0

Outputs:
  <outdir>/z90_angles.csv         (summary table)
  <outdir>/<geom>_z90_profile_ANGLEdeg.csv   (optional per-angle profiles)
"""
import argparse
from pathlib import Path
from typing import Optional
import json
import numpy as np
import pandas as pd


def load_absorption_and_pitch(outdir: Path, geom: str):
    A = np.load(outdir / f"{geom}_absorption.npy").astype(float)
    with open(outdir / f"{geom}_metrics.json", 'r') as f:
        meta = json.load(f)
    vs_cm = float(meta['vs_cm'])
    vox_mm = vs_cm * 10.0
    return A, vox_mm


def direction_from_angles(theta_deg: float, phi_deg: float = 0.0):
    """Return unit vector u for polar angle theta (from +Z) and azimuth phi (from +X)."""
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    ux = np.sin(th) * np.cos(ph)
    uy = np.sin(th) * np.sin(ph)
    uz = np.cos(th)
    u = np.array([ux, uy, uz], dtype=float)
    n = np.linalg.norm(u)
    return u / (n if n>0 else 1.0)


def z90_along_direction(A: np.ndarray, vox_mm: float, u: np.ndarray, save_profile_path: Optional[Path] = None):
    """Compute z90 along direction u by projecting voxel centers (mm) and binning."""
    sx, sy, sz = A.shape
    if not np.any(A > 0):
        return 0.0
    # voxel center coordinates in mm
    x = (np.arange(sx) + 0.5) * vox_mm
    y = (np.arange(sy) + 0.5) * vox_mm
    z = (np.arange(sz) + 0.5) * vox_mm
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    S = X * u[0] + Y * u[1] + Z * u[2]
    # mask only nonzero absorption to speed up
    mask = A > 0
    s_vals = S[mask].ravel()
    w_vals = A[mask].ravel()
    if s_vals.size == 0:
        return 0.0
    # make 1-voxel-depth bins along s
    ds = vox_mm
    s_min = s_vals.min()
    s_max = s_vals.max()
    nb = max(1, int(np.ceil((s_max - s_min) / ds)))
    bins = s_min + np.arange(nb + 1) * ds
    hist, edges = np.histogram(s_vals, bins=bins, weights=w_vals)
    cum = np.cumsum(hist)
    tot = cum[-1] if cum.size>0 else 0.0
    if tot <= 0:
        return 0.0
    frac = cum / tot
    idx = int(np.searchsorted(frac, 0.9))
    z90 = edges[min(idx, len(edges)-1)] - s_min  # depth from the entry plane (relative)
    if save_profile_path is not None:
        centers = 0.5 * (edges[:-1] + edges[1:])
        df = pd.DataFrame({
            's_mm': centers - s_min,
            'absorption': hist,
            'cum_absorption': cum,
            'cum_fraction': frac
        })
        df.to_csv(save_profile_path, index=False)
    return float(z90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', type=Path, required=True)
    ap.add_argument('--geoms', type=str, default='ACN-2,ACN-4,ACN-6')
    ap.add_argument('--angles', type=str, default='80,60,45', help='Polar angles (deg) from +Z, comma-separated')
    ap.add_argument('--phi', type=float, default=0.0, help='Azimuth angle (deg), default 0 -> XZ plane')
    ap.add_argument('--save-profiles', action='store_true', default=False)
    args = ap.parse_args()

    outdir = args.outdir
    geoms = [g.strip() for g in args.geoms.split(',')]
    angles = [float(a) for a in args.angles.split(',') if a.strip()]

    rows = []
    for g in geoms:
        A, vox_mm = load_absorption_and_pitch(outdir, g)
        for th in angles:
            u = direction_from_angles(th, args.phi)
            prof_csv = outdir / f"{g}_profile_{int(th)}deg.csv" if args.save_profiles else None
            z90 = z90_along_direction(A, vox_mm, u, prof_csv)
            rows.append({'geom': g, 'theta_deg': th, 'phi_deg': args.phi, 'z90_mm': z90})
    df = pd.DataFrame(rows)
    df.to_csv(outdir / 'z90_angles.csv', index=False)
    print('Saved', outdir / 'z90_angles.csv')

if __name__ == '__main__':
    main()
