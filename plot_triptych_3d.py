#!/usr/bin/env python3
"""
Generate a 3D triptych similar to the 2D version but with 3D visuals:
- Panel A (3D): STL mesh rendering
- Panel B (3D): Absorption 3D scatter (subsample + transparency)
- Panel C (2D): Experimental H2 plot for this geometry

Usage:
  python plot_triptych_3d.py --outdir results_365nm_h041_v25_ms10_g08 --geom ACN-4 --stl ACN-4.stl --h2 H2_rate_vs_thickness.csv

Outputs:
  <outdir>/<geom>_triptych3d.png
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh


def load_absorption(outdir: Path, geom: str):
    A = np.load(outdir / f"{geom}_absorption.npy").astype(float)
    with open(outdir / f"{geom}_metrics.json", 'r') as f:
        meta = json.load(f)
    vs_cm = float(meta['vs_cm'])
    vox_mm = vs_cm * 10.0
    return A, vox_mm


def prepare_point_cloud(A, vox_mm, max_pts=200_000, vmin=None):
    idx = np.argwhere(A > 0)
    vals = A[A > 0].ravel()
    if idx.size == 0:
        return np.empty((0,3)), np.array([])
    # sampling by value for better contrast
    if vmin is None:
        vmin = np.percentile(vals, 50) if vals.size>1000 else vals.mean()
    mask = vals >= vmin
    idx = idx[mask]
    vals = vals[mask]
    if idx.shape[0] > max_pts:
        # probabilistic downsample weighted by value
        p = vals / vals.sum()
        sel = np.random.choice(np.arange(idx.shape[0]), size=max_pts, replace=False, p=p)
        idx = idx[sel]; vals = vals[sel]
    # to mm (voxel centers)
    xyz = (idx + 0.5) * vox_mm
    return xyz, vals


def plot_triptych3d(outdir: Path, geom: str, stl_path: Path, h2_csv: Path, out_png: Path):
    A, vox_mm = load_absorption(outdir, geom)
    xyz, vals = prepare_point_cloud(A, vox_mm)

    mpl.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(9.2, 3.2), dpi=200, layout="constrained")
    gs  = fig.add_gridspec(1, 3, width_ratios=[1.1,1.1,1.2])

    # Panel A: STL mesh -------------------------------------------------
    ax0 = fig.add_subplot(gs[0], projection="3d")
    mesh = trimesh.load_mesh(str(stl_path), process=False)
    coll = Poly3DCollection(mesh.triangles, facecolor='lightgrey', edgecolor='none', alpha=0.9)
    ax0.add_collection3d(coll)
    ext = mesh.extents
    max_range = max(ext)
    mins = mesh.bounds[0]
    maxs = mesh.bounds[1]
    ax0.set_xlim(mins[0], maxs[0]); ax0.set_ylim(mins[1], maxs[1]); ax0.set_zlim(mins[2], maxs[2])
    ax0.view_init(elev=20, azim=35)
    ax0.set_title(f"{geom}: STL (3D)")
    ax0.set_axis_off()

    # Panel B: 3D absorption scatter -----------------------------------
    ax1 = fig.add_subplot(gs[1], projection="3d")
    if xyz.shape[0] > 0:
        c = np.log10(vals + 1e-12)
        sc = ax1.scatter(xyz[:,0], xyz[:,1], xyz[:,2], c=c, cmap='inferno', s=2, alpha=0.5)
        cb = fig.colorbar(sc, ax=ax1, shrink=0.7, pad=0.02)
        cb.set_label('log10(absorption)')
    ax1.set_title("Absorption (3D point cloud)")
    ax1.set_xlabel('x (mm)'); ax1.set_ylabel('y (mm)'); ax1.set_zlabel('z (mm)')
    ax1.view_init(elev=20, azim=35)

    # Panel C: Experimental H2 -----------------------------------------
    ax2 = fig.add_subplot(gs[2])
    df = pd.read_csv(h2_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    sub = df[df['geom'].str.upper() == geom.upper()]
    if not sub.empty:
        x = sub['thick_mm'] if 'thick_mm' in sub.columns else np.arange(len(sub))
        y = sub['rate']
        if 'rate_sd' in sub.columns:
            ax2.errorbar(x, y, yerr=sub['rate_sd'], fmt='o-k', lw=1.2, mfc='white', label='H2 rate')
        else:
            ax2.errorbar(x, y, fmt='o-k', lw=1.2, mfc='white', label='H2 rate')
        ax2.legend()
    ax2.set_title("Experiment")
    ax2.set_xlabel("Thickness (mm)")
    ax2.set_ylabel("H2 rate (µmol h⁻¹)")
    ax2.grid(True, ls='--', alpha=0.5)

    fig.suptitle(f"{geom}: 3D Triptych", y=1.02)
    fig.savefig(str(out_png), bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', type=Path, required=True)
    ap.add_argument('--geom', type=str, required=True)
    ap.add_argument('--stl', type=Path, required=True)
    ap.add_argument('--h2', type=Path, default=Path('H2_rate_vs_thickness.csv'))
    args = ap.parse_args()
    out_png = args.outdir / f"{args.geom}_triptych3d.png"
    plot_triptych3d(args.outdir, args.geom, args.stl, args.h2, out_png)

if __name__ == '__main__':
    main()
