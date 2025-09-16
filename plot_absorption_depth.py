#!/usr/bin/env python3
"""
Plot absorption vs depth (Z) and cumulative absorbed fraction for ACN geometries.
Inputs: directory containing *_absorption.npy and *_metrics.json from photon_mc_acn_combined.py
Outputs per-geom: <geom>_absorption_depth.csv, <geom>_absorption_depth.png
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_voxel_size_cm(metrics_json: Path) -> float:
    with open(metrics_json, 'r') as f:
        meta = json.load(f)
    return float(meta.get('vs_cm') or meta['vs_cm'])


def process_geom(outdir: Path, geom: str):
    arr_path = outdir / f"{geom}_absorption.npy"
    meta_path = outdir / f"{geom}_metrics.json"
    if not arr_path.exists() or not meta_path.exists():
        print(f"Skipping {geom}: missing files")
        return None
    A = np.load(arr_path).astype(float)
    vs_cm = load_voxel_size_cm(meta_path)
    abs_z = A.sum(axis=(0,1))
    cum = np.cumsum(abs_z)
    tot = cum[-1] if cum.size>0 else 0.0
    frac = cum / tot if tot>0 else np.zeros_like(cum)
    z_mm = (np.arange(len(abs_z))+0.5) * vs_cm * 10.0
    df = pd.DataFrame({
        'z_mm': z_mm,
        'absorption': abs_z,
        'cum_absorption': cum,
        'cum_fraction': frac,
    })
    csv_out = outdir / f"{geom}_absorption_depth.csv"
    png_out = outdir / f"{geom}_absorption_depth.png"
    df.to_csv(csv_out, index=False)

    plt.figure(figsize=(6,4))
    ax1 = plt.gca()
    ax1.plot(z_mm, abs_z, label='absorption (per layer)')
    ax1.set_xlabel('Depth z (mm)')
    ax1.set_ylabel('Absorbed weight (arb.)', color='C0')
    ax1.tick_params(axis='y', labelcolor='C0')

    ax2 = ax1.twinx()
    ax2.plot(z_mm, frac, 'C1--', label='cumulative fraction')
    ax2.set_ylabel('Cumulative fraction', color='C1')
    ax2.tick_params(axis='y', labelcolor='C1')
    ax2.set_ylim(0, 1.05)

    plt.title(f'{geom}: Absorption vs Depth')
    plt.tight_layout()
    plt.savefig(png_out, dpi=200)
    plt.close()
    return dict(geom=geom, csv=str(csv_out), png=str(png_out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outdir', type=Path, required=True, help='Directory containing *_absorption.npy and *_metrics.json')
    p.add_argument('--geoms', type=str, default='ACN-2,ACN-4,ACN-6')
    args = p.parse_args()
    outdir = args.outdir
    geoms = [g.strip() for g in args.geoms.split(',')]
    out = []
    for g in geoms:
        r = process_geom(outdir, g)
        if r: out.append(r)
    if out:
        print('Generated depth profiles:')
        for r in out:
            print(f" - {r['geom']}: {r['csv']} | {r['png']}")

if __name__ == '__main__':
    main()
