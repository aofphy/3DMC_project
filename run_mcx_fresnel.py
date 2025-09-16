#!/usr/bin/env python3
"""
Run MCX/pmcx with Fresnel-enabled media to capture internal reflections/refraction
for ACN geometries. Uses voxelized coupon volume and sets refractive indices for
background (air) and material (gel) so Fresnel physics is applied by MCX.

Outputs per geometry:
  - <geom>_fluence.npy           (3D fluence from MCX)
  - <geom>_absorption.npy        (fluence * mu_a per material voxel)
  - <geom>_z_profile.csv         (absorption vs z and cumulative)
  - <geom>_z90.txt               (depth to 90% cumulative)

Example:
  python run_mcx_fresnel.py --geom ACN-4 --stl ACN-4.stl \
    --vox_um 25 --height_mm 0.41 --lambda_nm 365 --mu_s 10 --g 0.8 \
    --abs_csv absorption_coefficient_spectrum.csv --outdir results_fresnel
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# reuse geometry/absorption helpers from combined script
from photon_mc_acn_combined import (
    load_geom_from_stl,
    polygon_to_volume,
    interpolate_mu_a,
)

try:
    import pmcxcl
except Exception as e:
    raise SystemExit(
        "ERROR: pmcxcl is not available. Install with pip (wheels are published):\n"
        "  python -m pip install pmcxcl\n"
        "If build is needed on macOS, ensure Xcode tools and libomp are installed:\n"
        "  xcode-select --install\n  brew install libomp && brew link --force libomp\n"
        "Then re-run this script."
    ) from e


def build_domain(stl: Path, pitch_mm: float, height_mm: float, vox_um: float):
    geom = load_geom_from_stl(stl.stem, stl, pitch_mm)
    vol_lbl, vs_cm = polygon_to_volume(geom.polygon, height_mm=height_mm, voxel_pitch_um=vox_um)
    vox_mm = vs_cm * 10.0
    return geom, vol_lbl, vox_mm


def run_mcx_fresnel(geom_name: str, stl: Path, pitch_mm: float,
                    height_mm: float, vox_um: float,
                    mu_a_cm1: float, mu_s_cm1: float, g: float,
                    photons: int, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)

    geom, vol_lbl, vox_mm = build_domain(stl, pitch_mm, height_mm, vox_um)

    # MCX expects 1/mm units
    mu_a_mm1 = mu_a_cm1 / 10.0
    mu_s_mm1 = mu_s_cm1 / 10.0

    # MCXCL 'prop' rows: [mua[1/mm], mus[1/mm], g, n]
    props = np.array([
        [0.0, 0.0, 1.0, 1.0],
        [float(mu_a_mm1), float(mu_s_mm1), float(g), 1.34],
    ], dtype=float)

    # Source at center-top; normal incidence; unitinmm sets voxel size in mm
    cfg = {
        'nphoton': int(photons),
        'vol': vol_lbl.astype('uint8'),
        # single time bin for quasi-CW
        'tstart': 0.0, 'tend': 1e-9, 'tstep': 1e-9,
        'srcpos': [int(vol_lbl.shape[0]//2), int(vol_lbl.shape[1]//2), 0],
        'srcdir': [0, 0, 1],
        'prop': props,
        'unitinmm': float(vox_mm),
        'issrcnorm': 1,
    }

    res = pmcxcl.run(cfg)
    # pmcxcl returns 'flux' with shape (nx,ny,nz,nt)
    flu = res["flux"][..., 0]

    # Convert to absorption tally in material voxels (absorption ~ mu_a * fluence)
    abs3d = flu * mu_a_mm1
    abs3d = abs3d * (vol_lbl == 1)

    np.save(outdir / f"{geom_name}_fluence.npy", flu.astype(np.float32))
    np.save(outdir / f"{geom_name}_absorption.npy", abs3d.astype(np.float32))

    # depth profile
    abs_z = abs3d.sum(axis=(0,1))
    cum = np.cumsum(abs_z)
    tot = cum[-1] if cum.size>0 else 0.0
    frac = cum/tot if tot>0 else np.zeros_like(cum)
    z_mm = (np.arange(abs_z.size)+0.5)*vox_mm

    df = pd.DataFrame(dict(z_mm=z_mm, absorption=abs_z, cum_absorption=cum, cum_fraction=frac))
    df.to_csv(outdir / f"{geom_name}_z_profile.csv", index=False)

    # z90
    idx = int(np.searchsorted(frac, 0.9))
    z90 = float(z_mm[min(idx, len(z_mm)-1)])
    with open(outdir / f"{geom_name}_z90.txt", 'w') as f:
        f.write(f"{z90}\n")

    return dict(geom=geom_name, z90_mm=z90, vox_mm=vox_mm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--geom', choices=['ACN-2','ACN-4','ACN-6'], required=True)
    ap.add_argument('--stl', type=Path, required=True)
    ap.add_argument('--vox_um', type=float, default=25.0)
    ap.add_argument('--height_mm', type=float, default=0.41)
    ap.add_argument('--lambda_nm', type=float, default=365.0)
    ap.add_argument('--abs_csv', type=Path, default=Path('absorption_coefficient_spectrum.csv'))
    ap.add_argument('--mu_s', type=float, default=10.0)
    ap.add_argument('--g', type=float, default=0.8)
    ap.add_argument('--photons', type=int, default=1000000)
    ap.add_argument('--outdir', type=Path, default=Path('results_fresnel'))
    args = ap.parse_args()

    # Interpolate mu_a at lambda
    mu_a = interpolate_mu_a(args.abs_csv, args.lambda_nm)

    pitch_mm_map = {'ACN-2':2.0,'ACN-4':4.0,'ACN-6':6.0}
    info = run_mcx_fresnel(args.geom, args.stl, pitch_mm_map[args.geom],
                           args.height_mm, args.vox_um, mu_a, args.mu_s, args.g,
                           args.photons, args.outdir)
    print(json.dumps(info, indent=2))

if __name__ == '__main__':
    main()
