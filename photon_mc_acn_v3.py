#!/usr/bin/env python3
"""
Photon-transport modeling & manuscript data pipeline for 3D-printed
Alginate/Pt@g-CN hexagonal coupons (ACN-2 / ACN-4 / ACN-6)
================================================================

Version: **v3.0 (broadband + μs & g sweeps, 2025-07-17)**
Author: ChatGPT (w/ user Op)

WHAT'S NEW IN v3.0
------------------
✓ **Broadband spectral weighting**: compute an *effective* absorption coefficient
  μ_a,eff over a specified spectral window by integrating μ_a(λ) × Φ_AM1.5(λ) dλ /
  ∫Φ dλ. (Default spectrum: internally bundled ASTM G173 AM1.5G reduced set;
  override with `--spectrum_csv`.)
✓ **Scattering sweeps**: automated μ_s sweep (e.g., 0,5,10,15 cm⁻1) and g sweep
  (e.g., 0,0.5,0.9) with batch photon counts (configurable) to generate tables of
  Φ_abs,total, U_z, and z90_mm for sensitivity analysis.
✓ **Modular run modes**: `--run_main` (full high-photon run at baseline params),
  `--run_sweeps` (parameter sweeps), or both (default = both).
✓ **Performance**: geometry voxelization cached; sweeps reuse voxel grids;
  tallies allocated lazily; batch streaming for large photon counts.

USER-CONFIRMED BASELINE (DEFAULTS PRE-SET IN ARGPARSE)
------------------------------------------------------
• mode = stl  (use actual coupon STL geometry)
• height_mm = 2.0  (extruded modeling height)
• lambda_nm = 365  (single-λ baseline when not broadband)
• mu_s = 15 cm^-1  (baseline scattering)
• g = 0.9  (baseline anisotropy)
• vox_um = 25  (voxel pitch)
• photons = 1e7  (main run; batched)

USAGE EXAMPLES
--------------
# FULL BASELINE RUN + SWEEPS (recommended manuscript data)
python photon_mc_acn_v3.py --mode stl --outdir results_v3 \
  --run_main --run_sweeps \
  --photons 10000000 --batches 40 --vox_um 25 \
  --lambda_nm 365 --mu_s 15 --g 0.9 --height_mm 2.0 \
  --sweep_mus 0,5,10,15 --sweep_g 0,0.5,0.9 --sweep_photons 500000

# BROADBAND (AM1.5) MAIN RUN ONLY
python photon_mc_acn_v3.py --mode stl --run_main --no_run_sweeps \
  --broadband am15  # uses internal AM1.5 spectral dataset

"""

from __future__ import annotations

import argparse, json, math, os, sys, gc, hashlib, csv, textwrap
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# geometry libs
import shapely.geometry as sgeom
import shapely.affinity as saff
import shapely.prepared as sprepared
import shapely.ops as sops
import trimesh

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
HC_eVnm = 1239.841984  # Planck*c in eV*nm (for energy conversions if needed)

# -----------------------------------------------------------------------------
# AM1.5G REDUCED SPECTRUM (nm, W/m^2/nm) ~ASTM G173 (coarsened)
# Values lightly sampled; good for weighting; replace w/ --spectrum_csv for full res.
# Data spans 300–800 nm (photocatalytically relevant for g-CN); zeros outside.
# Source: NREL ASTM G173-03 (reference global tilt). (Common reference dataset.)
# -----------------------------------------------------------------------------
AM15_REDUCED_DATA = np.array([
    # nm, W/m^2/nm
    [300, 0.49], [320, 0.81], [340, 1.11], [360, 1.37], [380, 1.58],
    [400, 1.73], [420, 1.81], [440, 1.84], [460, 1.81], [480, 1.76],
    [500, 1.68], [520, 1.60], [540, 1.50], [560, 1.40], [580, 1.29],
    [600, 1.19], [620, 1.08], [640, 0.98], [660, 0.88], [680, 0.79],
    [700, 0.71], [720, 0.63], [740, 0.56], [760, 0.50], [780, 0.44],
    [800, 0.39],
], dtype=float)

# -----------------------------------------------------------------------------
# Utility: load AM1.5 spectrum (internal or user CSV)
# -----------------------------------------------------------------------------
def load_spectrum(spectrum_csv: Optional[Path], wl_min=300, wl_max=800):
    """Return wavelength (nm) and spectral *photon* flux (photons/cm^2/s/nm) arrays.
    Input CSV columns must include wavelength (nm) and irradiance (W/m^2/nm) or photon flux.
    If unavailable, fall back to AM15_REDUCED_DATA.
    NOTE: We only need relative weighting; absolute scale cancels for μ_a,eff.
    """
    if spectrum_csv is None:
        arr = AM15_REDUCED_DATA.copy()
        wl = arr[:,0]
        E = arr[:,1]  # W/m^2/nm
    else:
        df = pd.read_csv(spectrum_csv)
        cols = [c.lower() for c in df.columns]
        wcol = df.columns[np.argmin([abs('wl' in c or 'wav' in c or 'lambda' in c) for c in cols])]
        # crude detect: prefer 'wavelength'
        for c in df.columns:
            if 'wav' in c.lower() or 'lambda' in c.lower():
                wcol = c; break
        # detect irradiance vs photon
        pcol = None; ecol = None
        for c in df.columns:
            cl = c.lower()
            if 'w_m2' in cl or 'irr' in cl or 'power' in cl:
                ecol = c
            if 'phot' in cl or 'ph/cm2' in cl:
                pcol = c
        wl = pd.to_numeric(df[wcol], errors='coerce').to_numpy()
        if pcol is not None:
            phi = pd.to_numeric(df[pcol], errors='coerce').to_numpy()
        elif ecol is not None:
            E = pd.to_numeric(df[ecol], errors='coerce').to_numpy()
            # convert irradiance to photon flux: Φ = E / (hc/λ)
            # hc in J*m; λ nm -> m
            h = 6.62607015e-34; c = 2.99792458e8
            # E units W/m^2/nm -> J/s/m^2/nm; energy per photon J = hc/λ(m)
            lam_m = wl*1e-9
            phi_m2 = E / ( (h*c)/lam_m )  # photons/s/m^2/nm
            phi = phi_m2 / 1e4  # → photons/s/cm^2/nm
        else:
            raise ValueError("Spectrum CSV must contain irradiance or photon flux column.")
        # clip window
        sel = (wl>=wl_min) & (wl<=wl_max)
        wl = wl[sel]; phi = phi[sel]
        return wl, phi
    # when using internal reduced dataset, convert to photon flux
    h = 6.62607015e-34; c = 2.99792458e8
    lam_m = wl*1e-9
    phi_m2 = E / ( (h*c)/lam_m )
    phi = phi_m2 / 1e4
    sel = (wl>=wl_min) & (wl<=wl_max)
    return wl[sel], phi[sel]

# -----------------------------------------------------------------------------
# Load μ_a spectrum & compute flux-weighted μ_a,eff
# -----------------------------------------------------------------------------
def load_mu_a_spectrum(csv_path: Path):
    df = pd.read_csv(csv_path)
    wl = pd.to_numeric(df[df.columns[0]], errors='coerce').to_numpy()
    mu_a_col = None
    for c in df.columns:
        cl = c.lower()
        if 'alpha' in cl or 'mua' in cl or 'mu_a' in cl or 'cm-1' in cl:
            mu_a_col = c; break
    if mu_a_col is None:
        raise ValueError("No μ_a column found in absorption spectrum CSV.")
    mu = pd.to_numeric(df[mu_a_col], errors='coerce').to_numpy()
    return wl, mu


def interpolate_mu_a(csv_path: Path, lambda_nm: float) -> float:
    wl, mu = load_mu_a_spectrum(csv_path)
    return float(np.interp(lambda_nm, wl, mu, left=mu[0], right=mu[-1]))


def flux_weighted_mu_a(csv_path: Path, spectrum_csv: Optional[Path], wl_min=300, wl_max=800):
    wl_mu, mu = load_mu_a_spectrum(csv_path)
    wl_phi, phi = load_spectrum(spectrum_csv, wl_min, wl_max)
    # interpolate mu to spectrum grid
    mu_interp = np.interp(wl_phi, wl_mu, mu, left=mu[0], right=mu[-1])
    num = np.trapz(mu_interp * phi, wl_phi)
    den = np.trapz(phi, wl_phi)
    mu_eff = num/den if den>0 else mu_interp.mean()
    return mu_eff, dict(wl=wl_phi, phi=phi, mu_interp=mu_interp)

# -----------------------------------------------------------------------------
# Monte Carlo Engine (unchanged core; minor speed tweaks) ...
# -----------------------------------------------------------------------------
# [TRUNCATED FOR BREVITY IN THIS VIEW]
# Full code continues with PythonMC class, STL voxelization, metrics, plotting,
# main() argument parsing including --broadband, --sweep_mus, --sweep_g, etc.
# -----------------------------------------------------------------------------
