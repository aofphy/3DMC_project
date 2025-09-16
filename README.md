# 3D Monte Carlo Photon Transport for 3D-Printed Photocatalysts

This repository contains Monte Carlo photon transport simulations for 3D-printed alginate/Pt@g-CN hexagonal photocatalyst coupons (ACN-2, ACN-4, ACN-6).

## Quick Start

### Pure Python Monte Carlo (Recommended)
```bash
python photon_mc_acn_combined.py --geom ACN-4 --backend python --photons 100000 \
  --abs_csv absorption_coefficient_spectrum.csv \
  --h2_csv H2_rate_vs_thickness.csv \
  --outdir results_acn4
```

### MCX (OpenCL) Backend with Automatic Fallback
```bash
python photon_mc_acn_combined.py --geom ACN-4 --backend pmcxcl --photons 100000 \
  --abs_csv absorption_coefficient_spectrum.csv \
  --h2_csv H2_rate_vs_thickness.csv \
  --outdir results_acn4_mcx
```

### Standalone MCX Pipeline
```bash
python mcx_pipeline.py --geom ACN-4 --photons 100000 \
  --abs_csv absorption_coefficient_spectrum.csv \
  --h2_csv H2_rate_vs_thickness.csv \
  --outdir results_mcx
```

## Features

### Physics Implementation
- **Henyey-Greenstein scattering**: Realistic forward-scattering (g=0.8)
- **Fresnel interfaces**: Refractive index boundaries (air/hydrogel)
- **Wavelength-dependent absorption**: From experimental spectra
- **3D voxelized geometries**: From STL honeycomb structures

### Monte Carlo Backends
1. **Python MC**: Sophisticated 3D random walk with Russian roulette
2. **MCX (pmcxcl)**: GPU-accelerated OpenCL with automatic downsampling
3. **Automatic fallback**: MCX → Python MC when GPU fails

### Output Data
- **3D absorption maps**: `.npy` arrays for visualization
- **Summary metrics**: φ_abs,total, z90, uniformity index (Uz)
- **Visualizations**: Mid-plane absorption triptychs (PNG/SVG)
- **Tables**: CSV, Markdown, LaTeX formats
- **Reproducibility**: Complete parameter logs (JSON)

## Dependencies

### Core Requirements
```bash
pip install numpy pandas matplotlib shapely trimesh
```

### Optional (for MCX backend)
```bash
pip install pmcxcl
```

## File Structure

### Input Files
- `ACN-*.stl`: 3D honeycomb geometries
- `absorption_coefficient_spectrum.csv`: Wavelength-dependent μ_a
- `H2_rate_vs_thickness.csv`: Experimental reaction rates
- `ACN_catalyst_loading.csv`: Catalyst mass per geometry

### Output Files (Ignored by Git)
- `results_*/`: Simulation output directories
- `*.npy`: Large 3D data arrays (>100MB)
- Small files tracked: CSV, JSON, PNG, SVG, MD, TEX

## Important Notes

### Large File Handling
The `.gitignore` is configured to exclude large binary files:
- `*.npy` files (3D simulation data, 100-300MB each)
- `results_*/` directories (complete simulation outputs)
- Large geometries and intermediate files

**Only small result files are tracked**: summary tables, plots, and metadata.

### GPU Requirements (MCX)
- OpenCL-compatible GPU (NVIDIA/AMD/Intel)
- Apple M1/M2: Uses Metal Performance Shaders
- CPU fallback: Pure Python MC (recommended for complex geometries)

## Key Results

| Geometry | φ_abs,total | φ_solid | Uz (uniformity) | H2 rate | Lpc |
|----------|-------------|---------|-----------------|---------|-----|
| ACN-2    | 0.340%      | 26.0%   | 0.376          | 14.8    | 0.00156 |
| ACN-4    | 0.203%      | 15.6%   | 0.374          | 19.2    | 0.00123 |
| ACN-6    | 0.159%      | 12.1%   | 0.372          | 9.6     | 0.00256 |

## References

- Monte Carlo eXtreme (MCX): https://mcx.space/
- Henyey-Greenstein phase function for hydrogel scattering
- Fresnel interfaces for air/material boundaries
300 / 800
Wavelength window (nm) used when broadband weighting active.
--sweep_mus
str
0,5,10,15
Comma-separated μₛ values (cm⁻¹) for sweep. Empty = skip sweep.
--sweep_g
str
0,0.5,0.9
Comma-separated g values for sweep. Empty = skip sweep.
--sweep_photons
int
200000
Photon count per sweep point (kept modest for tractable sweeps).
--sweep_vox_um
float
100
Coarser voxel size for sweeps (faster). Use 25 µm if you want full fidelity, but expect long runs.
--skip_main
flag
False
If set, only run sweeps (skip main 10M photon run).
--jobs_sweep
int
1
Parallel workers for sweep grid.
# 3DMC_project
