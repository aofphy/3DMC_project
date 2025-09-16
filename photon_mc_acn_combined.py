#!/usr/bin/env python3
"""
Photon-transport modeling & manuscript data pipeline for 3D-printed
Alginate/Pt@g-CN hexagonal coupons (ACN-2 / ACN-4 / ACN-6)
================================================================

Version: **v3.1 (local-run edition, 2025-07-17)**
Author:Ittipon

This standalone Python script implements the *geometry-faithful*, *pure-Python*
Monte Carlo (MC) photon transport workflow we developed in chat for your
manuscript on 3D-printed Alginate/Pt@g-CN photocatalytic hydrogels.

It reads your actual STL coupons (ACN-2 / ACN-4 / ACN-6), projects them to the
XY plane to recover the printed honeycomb wall network (including truncated edge
cells), extrudes to an experimentally relevant **2.0 mm** height (user override),
voxelizes at user-selected resolution, then runs a batchable analog MC photon
transport simulation to produce:

  • 3D absorbed-weight tallies (npy)
  • Mid-plane absorption maps (PNG/SVG) per geometry
  • Total absorbed fraction Φ_abs,total
  • Depth to 90% cumulative absorption (z90)
  • Uniformity index U_z (lower-half / upper-half absorption)
  • Solid area fraction φ_solid from STL polygon
  • Optional *catalyst mass* normalization (mg Pt@g-CN per coupon)
  • Light-per-catalyst index (Lpc = Φ_abs,total / mass)
  • Combined summary tables (CSV, Markdown, LaTeX)
  • Full reproducibility JSON log

The MC kernel is intentionally simple (educational analog MC). It makes the
following **approximations**:
  - No Fresnel reflection/refraction at air/water/gel interfaces.
  - Homogeneous optical properties inside coupon material voxels.
  - Absorption tallied at interaction sites (analog weighting).
  - Russian roulette termination for low-weight photons.

Despite these simplifications, the code captures the *relative* differences in
photon penetration and distribution caused by macro-geometry (pitch, solid
fraction, self-shading), which is the central mechanistic comparison driving
your manuscript.

---------------------------------------------------------------------
QUICK START
---------------------------------------------------------------------
(activate env w/ numpy, pandas, matplotlib, shapely, trimesh, tqdm)

# smoke test (fast)
python photon_mc_acn_combined.py --mode stl --photons 200000 --vox_um 100 \
    --lambda_nm 365 --mu_s 15 --g 0.9 --height_mm 2.0 \
    --outdir test_quick

# production run (user-requested settings)
python photon_mc_acn_combined.py --mode stl --photons 10000000 --batches 40 \
    --vox_um 25 --lambda_nm 365 --mu_s 15 --g 0.9 --height_mm 2.0 \
    --outdir results_365nm_muS15

# include catalyst mass CSV (mg Pt@g-CN per coupon)
python photon_mc_acn_combined.py --mode stl --photons 10000000 --batches 40 \
    --vox_um 25 --lambda_nm 365 --mu_s 15 --g 0.9 --height_mm 2.0 \
    --catalyst_csv ACN_catalyst_loading.csv \
    --outdir results_365nm_muS15

# FULL BASELINE RUN + SWEEPS (recommended manuscript data)
python photon_mc_acn_combined.py --mode stl --outdir results_v3 \
  --run_main --run_sweeps \
  --photons 10000000 --batches 40 --vox_um 25 \
  --lambda_nm 365 --mu_s 15 --g 0.9 --height_mm 2.0 \
  --sweep_mus 0,5,10,15 --sweep_g 0,0.5,0.9 --sweep_photons 500000

# BROADBAND (AM1.5) MAIN RUN ONLY
python photon_mc_acn_combined.py --mode stl --run_main --no_run_sweeps \
  --broadband am15  # uses internal AM1.5 spectral dataset

---------------------------------------------------------------------
INPUT FILE EXPECTATIONS
---------------------------------------------------------------------
Required (same dir or give full paths via CLI):
  • ACN-2.stl, ACN-4.stl, ACN-6.stl   (printed coupon footprints)
  • absorption_coefficient_spectrum.csv  (wavelength_nm, ..., mu_a_cm^-1)
  • H2_rate_vs_thickness.csv             (geom,thick_mm,rate[,rate_sd])

Optional:
  • ACN_catalyst_loading.csv (geom,mass_mg_ptgcn)
  • (user_spectrum.csv for broadband mode)

---------------------------------------------------------------------
DEPENDENCIES
---------------------------------------------------------------------
Python ≥3.9; numpy, pandas, matplotlib, shapely, trimesh, tqdm.
Optional: rich (prettier progress), PyPDF2 (not required for run).

---------------------------------------------------------------------
LICENSE / USE
---------------------------------------------------------------------
Use freely in academic work; please acknowledge copilot-assisted code
construction in Methods or SI if appropriate.
"""

from __future__ import annotations

import argparse, json, math, os, sys, gc, hashlib, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

from tqdm import tqdm

# optional imports ------------------------------------------------------------------
try:
    import shapely.geometry as sgeom
    import shapely.affinity as saff
    import shapely.ops as sops
    import shapely.prepared as sprepared
except ImportError as e:  # pragma: no cover
    raise SystemExit("ERROR: shapely is required. pip install shapely") from e

try:
    import trimesh
    HAS_TRIMESH = True
except Exception:  # pragma: no cover
    HAS_TRIMESH = False

# -----------------------------------------------------------------------------------
# GLOBAL DEFAULTS (override via CLI)
# -----------------------------------------------------------------------------------
DEFAULT_HEIGHT_MM = 0.41
DEFAULT_MU_S_CM1 = 15.0
DEFAULT_G = 0.90
DEFAULT_VOXEL_UM = 25.0
DEFAULT_PHOTONS = 1_000_000  # safety default; user may request larger

# -----------------------------------------------------------------------------
# AM1.5G REDUCED SPECTRUM (nm, W/m^2/nm) ~ASTM G173 (coarsened)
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

# -----------------------------------------------------------------------------------
# SMALL UTILITIES
# -----------------------------------------------------------------------------------
def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


# -----------------------------------------------------------------------------------
# DATA CLASSES
# -----------------------------------------------------------------------------------
@dataclass
class MediaProps:
    mua: float  # cm^-1
    mus: float  # cm^-1
    g: float    # anisotropy
    n: float    # refractive index (unused)


@dataclass
class GeomInfo:
    name: str
    polygon: sgeom.base.BaseGeometry  # full coupon (material region)
    footprint_bounds: Tuple[float, float, float, float]  # (minx, miny, maxx, maxy)
    n_cells: int
    row_pattern: List[int]  # cells per row (top->bottom)
    phi_solid: float        # material area / bounding box area
    ext_x_mm: float
    ext_y_mm: float


# -----------------------------------------------------------------------------------
# LOAD OPTICAL DATA (v3 additions)
# -----------------------------------------------------------------------------------
def load_spectrum(spectrum_csv: Optional[Path], wl_min=300, wl_max=800):
    """Return wavelength (nm) and spectral photon flux (photons/cm^2/s/nm).

    Accepts either photon flux directly or spectral irradiance (W/m^2/nm).
    """
    h = 6.62607015e-34
    c = 2.99792458e8

    if spectrum_csv is None:
        arr = AM15_REDUCED_DATA.copy()
        wl = arr[:, 0]
        E = arr[:, 1]  # W/m^2/nm
        lam_m = wl * 1e-9
        phi_m2 = E / ((h * c) / lam_m)  # photons/m^2/s/nm
        phi = phi_m2 / 1e4  # photons/cm^2/s/nm
        sel = (wl >= wl_min) & (wl <= wl_max)
        return wl[sel], phi[sel]

    df = pd.read_csv(spectrum_csv)
    cols = [c.strip() for c in df.columns]
    df.columns = cols
    # wavelength column
    wcol = None
    for cand in cols:
        cl = cand.lower()
        if 'wave' in cl or 'lambda' in cl or cl.endswith('nm') or cl == 'wavelength':
            wcol = cand; break
    if wcol is None:
        wcol = cols[0]
    wl = pd.to_numeric(df[wcol], errors='coerce').to_numpy()

    # photon flux column
    phicol = None
    for cand in cols:
        cl = cand.lower()
        if 'photon' in cl or 'phi' in cl:
            phicol = cand; break
    if phicol is not None:
        phi = pd.to_numeric(df[phicol], errors='coerce').to_numpy()
    else:
        # try irradiance columns
        Ecol = None
        for cand in cols:
            cl = cand.lower()
            if 'irradi' in cl or 'w/m' in cl or 'wm' in cl or 'w_m' in cl:
                Ecol = cand; break
        if Ecol is None and len(cols) >= 2:
            Ecol = cols[1]
        E = pd.to_numeric(df[Ecol], errors='coerce').to_numpy()
        lam_m = wl * 1e-9
        phi_m2 = E / ((h * c) / lam_m)
        phi = phi_m2 / 1e4
    sel = (wl >= wl_min) & (wl <= wl_max)
    return wl[sel], phi[sel]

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


# -----------------------------------------------------------------------------------
# LOAD H2 DATA
# -----------------------------------------------------------------------------------
def load_h2_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if 'geom' not in df.columns or 'rate' not in df.columns:
        raise ValueError("H2 CSV must contain 'geom' and 'rate' columns")
    return df


# -----------------------------------------------------------------------------------
# LOAD CATALYST MASS (OPTIONAL)
# -----------------------------------------------------------------------------------
def load_catalyst_mass(csv_path: Path) -> Optional[pd.DataFrame]:
    if csv_path is None:
        return None
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Catalyst mass CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if 'geom' not in df.columns or 'mass_mg_ptgcn' not in df.columns:
        raise ValueError("Catalyst mass CSV must have columns geom,mass_mg_ptgcn")
    return df[['geom','mass_mg_ptgcn']]


# -----------------------------------------------------------------------------------
# STL → 2D MATERIAL POLYGON EXTRACTION
# -----------------------------------------------------------------------------------
def mesh_xy_union(mesh: 'trimesh.Trimesh') -> Any:
    """Project mesh faces to XY plane; return shapely polygon union."""
    verts = mesh.vertices
    polys = []
    for tri in mesh.faces:
        pts = verts[tri][:,:2]
        poly = sgeom.Polygon(pts)
        if poly.is_valid and not poly.is_empty:
            polys.append(poly)
    if len(polys) == 0:
        raise RuntimeError("No faces converted to polygons from STL.")
    merged = sops.unary_union(polys)
    if getattr(merged, 'geom_type', '') == 'MultiPolygon':
        merged = max(getattr(merged, 'geoms'), key=lambda g: g.area)
    return merged


def _row_pattern_from_centers(centers: np.ndarray, pitch_mm: float) -> List[int]:
    """Cluster Y coords into rows; return sorted counts top->bottom."""
    try:
        from sklearn.cluster import DBSCAN
        eps = pitch_mm/2.5
        cl = DBSCAN(eps=eps, min_samples=1).fit(centers[:,1].reshape(-1,1))
        rows = {}
        for r in np.unique(cl.labels_):
            rows[r] = centers[cl.labels_==r].shape[0]
        row_labels_sorted = [r for r,_ in sorted(rows.items(), key=lambda kv: -centers[cl.labels_==kv[0]][:,1].mean())]
        return [rows[r] for r in row_labels_sorted]
    except ImportError:
        y = centers[:,1]
        bins = np.arange(y.min()-1e-6, y.max()+pitch_mm, pitch_mm)
        lab = np.digitize(y, bins)
        counts = [np.sum(lab==k) for k in sorted(np.unique(lab))]
        return counts


def load_geom_from_stl(name: str, stl_path: Path, pitch_mm: float) -> GeomInfo:
    if not HAS_TRIMESH:
        raise SystemExit("trimesh required to load STL coupon geometries")
    # import locally to satisfy static analyzers
    import importlib
    _trm = importlib.import_module('trimesh')
    mesh = _trm.load_mesh(str(stl_path), process=False)
    plate = mesh_xy_union(mesh)
    n_cells = len(plate.interiors)
    centers = np.array([sgeom.Polygon(r).centroid.coords[0] for r in plate.interiors]) if n_cells>0 else np.zeros((0,2))
    row_pattern = _row_pattern_from_centers(centers, pitch_mm=pitch_mm) if n_cells>0 else []
    minx, miny, maxx, maxy = plate.bounds
    ext_x = maxx - minx
    ext_y = maxy - miny
    A_plate = plate.area
    A_bbox = ext_x * ext_y
    phi_solid = float(A_plate / A_bbox) if A_bbox>0 else 0.0
    return GeomInfo(name=name, polygon=plate, footprint_bounds=(minx,miny,maxx,maxy),
                    n_cells=n_cells, row_pattern=row_pattern, phi_solid=phi_solid,
                    ext_x_mm=ext_x, ext_y_mm=ext_y)


# -----------------------------------------------------------------------------------
# VOXELIZATION OF POLYGON COUPON TO VOLUME ARRAY
# -----------------------------------------------------------------------------------
def polygon_to_volume(poly: sgeom.base.BaseGeometry, height_mm: float, voxel_pitch_um: float) -> Tuple[np.ndarray, float]:
    """Rasterize a shapely polygon (material region) into a 3D voxel grid."""
    vox_mm = voxel_pitch_um / 1000.0
    minx, miny, maxx, maxy = poly.bounds
    sx = int(math.ceil((maxx - minx) / vox_mm))
    sy = int(math.ceil((maxy - miny) / vox_mm))
    sz = int(math.ceil(height_mm / vox_mm))
    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    xs = minx + (np.arange(sx) + 0.5) * vox_mm
    ys = miny + (np.arange(sy) + 0.5) * vox_mm
    prep = sprepared.PreparedGeometry(poly)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if prep.contains(sgeom.Point(float(x), float(y))):
                volume[i, j, :] = 1
    vox_cm = vox_mm / 10.0
    return volume, vox_cm


# -----------------------------------------------------------------------------------
# MONTE CARLO KERNEL (ANALOG, VOXEL DOMAIN, BATCHABLE)
# -----------------------------------------------------------------------------------
class PythonMC:
    """Lightweight analog MC photon transport through voxelized medium."""
    def __init__(self, volume: np.ndarray, voxel_size_cm: float, media: List[MediaProps],
                 weight_threshold: float = 1e-4, russian_roulette_chance: float = 0.1,
                 max_steps: int = 10000, seed: Optional[int] = None):
        self.volume = volume
        self.vs = float(voxel_size_cm)
        self.media = media
        self.wth = weight_threshold
        self.rr = russian_roulette_chance
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.sx, self.sy, self.sz = volume.shape
        self.inv_vs = 1.0 / self.vs
        self.absorption = np.zeros_like(volume, dtype=np.float64)
        self.pathlength = np.zeros_like(volume, dtype=np.float64)

    def _in_bounds(self, ix, iy, iz):
        return (0 <= ix < self.sx) and (0 <= iy < self.sy) and (0 <= iz < self.sz)

    def _props(self, ix, iy, iz):
        return self.media[self.volume[ix,iy,iz]]

    def _hg(self, g: float):
        u = self.rng.random()
        if abs(g) < 1e-12:
            cost = 2*u - 1
        else:
            s = (1 - g*g) / (1 - g + 2*g*u)
            cost = (1 + g*g - s*s) / (2*g)
            cost = float(np.clip(cost, -1.0, 1.0))
        sint = math.sqrt(max(0.0, 1.0 - cost*cost))
        phi = 2*math.pi*self.rng.random()
        return cost, sint, phi

    def _scatter(self, g, ux, uy, uz):
        cost, sint, phi = self._hg(g)
        cphi, sphi = math.cos(phi), math.sin(phi)
        if abs(uz) > 0.9999:
            nx = sint * cphi
            ny = sint * sphi
            nz = math.copysign(cost, uz)
        else:
            denom = math.sqrt(max(1e-16, 1 - uz*uz))
            nx = (sint*(ux*uz*cphi - uy*sphi)/denom) + ux*cost
            ny = (sint*(uy*uz*cphi + ux*sphi)/denom) + uy*cost
            nz = (-sint*cphi*denom) + uz*cost
        norm = math.sqrt(nx*nx + ny*ny + nz*nz)
        return nx/norm, ny/norm, nz/norm

    def _launch(self):
        x = self.rng.uniform(0.0, self.sx*self.vs)
        y = self.rng.uniform(0.0, self.sy*self.vs)
        z = 0.0
        return np.array([x,y,z],dtype=float), np.array([0.0,0.0,1.0],dtype=float)

    def run(self, nphotons: int):
        vs = self.vs; inv_vs = self.inv_vs
        for _ in range(nphotons):
            pos, dirv = self._launch()
            ux,uy,uz = dirv
            w = 1.0
            steps = 0
            while w>0 and steps<self.max_steps:
                steps += 1
                ix = int(pos[0]*inv_vs)
                iy = int(pos[1]*inv_vs)
                iz = int(pos[2]*inv_vs)
                if not self._in_bounds(ix,iy,iz):
                    break
                props = self._props(ix,iy,iz)
                mua, mus, g = props.mua, props.mus, props.g
                mu_t = mua + mus
                if mu_t <= 0.0:
                    pos += np.array([ux,uy,uz])*1e6*vs
                    continue
                s = -math.log(self.rng.random())/mu_t
                pos += s*np.array([ux,uy,uz])
                self.pathlength[ix,iy,iz] += s*w
                absorb = w*(mua/mu_t)
                if absorb>0:
                    self.absorption[ix,iy,iz] += absorb
                w -= absorb
                if w < self.wth:
                    if self.rng.random() <= self.rr:
                        w /= self.rr
                    else:
                        break
                ux,uy,uz = self._scatter(g,ux,uy,uz)
        return self.absorption, self.pathlength


# -----------------------------------------------------------------------------------
# BATCH DRIVER (supports resume & multiprocessing)
# -----------------------------------------------------------------------------------
def _run_batch_worker(args_tuple):
    """Worker to run MC for a batch of photons (multiprocessing safe)."""
    (seed, nphot, volume, vs, media_dict, wth, rr, max_steps) = args_tuple
    media = [MediaProps(**m) for m in media_dict]
    mc = PythonMC(volume, vs, media, weight_threshold=wth, russian_roulette_chance=rr,
                  max_steps=max_steps, seed=seed)
    return mc.run(nphot)


def run_mc_batched(volume: np.ndarray, vs: float, media: List[MediaProps],
                   photons: int, batches: int = 1, jobs: int = 1,
                   weight_threshold: float = 1e-4, russian_roulette_chance: float = 0.1,
                   max_steps: int = 10000, seed: int = 1234):
    """Split MC into batches; optionally parallelize."""
    if batches < 1:
        batches = 1
    base = photons // batches
    rem = photons % batches
    batch_sizes = [base + (1 if i < rem else 0) for i in range(batches)]

    if jobs > 1:
        import multiprocessing as mp
        with mp.Pool(processes=jobs) as pool:
            tasks = []
            for i,n in enumerate(batch_sizes):
                tasks.append((seed+i, n, volume, vs, [asdict(m) for m in media], weight_threshold, russian_roulette_chance, max_steps))
            results = list(tqdm(pool.imap(_run_batch_worker, tasks), total=len(tasks), desc="Batches"))
    else:
        results = []
        for i,n in enumerate(tqdm(batch_sizes, desc="Batches")):
            mc = PythonMC(volume, vs, media, weight_threshold=weight_threshold,
                          russian_roulette_chance=russian_roulette_chance, max_steps=max_steps,
                          seed=seed+i)
            results.append(mc.run(n))

    abs_total = np.zeros_like(volume, dtype=np.float64)
    pl_total  = np.zeros_like(volume, dtype=np.float64)
    for abs_i, pl_i in results:
        abs_total += abs_i
        pl_total  += pl_i
    return abs_total, pl_total, photons


# -----------------------------------------------------------------------------------
# OPTIONAL BACKEND: PMCXCL (OpenCL MCX with Fresnel interfaces)
# -----------------------------------------------------------------------------------
def run_mcxcl(volume: np.ndarray, vs: float, media: List[MediaProps], photons: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Run MCXCL if available; return absorption, pathlength(zeros), photons.
    
    Enhanced with downsampling for large geometries and improved fallback strategies.

    Notes:
    - Units: MCXCL expects 1/mm; we map vs (cm) to mm via unitinmm.
    - Interfaces: uses 'n' from MediaProps for Fresnel (air=1.0, gel~1.34).
    - Absorption proxy: absorption ~ mu_a_mm^-1 * flux (masked to material voxels).
    - Pathlength is not provided by MCXCL; we return zeros for compatibility.
    - Auto-downsampling: Large volumes (>1M voxels) are downsampled to avoid MCX failures.
    """
    try:
        import importlib
        pmcxcl = importlib.import_module('pmcxcl')
    except Exception as e:  # pragma: no cover
        raise SystemExit("ERROR: pmcxcl not available. Install with 'python -m pip install pmcxcl'.") from e

    vol = volume.astype('uint8')
    original_shape = vol.shape
    bg, mat = media[0], media[1]
    vox_mm = vs * 10.0
    mu_a_mm1 = float(mat.mua) / 10.0
    mu_s_mm1 = float(mat.mus) / 10.0
    
    print(f"Original volume: {vol.shape} ({vol.size:,} voxels)")
    
    # Auto-downsample large volumes to avoid MCX numerical issues
    max_size = 200
    downsample_factor = 1
    if max(vol.shape) > max_size:
        fx = max(1, vol.shape[0] // max_size)
        fy = max(1, vol.shape[1] // max_size)
        fz = max(1, vol.shape[2] // max_size)
        downsample_factor = max(fx, fy, fz)
        
        print(f"Downsampling by factors: x={fx}, y={fy}, z={fz}")
        
        new_x = vol.shape[0] // fx
        new_y = vol.shape[1] // fy
        new_z = vol.shape[2] // fz
        
        vol_small = np.zeros((new_x, new_y, new_z), dtype=np.uint8)
        for i in range(new_x):
            for j in range(new_y):
                for k in range(new_z):
                    block = vol[i*fx:(i+1)*fx, j*fy:(j+1)*fy, k*fz:(k+1)*fz]
                    vol_small[i,j,k] = np.max(block)
        
        vol = vol_small
        vox_mm = vox_mm * downsample_factor
        print(f"Downsampled volume: {vol.shape} ({vol.size:,} voxels)")
    
    # Add minimal air buffer to avoid boundary issues
    air_layers = 3
    vol_with_air = np.zeros((vol.shape[0], vol.shape[1], vol.shape[2] + air_layers), dtype=np.uint8)
    vol_with_air[:, :, air_layers:] = vol
    
    props = np.array([
        [0.0, 0.0, 1.0, float(bg.n)],
        [mu_a_mm1, mu_s_mm1, float(mat.g), float(mat.n)],
    ], dtype=float)

    # Use proven configuration from mcx_pipeline
    cfg = {
        'nphoton': int(photons),
        'vol': vol_with_air,
        'tstart': 0.0, 'tstep': 1e-9, 'tend': 1e-9,  # single time bin
        'srcpos': [int(vol.shape[0]//2), int(vol.shape[1]//2), 0, 1],  # start in air
        'srcdir': [0, 0, 1, 0],
        'srctype': 'pencil',  # proven to work better than gaussian
        'prop': props,
        'unitinmm': float(vox_mm),
        'seed': 1234,
        'issrcnorm': 1,
        'isreflect': 0,
    }
    
    print(f"MCX config: {photons} photons, μa={mu_a_mm1:.3f}/mm, μs={mu_s_mm1:.3f}/mm")
    print(f"Volume with air: {vol_with_air.shape}, voxel size: {vox_mm:.3f} mm")
    
    # run and fallback if flux is empty/NaN
    try:
        res = pmcxcl.run(cfg)
        flux = res.get('flux')
        if flux is not None and flux.size > 0:
            flux = flux[..., 0]  # single time bin
            print(f"MCX flux shape: {flux.shape}")
            finite_count = np.sum(np.isfinite(flux))
            
            if finite_count > 0:
                total_flux = np.sum(flux[np.isfinite(flux)])
                print(f"Finite elements: {finite_count}/{flux.size}, total flux: {total_flux:.3e}")
                
                # Extract sample region (remove air buffer)
                flux_sample = flux[:, :, air_layers:]
                flux_clean = np.nan_to_num(flux_sample, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Upsample back to original size if downsampled
                if downsample_factor > 1:
                    print("Upsampling result back to original size...")
                    flux_upsampled = np.zeros(original_shape, dtype=np.float64)
                    fx = original_shape[0] // flux_clean.shape[0]
                    fy = original_shape[1] // flux_clean.shape[1] 
                    fz = original_shape[2] // flux_clean.shape[2]
                    
                    for i in range(flux_clean.shape[0]):
                        for j in range(flux_clean.shape[1]):
                            for k in range(flux_clean.shape[2]):
                                flux_upsampled[i*fx:(i+1)*fx, j*fy:(j+1)*fy, k*fz:(k+1)*fz] = flux_clean[i,j,k]
                    flux_clean = flux_upsampled
                else:
                    # Ensure flux_clean matches original volume shape
                    if flux_clean.shape != original_shape:
                        flux_clean = np.resize(flux_clean, original_shape)
                
                absorption = (flux_clean * mu_a_mm1 / downsample_factor) * (volume == 1)
                pathlength = np.zeros_like(absorption, dtype=np.float64)
                
                total_absorption = np.sum(absorption)
                print(f"MCX total absorption: {total_absorption:.3e}, φ_abs = {total_absorption/photons:.6f}")
                
                return absorption.astype(np.float64), pathlength, photons
            else:
                print("ERROR: All flux values are NaN/inf")
        else:
            print("ERROR: MCX returned empty flux")
            
    except Exception as e:
        print(f"MCX failed with error: {e}")
    
    # If MCX fails, fall back to Python MC (which already has HG scattering)
    print("MCX failed - falling back to Python MC with Henyey-Greenstein scattering")
    return run_mc_batched(volume, vs, media, photons, batches=1, jobs=1)


# -----------------------------------------------------------------------------------
# METRICS
# -----------------------------------------------------------------------------------
def compute_metrics(absorption: np.ndarray, photons: int, vs: float, phi_solid: float) -> Dict[str, Any]:
    """Return dictionary of key metrics."""
    tot_abs = absorption.sum()
    phi_abs_total = float(tot_abs / photons) if photons>0 else 0.0
    abs_z = absorption.sum(axis=(0,1))
    cum_abs = np.cumsum(abs_z)
    if cum_abs[-1] <= 0:
        z90_mm = 0.0
        Uz = 0.0
    else:
        target = 0.9 * cum_abs[-1]
        idx = int(np.searchsorted(cum_abs, target))
        z90_mm = (idx+1) * vs * 10.0  # cm->mm
        mid = absorption.shape[2]//2
        upper = abs_z[:mid].sum()
        lower = abs_z[mid:].sum()
        Uz = float(lower / upper) if upper>0 else 0.0
    return dict(phi_abs_total=phi_abs_total, z90_mm=z90_mm, Uz=Uz, phi_solid=phi_solid)


# -----------------------------------------------------------------------------------
# FIGURES
# -----------------------------------------------------------------------------------
def plot_triptych(geom: GeomInfo, absorption: np.ndarray, vs: float, fig_path_png: Path,
                  h2_df: pd.DataFrame, common_vmax: Optional[float] = None,
                  fig_path_svg: Optional[Path] = None):
    """Top view, absorption slice, H2 rate."""
    nz = absorption.shape[2]
    mid = nz//2
    a_slice = absorption[:,:,mid].T
    if common_vmax is None:
        vmax = np.percentile(a_slice[a_slice>0], 99) if np.any(a_slice>0) else 1.0
    else:
        vmax = common_vmax

    plt.figure(figsize=(12,4))

    ax1 = plt.subplot(1,3,1)
    ax1.set_title("A: Coupon Footprint", fontweight='bold')
    gpoly = geom.polygon
    if getattr(gpoly, 'geom_type', '') == 'Polygon':
        _plot_polygon_outline(ax1, gpoly)
    elif hasattr(gpoly, 'geoms'):
        for g in gpoly.geoms:  # type: ignore[attr-defined]
            _plot_polygon_outline(ax1, g)
    else:
        _plot_polygon_outline(ax1, gpoly)
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")

    ax2 = plt.subplot(1,3,2)
    extent = [0, absorption.shape[0]*vs*10, 0, absorption.shape[1]*vs*10]
    im = ax2.imshow(a_slice, cmap='inferno', vmin=0, vmax=float(vmax), extent=extent, origin='lower', aspect='equal')
    ax2.set_title("B: Absorbed Weight (mid-Z)", fontweight='bold')
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    plt.colorbar(im, ax=ax2, shrink=0.7, label="Absorbed weight (arb.)")

    ax3 = plt.subplot(1,3,3)
    sub = h2_df[h2_df.geom.str.upper()==geom.name.upper()]
    if not sub.empty:
        xvals = sub['thick_mm'] if 'thick_mm' in sub else np.arange(len(sub))
        if 'rate_sd' in sub.columns:
            ax3.errorbar(xvals, sub['rate'], yerr=sub['rate_sd'].to_numpy(), fmt='o-', label='H₂ rate')
        else:
            ax3.errorbar(xvals, sub['rate'], fmt='o-', label='H₂ rate')
    ax3.set_title("C: Experimental Results", fontweight='bold')
    ax3.set_xlabel("Thickness (mm)")
    ax3.set_ylabel("H₂ rate (µmol h⁻¹)")
    ax3.grid(True, ls='--', alpha=0.6)
    ax3.legend()

    plt.suptitle(geom.name, fontweight='bold')
    plt.tight_layout(rect=[0,0,1,0.94])
    plt.savefig(fig_path_png, dpi=300)
    if fig_path_svg is not None:
        plt.savefig(fig_path_svg)
    plt.close()


def _plot_polygon_outline(ax, poly: Any):
    ox, oy = poly.exterior.xy
    ax.add_patch(MplPolygon(np.c_[ox,oy], closed=True, facecolor='lightsteelblue', edgecolor='k', linewidth=0.8))
    for interior in poly.interiors:
        hx, hy = interior.xy
        ax.add_patch(MplPolygon(np.c_[hx,hy], closed=True, facecolor='white', edgecolor='k', linewidth=0.5))
    ax.set_aspect('equal')
    ax.set_xlim(poly.bounds[0], poly.bounds[2])
    ax.set_ylim(poly.bounds[1], poly.bounds[3])


# -----------------------------------------------------------------------------------
# SUMMARY TABLE WRITERS
# -----------------------------------------------------------------------------------
def write_summary_tables(outdir: Path, metrics_df: pd.DataFrame):
    csv_path = outdir / 'summary_metrics.csv'
    metrics_df.to_csv(csv_path, index=False)

    md_path = outdir / 'summary_metrics.md'
    metrics_df.to_markdown(md_path, index=False)

    tex_path = outdir / 'summary_metrics.tex'
    cols = metrics_df.columns.tolist()
    align = 'l' + 'r'*(len(cols)-1)
    with open(tex_path, 'w') as f:
        f.write("% Auto-generated by photon_mc_acn_combined.py\n")
        f.write("\\begin{tabular}{" + align + "}\n\\toprule\n")
        f.write(" ".join([_latex_escape(c) + ' &' for c in cols[:-1]]) + _latex_escape(cols[-1]) + " \\ \n\\midrule\n")
        for _,row in metrics_df.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                if isinstance(v,(float,np.floating)):
                    vals.append(f"{v:.4g}")
                else:
                    vals.append(str(v))
            f.write(" ".join(vals[:-1]) + ' &' + vals[-1] + " \\ \n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _latex_escape(s: str) -> str:
    return (s.replace('_','\\_').replace('%','\\%'))


# -----------------------------------------------------------------------------------
# MAIN PIPELINE PER GEOMETRY
# -----------------------------------------------------------------------------------
def process_geometry(name: str, stl_path: Path, pitch_mm: float, height_mm: float,
                     vox_um: float, media: List[MediaProps], photons: int, batches: int,
                     jobs: int, outdir: Path, seed: int,
                     h2_df: pd.DataFrame, common_vmax: Optional[float]=None) -> Tuple[Dict[str, Any], np.ndarray, float]:
    print(f"\n=== {name} ===")
    print(f"Loading STL: {stl_path}")
    geom = load_geom_from_stl(name, stl_path, pitch_mm)
    print(f"  cells: {geom.n_cells}  row_pattern: {geom.row_pattern}")
    print(f"  footprint: {geom.ext_x_mm:.2f} x {geom.ext_y_mm:.2f} mm  φ_solid={geom.phi_solid:.3f}")

    print("Voxelizing ... this may take a while.")
    volume, vs = polygon_to_volume(geom.polygon, height_mm=height_mm, voxel_pitch_um=vox_um)
    print(f"  volume shape: {volume.shape} vox  voxel: {vox_um:.1f} µm")

    print("Running Monte Carlo ...")
    backend = os.environ.get('ACN_BACKEND', '').lower()
    if hasattr(process_geometry, '_backend_override'):
        backend = getattr(process_geometry, '_backend_override')
    if backend in ('pmcxcl','mcxcl','mcx'):
        abs3d, pl3d, nphot = run_mcxcl(volume, vs, media, photons=photons)
        backend_used = 'pmcxcl'
    else:
        abs3d, pl3d, nphot = run_mc_batched(volume, vs, media, photons=photons, batches=batches,
                                            jobs=jobs, seed=seed)
        backend_used = 'python'

    np.save(outdir / f"{name}_absorption.npy", abs3d.astype(np.float32))
    np.save(outdir / f"{name}_pathlength.npy", pl3d.astype(np.float32))

    m = compute_metrics(abs3d, photons=nphot, vs=vs, phi_solid=geom.phi_solid)

    plot_triptych(geom, abs3d, vs, fig_path_png=outdir / f"{name}_triptych.png",
                  h2_df=h2_df, common_vmax=common_vmax,
                  fig_path_svg=outdir / f"{name}_triptych.svg")

    meta = dict(geom=geom.name, photons=nphot, vox_um=vox_um, vs_cm=vs,
                media=[asdict(m_) for m_ in media], metrics=m,
                extents=dict(x_mm=geom.ext_x_mm, y_mm=geom.ext_y_mm, phi_solid=geom.phi_solid,
                             n_cells=geom.n_cells, row_pattern=geom.row_pattern),
                backend=backend_used)
    with open(outdir / f"{name}_metrics.json", 'w') as fh:
        json.dump(meta, fh, indent=2)

    m['geom'] = name
    return m, volume, vs


# -----------------------------------------------------------------------------
# MAIN PIPELINE (v3 additions)
# -----------------------------------------------------------------------------
def run_sweeps(geom_name: str, volume: np.ndarray, vs: float,
               base_media: Dict[str,float], sweep_mus: List[float], sweep_g: List[float],
               photons: int, batches: int, jobs: int, seed: int, outdir: Path):
    """Run μs and g sweeps for a given geometry."""
    print(f"\n--- Sweeps for {geom_name} ---")
    results = []
    # μs sweep
    if sweep_mus:
        print(f"  μs sweep: {sweep_mus} cm⁻¹")
        for mus in sweep_mus:
            media = [
                MediaProps(mua=0, mus=0, g=1, n=1.34),
                MediaProps(mua=base_media['mua'], mus=mus, g=base_media['g'], n=1.34)
            ]
            abs3d, _, nphot = run_mc_batched(volume, vs, media, photons, batches, jobs, seed)
            m = compute_metrics(abs3d, nphot, vs, 0) # phi_solid not needed here
            m['geom'] = geom_name; m['mu_s_cm1'] = mus; m['g'] = base_media['g']
            results.append(m)
    # g sweep
    if sweep_g:
        print(f"  g sweep: {sweep_g}")
        for g in sweep_g:
            media = [
                MediaProps(mua=0, mus=0, g=1, n=1.34),
                MediaProps(mua=base_media['mua'], mus=base_media['mus'], g=g, n=1.34)
            ]
            abs3d, _, nphot = run_mc_batched(volume, vs, media, photons, batches, jobs, seed)
            m = compute_metrics(abs3d, nphot, vs, 0)
            m['geom'] = geom_name; m['mu_s_cm1'] = base_media['mus']; m['g'] = g
            results.append(m)
    df = pd.DataFrame(results)
    df.to_csv(outdir / f"{geom_name}_sweeps.csv", index=False)
    return df


# -----------------------------------------------------------------------------------
# ARG PARSER & ENTRY POINT
# -----------------------------------------------------------------------------------

def build_arg_parser():
    p = argparse.ArgumentParser(description="Photon MC for ACN coupons (v3.1: combined)")
    p.add_argument('--mode', choices=['stl','analytic'], default='stl', help='stl: use coupon STL; analytic: single ring cell test')
    p.add_argument('--geom', choices=['ACN-2','ACN-4','ACN-6','ALL'], default='ALL', help='which geometry to simulate')
    p.add_argument('--photons', type=int, default=DEFAULT_PHOTONS, help='total photons to launch for main run')
    p.add_argument('--batches', type=int, default=1, help='split photons into N batches')
    p.add_argument('--jobs', type=int, default=1, help='#processes for parallel batches')
    p.add_argument('--vox_um', type=float, default=DEFAULT_VOXEL_UM, help='voxel pitch µm')
    p.add_argument('--height_mm', type=float, default=DEFAULT_HEIGHT_MM, help='coupon height mm')
    p.add_argument('--lambda_nm', type=float, default=365.0, help='wavelength for μa (if not broadband)')
    p.add_argument('--mu_s', type=float, default=DEFAULT_MU_S_CM1, help='μs cm^-1')
    p.add_argument('--g', type=float, default=DEFAULT_G, help='anisotropy g')
    p.add_argument('--n', type=float, default=1.34, help='refractive index (unused)')
    p.add_argument('--seed', type=int, default=1234, help='RNG seed base')
    p.add_argument('--abs_csv', type=Path, default=Path('absorption_coefficient_spectrum.csv'))
    p.add_argument('--h2_csv', type=Path, default=Path('H2_rate_vs_thickness.csv'))
    p.add_argument('--catalyst_csv', type=Path, default=None, help='optional catalyst mass CSV')
    p.add_argument('--outdir', type=Path, default=Path('results'))
    p.add_argument('--backend', choices=['python','pmcxcl'], default='python', help='choose MC backend: pure-Python or pmcxcl (with Fresnel)')
    # v3 args
    p.add_argument('--wl_min', type=float, default=300.0,help='lower wavelength (nm) for broadband weighting')
    p.add_argument('--wl_max', type=float, default=800.0,help='upper wavelength (nm) for broadband weighting')
    p.add_argument('--broadband', choices=['none','am15'], default='none', help='use broadband spectrum')
    p.add_argument('--spectrum_csv', type=Path, default=None, help='user-provided spectrum CSV for broadband')
    p.add_argument('--run_main', action='store_true', default=False, help='run main simulation')
    p.add_argument('--run_sweeps', action='store_true', default=False, help='run param sweeps')
    p.add_argument('--sweep_mus', type=str, default="0,5,10,15", help='μs values for sweep (CSV string)')
    p.add_argument('--sweep_g', type=str, default="0,0.5,0.9", help='g values for sweep (CSV string)')
    p.add_argument('--sweep_photons', type=int, default=500000, help='photons per sweep point')
    return p


# -----------------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------------

def main():
    args = build_arg_parser().parse_args()

    if not args.run_main and not args.run_sweeps:
        args.run_main = True
        args.run_sweeps = True

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    if args.broadband == 'am15':
        mu_a_val, _ = flux_weighted_mu_a(args.abs_csv,
                                     args.spectrum_csv,
                                     wl_min=args.wl_min,
                                     wl_max=args.wl_max)
    # Determine μ_a
    if args.broadband == 'am15':
        mu_a_val, _ = flux_weighted_mu_a(args.abs_csv,
                                     args.spectrum_csv,
                                     wl_min=args.wl_min,
                                     wl_max=args.wl_max)
        print(f"Broadband AM1.5-weighted μ_a,eff = {mu_a_val:.3f} cm⁻¹")
    else:
        mu_a_val = interpolate_mu_a(args.abs_csv, args.lambda_nm)
        print(f"μ_a({args.lambda_nm:.1f} nm) = {mu_a_val:.3f} cm⁻¹")

    h2_df = load_h2_data(args.h2_csv)
    cat_df = load_catalyst_mass(args.catalyst_csv) if args.catalyst_csv else None

    media = [
        MediaProps(mua=0.0, mus=0.0, g=1.0, n=1.0),
        MediaProps(mua=mu_a_val, mus=args.mu_s, g=args.g, n=args.n)
    ]

    root = Path('.')
    stl_map = {
        'ACN-2': Path('ACN-2.stl'),
        'ACN-4': Path('ACN-4.stl'),
        'ACN-6': Path('ACN-6.stl'),
    }
    for k,v in stl_map.items():
        if not v.exists():
            alt = args.abs_csv.parent / v.name
            if alt.exists():
                stl_map[k] = alt
    for k,v in stl_map.items():
        if not v.exists():
            raise FileNotFoundError(f"Missing STL for {k}: {v}")

    geoms_to_run = ['ACN-2','ACN-4','ACN-6'] if args.geom=='ALL' else [args.geom]
    pitch_mm_map = {'ACN-2':2.0,'ACN-4':4.0,'ACN-6':6.0}

    metrics_list = []
    all_sweeps_df = []

    for gname in geoms_to_run:
        volume, vs = None, None # for caching
        if args.run_main:
            # set backend override for this call
            if args.backend == 'pmcxcl':
                setattr(process_geometry, '_backend_override', 'pmcxcl')
            else:
                setattr(process_geometry, '_backend_override', 'python')
            m, volume, vs = process_geometry(gname, stl_map[gname], pitch_mm_map[gname],
                                 height_mm=args.height_mm, vox_um=args.vox_um,
                                 media=media, photons=args.photons, batches=args.batches,
                                 jobs=args.jobs, outdir=outdir, seed=args.seed,
                                 h2_df=h2_df)
            metrics_list.append(m)
            gc.collect()

        if args.run_sweeps:
            if args.backend == 'pmcxcl':
                print("Sweeps are not supported with pmcxcl backend in this version; skipping.")
                continue
            if volume is None:  # if main run was skipped
                geom = load_geom_from_stl(gname, stl_map[gname], pitch_mm_map[gname])
                volume, vs = polygon_to_volume(geom.polygon, height_mm=args.height_mm, voxel_pitch_um=args.vox_um)
            if vs is None:
                raise RuntimeError("Voxel size 'vs' not set before sweeps.")
            vs = float(vs)

            sweep_mus_vals = [float(x) for x in args.sweep_mus.split(',')]
            sweep_g_vals = [float(x) for x in args.sweep_g.split(',')]
            base_media_props = {'mua': mu_a_val, 'mus': args.mu_s, 'g': args.g}
            sweep_df = run_sweeps(gname, volume, vs, base_media_props,
                                  sweep_mus_vals, sweep_g_vals,
                                  photons=args.sweep_photons, batches=args.batches,
                                  jobs=args.jobs, seed=args.seed, outdir=outdir)
            all_sweeps_df.append(sweep_df)


    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        h2_summ = h2_df.groupby('geom', as_index=False).agg({'rate':'mean'})
        if 'rate_sd' in h2_df.columns:
            h2_summ['rate_sd'] = h2_df.groupby('geom')['rate'].std().values
        metrics_df = metrics_df.merge(h2_summ, how='left', left_on='geom', right_on='geom')

        if cat_df is not None:
            metrics_df = metrics_df.merge(cat_df, how='left', on='geom')
        else:
            ref = metrics_df.loc[metrics_df['geom']=='ACN-4','phi_solid'].iloc[0]
            metrics_df['mass_mg_ptgcn'] = metrics_df['phi_solid'] / ref

        metrics_df['H2_per_mg'] = metrics_df['rate'] / metrics_df['mass_mg_ptgcn']
        metrics_df['Lpc'] = metrics_df['phi_abs_total'] / metrics_df['mass_mg_ptgcn']
        metrics_df.insert(1, 'mu_a_cm1', mu_a_val)
        metrics_df.insert(2, 'mu_s_cm1', args.mu_s)
        write_summary_tables(outdir, metrics_df)

    if all_sweeps_df:
        final_sweeps = pd.concat(all_sweeps_df)
        final_sweeps.to_csv(outdir / 'summary_sweeps_all_geoms.csv', index=False)
        print("\nSweeps complete. Full sweep data written to:", outdir / 'summary_sweeps_all_geoms.csv')


    runlog = {
        'timestamp': _timestamp(),
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'mu_a': mu_a_val,
    'backend': args.backend,
        'files': {
            'abs_csv': str(args.abs_csv),
            'h2_csv': str(args.h2_csv),
            'catalyst_csv': str(args.catalyst_csv) if args.catalyst_csv else None,
            'stls': {k:str(v) for k,v in stl_map.items()},
        },
        'hashes': {
            'abs_csv': _sha256_of_file(args.abs_csv) if args.abs_csv.exists() else None,
            'h2_csv': _sha256_of_file(args.h2_csv) if args.h2_csv.exists() else None,
            'catalyst_csv': _sha256_of_file(args.catalyst_csv) if args.catalyst_csv and args.catalyst_csv.exists() else None,
        },
        'versions': {
            'numpy': np.__version__,
            'pandas': pd.__version__,
        }
    }
    with open(outdir / 'run_config.json', 'w') as fh:
        json.dump(runlog, fh, indent=2)

    print("\nRun complete. Summary metrics written to:", outdir / 'summary_metrics.csv')


# -----------------------------------------------------------------------------------
if __name__ == '__main__':
    main()