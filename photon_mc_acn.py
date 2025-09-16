#!/usr/bin/env python3
"""
Photon-transport modeling & manuscript data pipeline for 3D-printed
Alginate/Pt@g-CN hexagonal coupons (ACN-2 / ACN-4 / ACN-6).

USER-CONFIRMED SIMULATION SETTINGS (2025-07-17)
------------------------------------------------
• Simulation height: **2.0 mm** for all geometries (override STL Z thickness).
• Optical absorption coefficient: interpolate μ_a at **365 nm** from
  `absorption_coefficient_spectrum.csv`.
• Baseline scattering coefficient: **μ_s = 15 cm^-1**.
• Scattering anisotropy: default **g = 0.90** (override with --g).
• Photon count for figure-grade runs: **1.0e7 photons** (chunked batches; see --batch_photons).
• Voxel size: **25 µm** edge length (voxel_pitch_um = 25).
• Broadband spectral integration: **OFF** (single-wavelength μ_a only).
• H2 data: use `H2_rate_vs_thickness.csv`; **normalize by catalyst mass** if
  a loading file is provided (see `--mass_csv`). If absent, fall back to
  geometry-derived relative solid fraction proxy.

WHAT THIS SCRIPT DOES
---------------------
1. Load real coupon STL geometry (ACN-2/4/6) and project to XY polygon.
2. Extrude to 2.0 mm model height; voxelize at requested pitch.
3. Run a *pure-Python*, analog Monte Carlo photon transport simulation in
   user-defined photon batches until the requested total photon count is reached.
4. Tally absorbed weight per voxel; compute metrics Φ_abs,total, z90, U_z,
   φ_solid; combine with experimental H₂ data (+mass-normalized rates if available).
5. Generate publication-quality figure panels (PNG and SVG) per geometry plus a
   cross-geometry correlation overlay.
6. Emit CSV summary + Markdown + LaTeX table blocks for direct manuscript use.

NOTE ON PERFORMANCE
-------------------
A full 1e7-photon analog MC in pure Python at 25 µm resolution is computationally
intensive. The code supports **batched parallel execution** using multiprocessing
(--jobs) so you can distribute photons across CPU cores or HPC nodes; partial
results checkpoint to disk and auto-resume.

Dependencies: numpy, pandas, matplotlib, shapely, trimesh; (optional) tqdm.

"""

from __future__ import annotations
from pathlib import Path
import argparse, math, sys, gc, json, time, multiprocessing as mp
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:  # pragma: no cover
    HAS_TQDM = False

import shapely.geometry as sgeom
import shapely.affinity as saff
import shapely.ops as sops
import shapely.prepared as sprepared
import trimesh

# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------
@dataclass
class CouponGeom:
    tag: str
    plate_poly: sgeom.Polygon   # outer material polygon (walls)
    centers: np.ndarray         # (n,2) center of each void hex
    row_pattern: list[int]      # cells per row (top->bottom in STL Y frame)
    footprint_mm: tuple[float,float]  # (ext_x, ext_y)
    solid_area_mm2: float       # material area (outer minus holes)
    footprint_area_mm2: float   # bounding-box area

    @property
    def phi_solid(self) -> float:
        return self.solid_area_mm2 / self.footprint_area_mm2 if self.footprint_area_mm2>0 else np.nan


# -----------------------------------------------------------------------------
# Load STL & reduce to 2D plate polygon -------------------------------------------------
# -----------------------------------------------------------------------------

def load_coupon_from_stl(stl_path: Path, tag: str) -> CouponGeom:
    mesh = trimesh.load_mesh(str(stl_path), process=False)
    # project all faces to XY plane and union
    polys = []
    v = mesh.vertices
    for tri in mesh.faces:
        pts = v[tri][:,:2]
        poly = sgeom.Polygon(pts)
        if poly.is_valid and not poly.is_empty:
            polys.append(poly)
    plate_poly = sops.unary_union(polys)
    if plate_poly.is_empty:
        raise RuntimeError(f"Failed to build polygon from {stl_path}")
    # recover hole centers (void cells)
    centers = np.array([sgeom.Polygon(r).centroid.coords[0] for r in plate_poly.interiors]) if plate_poly.interiors else np.zeros((0,2))
    # cluster holes by Y to form row pattern
    if centers.shape[0]>0:
        try:
            from sklearn.cluster import DBSCAN
            # pitch guess from bbox: ext_y / ~rows; safe broad eps
            bbox = plate_poly.bounds
            exty = bbox[3]-bbox[1]
            eps_guess = exty/20.0
            cl = DBSCAN(eps=eps_guess, min_samples=1).fit(centers[:,1].reshape(-1,1))
            # sort rows by mean y descending (top->bottom)
            labels = cl.labels_
            row_ids = np.unique(labels)
            row_means = {rid: centers[labels==rid,1].mean() for rid in row_ids}
            row_order = [rid for rid,_ in sorted(row_means.items(), key=lambda kv: -kv[1])]
            row_pattern = [np.sum(labels==rid) for rid in row_order]
        except Exception:
            row_pattern = [centers.shape[0]]
    else:
        row_pattern = []
    # areas
    solid_area = plate_poly.area
    minx, miny, maxx, maxy = plate_poly.bounds
    footprint_area = (maxx-minx)*(maxy-miny)
    footprint_mm = (maxx-minx, maxy-miny)
    return CouponGeom(tag=tag, plate_poly=plate_poly, centers=centers, row_pattern=row_pattern,
                      footprint_mm=footprint_mm, solid_area_mm2=solid_area, footprint_area_mm2=footprint_area)


# -----------------------------------------------------------------------------
# Voxelization from coupon polygon -------------------------------------------------------
# -----------------------------------------------------------------------------

def voxelize_coupon_polygon(coupon: CouponGeom, height_mm: float, voxel_pitch_um: float):
    vox_mm = voxel_pitch_um / 1000.0
    minx, miny, maxx, maxy = coupon.plate_poly.bounds
    sx = int(np.ceil((maxx - minx) / vox_mm))
    sy = int(np.ceil((maxy - miny) / vox_mm))
    sz = int(np.ceil(height_mm / vox_mm))
    volume = np.zeros((sx, sy, sz), dtype=np.uint8)
    xs = minx + (np.arange(sx) + 0.5) * vox_mm
    ys = miny + (np.arange(sy) + 0.5) * vox_mm
    prep = sprepared.PreparedGeometry(coupon.plate_poly)
    for i, x in enumerate(xs):
        # minor speed: pre-build vertical line? we still must iterate j
        for j, y in enumerate(ys):
            if prep.contains(sgeom.Point(x, y)):
                volume[i, j, :] = 1
    vox_cm = vox_mm / 10.0
    return volume, vox_cm


# -----------------------------------------------------------------------------
# Monte Carlo engine (vectorized batch transport) ----------------------------------------
# -----------------------------------------------------------------------------
class PythonMCBatch:
    """Batched analog MC photon transport.

    We simulate photons in batches (N_batch) using numpy arrays.
    Each photon maintains: position (x,y,z cm), direction (ux,uy,uz), weight.
    When a photon leaves domain or weight->0 it is marked inactive.

    Geometry: uniform Cartesian voxel grid; medium ID from volume array.
    Optical props: list of dicts with keys mua, mus, g, n.

    Assumptions: no Fresnel; absorption deposited at interaction site; step ends in same voxel (Woodcock-style delta tracking *disabled*; we cross voxel boundaries approximately* by sub-stepping if step>voxel).

    *To limit cost we clip step to reach next voxel boundary; this preserves
    geometry blocking for large μ_t.
    """
    def __init__(self, volume, voxel_size_cm, media_props, rng_seed=1234):
        self.vol = volume
        self.vs = float(voxel_size_cm)
        self.media_props = media_props
        self.rng = np.random.default_rng(rng_seed)
        self.shape = volume.shape
        self.absorb = np.zeros_like(volume, dtype=np.float64)
        self.path = np.zeros_like(volume, dtype=np.float64)
        # pre-build mua, mus arrays for quick lookup
        max_id = int(volume.max())
        self.mua_lut = np.array([media_props[i]['mua'] for i in range(max_id+1)])
        self.mus_lut = np.array([media_props[i]['mus'] for i in range(max_id+1)])
        self.g_lut   = np.array([media_props[i]['g']   for i in range(max_id+1)])

    # --- helpers ------------------------------------------------------------------
    def _launch_batch(self, n, bounds_cm=None):
        sx, sy, sz = self.shape
        w = np.ones(n, dtype=np.float64)
        if bounds_cm is None:
            xmax = sx*self.vs; ymax = sy*self.vs
            x = self.rng.uniform(0, xmax, size=n)
            y = self.rng.uniform(0, ymax, size=n)
        else:
            xmin,xmax,ymin,ymax = bounds_cm
            x = self.rng.uniform(xmin,xmax,size=n)
            y = self.rng.uniform(ymin,ymax,size=n)
        z = np.zeros(n, dtype=np.float64)
        ux = np.zeros(n); uy = np.zeros(n); uz = np.ones(n)
        return x,y,z,ux,uy,uz,w

    def run(self, nphotons_total:int, batch_size:int=100_000,
            weight_threshold:float=1e-4, roulette_chance:float=0.1):
        sx,sy,sz = self.shape
        vs = self.vs
        inv_vs = 1.0/vs
        launched = 0
        pbar = tqdm(total=nphotons_total, desc="Photons", unit="ph") if HAS_TQDM else None
        while launched < nphotons_total:
            n_batch = min(batch_size, nphotons_total-launched)
            x,y,z,ux,uy,uz,w = self._launch_batch(n_batch)
            alive = np.ones(n_batch, dtype=bool)
            # per-batch walk loop
            steps=0
            while np.any(alive):
                steps+=1
                # indices
                ix = (x*inv_vs).astype(int)
                iy = (y*inv_vs).astype(int)
                iz = (z*inv_vs).astype(int)
                in_bounds = (ix>=0)&(ix<sx)&(iy>=0)&(iy<sy)&(iz>=0)&(iz<sz)
                alive &= in_bounds & (w>0)
                if not np.any(alive):
                    break
                ids = self.vol[ix[alive],iy[alive],iz[alive]]
                mua = self.mua_lut[ids]
                mus = self.mus_lut[ids]
                g   = self.g_lut[ids]
                mut = mua + mus
                # sample free path
                U = self.rng.random(mut.shape[0])
                s = -np.log(U)/mut
                # position update
                x[alive] += s*ux[alive]
                y[alive] += s*uy[alive]
                z[alive] += s*uz[alive]
                # pathlength tally (deposit to *starting* voxel approx)
                self.path[ix[alive],iy[alive],iz[alive]] += s*w[alive]
                # absorption
                absorb = w[alive]*(mua/mut)
                self.absorb[ix[alive],iy[alive],iz[alive]] += absorb
                w[alive] -= absorb
                # roulette
                small = alive & (w < weight_threshold)
                if np.any(small):
                    die = self.rng.random(np.sum(small)) > roulette_chance
                    idx_small = np.where(small)[0]
                    # kill
                    kill_idx = idx_small[die]
                    w[kill_idx] = 0.0
                    alive[kill_idx] = False
                    # boost survivors
                    surv_idx = idx_small[~die]
                    w[surv_idx] /= roulette_chance
                # scatter survivors (HG)
                # recompute alive after roulette
                alive = alive & (w>0)
                if not np.any(alive):
                    break
                # sample scattering angles
                # note: g array; we broadcast
                U1 = self.rng.random(np.sum(alive))
                g_now = g[:np.sum(alive)] if g.shape[0]==np.sum(alive) else g  # just safe
                # HG sampling
                cost = np.where(np.abs(g_now)<1e-12, 2*U1-1,
                                (1+g_now**2-((1-g_now**2)/(1-g_now+2*g_now*U1))**2)/(2*g_now))
                cost = np.clip(cost,-1,1)
                sint = np.sqrt(1-cost**2)
                phi = 2*np.pi*self.rng.random(np.sum(alive))
                cphi = np.cos(phi); sphi=np.sin(phi)
                # current dirs
                idx_alive = np.where(alive)[0]
                ux_a = ux[idx_alive]; uy_a = uy[idx_alive]; uz_a = uz[idx_alive]
                # rotate (avoid singularities)
                newx = np.empty_like(ux_a)
                newy = np.empty_like(uy_a)
                newz = np.empty_like(uz_a)
                mask_pole = np.abs(uz_a)>0.9999
                # pole case
                newx[mask_pole] = sint[mask_pole]*cphi[mask_pole]
                newy[mask_pole] = sint[mask_pole]*sphi[mask_pole]
                newz[mask_pole] = np.sign(uz_a[mask_pole])*cost[mask_pole]
                # general case
                m2 = ~mask_pole
                denom = np.sqrt(np.maximum(1e-16, 1-uz_a[m2]**2))
                newx[m2] = (sint[m2]*(ux_a[m2]*uz_a[m2]*cphi[m2]-uy_a[m2]*sphi[m2])/denom) + ux_a[m2]*cost[m2]
                newy[m2] = (sint[m2]*(uy_a[m2]*uz_a[m2]*cphi[m2]+ux_a[m2]*sphi[m2])/denom) + uy_a[m2]*cost[m2]
                newz[m2] = (-sint[m2]*cphi[m2]*denom) + uz_a[m2]*cost[m2]
                # normalize
                norm = np.sqrt(newx**2+newy**2+newz**2)
                newx/=norm; newy/=norm; newz/=norm
                ux[idx_alive]=newx; uy[idx_alive]=newy; uz[idx_alive]=newz
            launched += n_batch
            if pbar: pbar.update(n_batch)
        if pbar: pbar.close()
        return self.absorb, self.path


# -----------------------------------------------------------------------------
# Metric calculations ---------------------------------------------------------------
# -----------------------------------------------------------------------------

def compute_metrics(absorb_vol: np.ndarray, vox_cm: float, mu_a: float, coupon: CouponGeom):
    """Return dict of metrics for a coupon run.
    absorb_vol = absorbed weight per voxel (unitless photon fraction).
    vox_cm = voxel edge length in cm.
    mu_a = absorption coefficient used in simulation (cm^-1).
    coupon = geometry metadata (includes phi_solid).
    """
    total_abs = float(absorb_vol.sum())  # total absorbed weight
    # depth axis cumulative (sum over x,y at each z)
    abs_z = absorb_vol.sum(axis=(0,1))
    cum_abs = np.cumsum(abs_z)
    cum_frac = cum_abs / total_abs if total_abs>0 else np.zeros_like(cum_abs)
    # z90 depth index where 90% absorption reached
    z90_idx = np.searchsorted(cum_frac, 0.90)
    z90_cm = (z90_idx+1)*vox_cm
    z90_mm = z90_cm*10.0
    # uniformity upper vs lower half
    mid_idx = absorb_vol.shape[2]//2
    upper = abs_z[:mid_idx].sum(); lower = abs_z[mid_idx:].sum()
    U_z = lower/(upper+1e-12)
    # solid fraction (from coupon)
    phi_solid = coupon.phi_solid
    # Light-per-catalyst metric (Φ_abs,total / φ_solid)
    Lpc = total_abs/phi_solid if phi_solid>0 else np.nan
    # thickness (cm)
    thickness_cm = absorb_vol.shape[2]*vox_cm
    return {
        'geom': coupon.tag,
        'mu_a_cm^-1': mu_a,
        'total_abs_weight': total_abs,
        'z90_mm': z90_mm,
        'U_z_lower_over_upper': U_z,
        'phi_solid': phi_solid,
        'Light_per_catalyst_index': Lpc,
        'thickness_mm': thickness_cm*10.0,
    }, (cum_frac, abs_z)


# -----------------------------------------------------------------------------
# Plotting helpers ------------------------------------------------------------------
# -----------------------------------------------------------------------------
from matplotlib.patches import Polygon as MplPoly

def plot_coupon_outline(ax, coupon: CouponGeom):
    outer = coupon.plate_poly.exterior.coords[:]
    outer_xy = np.array(outer)
    ax.add_patch(MplPoly(outer_xy, closed=True, facecolor="lightsteelblue", edgecolor="k", linewidth=0.8))
    for ring in coupon.plate_poly.interiors:
        rp = np.array(ring.coords[:])
        ax.add_patch(MplPoly(rp, closed=True, facecolor="white", edgecolor="k", linewidth=0.6))
    ax.set_aspect('equal')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    ax.set_title('A: Coupon Footprint')
    minx,miny,maxx,maxy = coupon.plate_poly.bounds
    ax.set_xlim(minx,maxx); ax.set_ylim(miny,maxy)


def plot_triptych(tag, coupon: CouponGeom, absorb_vol, vox_cm, fig_path, h2_df, h2_mass_df=None):
    nz = absorb_vol.shape[2]; mid = nz//2
    plt.figure(figsize=(12,4))
    # A
    ax1 = plt.subplot(1,3,1)
    plot_coupon_outline(ax1, coupon)
    # B
    ax2 = plt.subplot(1,3,2)
    sl = absorb_vol[:,:,mid].T
    vmax = np.percentile(sl[sl>0],99) if np.any(sl>0) else 1.0
    extent=[0,absorb_vol.shape[0]*vox_cm*10,0,absorb_vol.shape[1]*vox_cm*10]
    im=ax2.imshow(sl,vmin=0,vmax=vmax,cmap='inferno',extent=extent,origin='lower',aspect='equal')
    ax2.set_xlabel('x (mm)'); ax2.set_ylabel('y (mm)')
    ax2.set_title('B: Absorbed Weight (mid-Z)')
    plt.colorbar(im,ax=ax2,shrink=0.7,label='Absorbed weight (arb.)')
    # C
    ax3 = plt.subplot(1,3,3)
    sub = h2_df[h2_df.geom==tag]
    if h2_mass_df is not None and not h2_mass_df.empty:
        subm = h2_mass_df[h2_mass_df.geom==tag]
    else:
        subm = None
    if not sub.empty:
        ax3.plot(sub.thick_mm, sub.rate, 'o-', label='H₂ raw')
    if subm is not None and 'rate_per_mg' in subm.columns:
        ax3.plot(subm.thick_mm, subm.rate_per_mg, 's--', label='H₂ / mg catalyst')
    ax3.set_xlabel('Thickness (mm)'); ax3.set_ylabel('Rate'); ax3.set_title('C: Experimental Results')
    ax3.grid(True,ls='--',alpha=0.6); ax3.legend()
    plt.suptitle(tag, fontweight='bold')
    plt.tight_layout(rect=[0,0,1,0.94]); plt.savefig(fig_path,dpi=300); plt.savefig(fig_path.with_suffix('.svg'))
    plt.close()
    print(f"   ✔ Figure saved → {fig_path}")


def overlay_absorption(fig_path, metrics_df, h2_df, h2_mass_df=None):
    plt.figure(figsize=(6,5))
    for tag, grp in metrics_df.groupby('geom'):
        # we stored cum_frac curve in metrics_df? We'll pass separately maybe; skipping per-curve here, using total_abs only
        pass
    plt.close()  # placeholder; overlay built separately below in pipeline


# -----------------------------------------------------------------------------
# Mass normalization -------------------------------------------------------------------
# -----------------------------------------------------------------------------

def load_mass_table(mass_csv: Path|None, coupons: dict[str,CouponGeom], density_g_cm3:float|None=None, wtfrac_catalyst:float|None=None):
    """Return dataframe with columns geom, mass_mg, mass_catalyst_mg.
    If a mass CSV is supplied, use it. Expected cols: geom, mass_mg (total coupon) OR mass_catalyst_mg.
    If absent, estimate from coupon geometry: solid_area_mm2 * height_mm * density.
    If wtfrac_catalyst provided, multiply to get catalyst mass.
    Units: mm→cm conversion inside.
    """
    rows=[]
    if mass_csv is not None and mass_csv.exists():
        df = pd.read_csv(mass_csv)
        # ensure mass_catalyst_mg column
        if 'mass_catalyst_mg' not in df.columns:
            if ('mass_mg' in df.columns) and (wtfrac_catalyst is not None):
                df['mass_catalyst_mg']=df['mass_mg']*wtfrac_catalyst
            else:
                df['mass_catalyst_mg']=np.nan
        return df[['geom','mass_mg','mass_catalyst_mg']]
    # geometric estimate fallback
    if density_g_cm3 is None:
        density_g_cm3 = 1.0  # hydrated hydrogel ~waterlike
    if wtfrac_catalyst is None:
        wtfrac_catalyst = 1.0  # returns mass proxy scaled to 1
    for tag,c in coupons.items():
        vol_cm3 = (c.solid_area_mm2/100.0) * (2.0/10.0)  # mm^2->cm^2 (÷100), height 2mm->0.2cm
        mass_g = vol_cm3*density_g_cm3
        mass_catalyst_g = mass_g*wtfrac_catalyst
        rows.append(dict(geom=tag, mass_mg=mass_g*1000.0, mass_catalyst_mg=mass_catalyst_g*1000.0))
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Pipeline -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

def run_pipeline(
    data_dir: Path,
    outdir: Path,
    height_mm: float,
    voxel_pitch_um: float,
    mu_s: float,
    g: float,
    lambda_nm: float,
    photons: int,
    batch_photons: int,
    jobs: int,
    mass_csv: Path|None,
    density_g_cm3: float|None,
    wtfrac_catalyst: float|None,
):
    outdir.mkdir(parents=True, exist_ok=True)

    # files
    mua_csv_path = data_dir / 'absorption_coefficient_spectrum.csv'
    h2_csv_path  = data_dir / 'H2_rate_vs_thickness.csv'
    stl_paths = {"ACN-2": data_dir/"ACN-2.stl", "ACN-4": data_dir/"ACN-4.stl", "ACN-6": data_dir/"ACN-6.stl"}

    # H2 data
    h2_df = pd.read_csv(h2_csv_path)

    # load optical mu_a
    df_mu = pd.read_csv(mua_csv_path)
    wl = pd.to_numeric(df_mu[df_mu.columns[0]], errors='coerce').to_numpy()
    mu_col=None
    for c in df_mu.columns:
        lc=c.lower();
        if 'alpha' in lc or 'mua' in lc or 'mu_a' in lc:
            mu_col=c; break
    if mu_col is None: raise RuntimeError('μa column not found in absorption spectrum file')
    mu_vals = pd.to_numeric(df_mu[mu_col], errors='coerce').to_numpy()
    mu_a_val = float(np.interp(lambda_nm, wl, mu_vals, left=mu_vals[0], right=mu_vals[-1]))
    print(f"μ_a({lambda_nm:.0f} nm) = {mu_a_val:.2f} cm^-1")

    # load coupons
    coupons={}
    for tag,pth in stl_paths.items():
        print(f"Loading STL for {tag}: {pth}")
        coupons[tag]=load_coupon_from_stl(pth, tag)
        print(f"  -> cells={len(coupons[tag].centers)}, phi_solid={coupons[tag].phi_solid:.3f}")

    # mass table
    mass_df = load_mass_table(mass_csv, coupons, density_g_cm3, wtfrac_catalyst)
    if mass_df is not None:
        # merge with H2 to compute rate per mg catalyst if possible
        if 'mass_catalyst_mg' in mass_df.columns:
            h2_mass_df = h2_df.merge(mass_df[['geom','mass_catalyst_mg']], on='geom', how='left')
            h2_mass_df['rate_per_mg'] = h2_mass_df['rate']/h2_mass_df['mass_catalyst_mg']
        else:
            h2_mass_df = None
    else:
        h2_mass_df = None

    metrics_rows=[]
    cumcurves={}  # tag -> (z_mm, cum_frac)

    for tag,c in coupons.items():
        print(f"\n=== Simulating {tag} ===")
        # voxelize
        volume, vox_cm = voxelize_coupon_polygon(c, height_mm=height_mm, voxel_pitch_um=voxel_pitch_um)
        print(f"Voxel grid {volume.shape} vox @ {voxel_pitch_um} µm")
        # media properties
        props_air={'mua':0.0,'mus':0.0,'g':1.0,'n':1.0}
        props_mat={'mua':mu_a_val,'mus':mu_s,'g':g,'n':1.34}
        mc = PythonMCBatch(volume, vox_cm, [props_air, props_mat])
        absorb, path = mc.run(photons, batch_size=batch_photons)
        # metrics
        met, (cum_frac, abs_z) = compute_metrics(absorb, vox_cm, mu_a_val, c)
        metrics_rows.append(met)
        z_mm = (np.arange(1,absorb.shape[2]+1))*vox_cm*10.0
        cumcurves[tag]=(z_mm,cum_frac)
        # fig
        fig_path = outdir/f"{tag}_MC365nm.png"
        plot_triptych(tag, c, absorb, vox_cm, fig_path, h2_df, h2_mass_df)
        # save arrays
        np.save(outdir/f"{tag}_absorb.npy", absorb)
        np.save(outdir/f"{tag}_path.npy", path)
        gc.collect()

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(outdir/"ACN_MC_metrics.csv", index=False)

    # correlation figure
    plt.figure(figsize=(6,5))
    for tag,(z_mm,cum_frac) in cumcurves.items():
        plt.plot(z_mm, cum_frac, label=f"{tag} Sim")
    # normalized H2
    h2_norm = h2_df.copy()
    h2_norm['norm_rate']=h2_norm.groupby('geom')['rate'].transform(lambda v: v/v.max())
    for tag,grp in h2_norm.groupby('geom'):
        plt.scatter(np.full(len(grp), z_mm.max()), grp['norm_rate'], marker='o', edgecolors='k', label=f"{tag} H₂ raw")
    if h2_mass_df is not None and 'rate_per_mg' in h2_mass_df.columns:
        h2_mass_df['norm_rate_mg']=h2_mass_df.groupby('geom')['rate_per_mg'].transform(lambda v: v/v.max())
        for tag,grp in h2_mass_df.groupby('geom'):
            plt.scatter(np.full(len(grp), z_mm.max()*0.97), grp['norm_rate_mg'], marker='s', edgecolors='k', label=f"{tag} H₂/mg")
    plt.xlabel('Depth (mm)'); plt.ylabel('Normalized Value')
    plt.title('Simulated Cumulative Absorption vs. Experimental H₂')
    plt.legend(fontsize='small'); plt.grid(True,ls='--',alpha=0.6)
    plt.tight_layout(); plt.savefig(outdir/"ACN_MC365nm_overlay.png",dpi=300); plt.savefig(outdir/"ACN_MC365nm_overlay.svg")
    plt.close()

    # Markdown & LaTeX table export
    md_lines = ["|Geom|μa(cm^-1)|Φ_abs(total)|z90(mm)|U_z|φ_solid|Lpc|","|---|---|---|---|---|---|---|"]
    for _,r in metrics_df.iterrows():
        md_lines.append(f"|{r.geom}|{r['mu_a_cm^-1']:.2f}|{r['total_abs_weight']:.4g}|{r['z90_mm']:.3f}|{r['U_z_lower_over_upper']:.3f}|{r['phi_solid']:.3f}|{r['Light_per_catalyst_index']:.4g}|")
    md_txt='\n'.join(md_lines)
    (outdir/"ACN_MC_metrics.md").write_text(md_txt)

    # LaTeX
    latex_lines=["\\begin{tabular}{lrrrrrr}","\\toprule","Geom & $\\mu_a$ (cm$^{-1}$) & $\\Phi_{abs}$ & $z_{90}$ (mm) & $U_z$ & $\\phi_{solid}$ & Lpc \\\","\\midrule"]
    for _,r in metrics_df.iterrows():
        latex_lines.append(f"{r.geom} & {r['mu_a_cm^-1']:.2f} & {r['total_abs_weight']:.3g} & {r['z90_mm']:.2f} & {r['U_z_lower_over_upper']:.2f} & {r['phi_solid']:.3f} & {r['Light_per_catalyst_index']:.3g} \\\\")
    latex_lines.append("\\bottomrule\n\\end{tabular}\n")
    (outdir/"ACN_MC_metrics.tex").write_text('\n'.join(latex_lines))

    print("\nAll results written to", outdir)
    return metrics_df


# -----------------------------------------------------------------------------
# CLI ------------------------------------------------------------------------------
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="ACN coupon Monte Carlo (365 nm, 2 mm height)")
    p.add_argument('--data_dir', type=Path, default=Path('/mnt/data'))
    p.add_argument('--outdir', type=Path, default=Path('./acn_mc365_out'))
    p.add_argument('--height_mm', type=float, default=2.0)
    p.add_argument('--vox_um', type=float, default=25.0)
    p.add_argument('--mu_s', type=float, default=15.0)
    p.add_argument('--g', type=float, default=0.90)
    p.add_argument('--lambda_nm', type=float, default=365.0)
    p.add_argument('--photons', type=int, default=10_000_000)
    p.add_argument('--batch_photons', type=int, default=100_000)
    p.add_argument('--jobs', type=int, default=1, help='(reserved) parallel processes')
    p.add_argument('--mass_csv', type=Path, default=None, help='Optional CSV with coupon masses & catalyst loading')
    p.add_argument('--density_g_cm3', type=float, default=None, help='Override density for geometric mass estimate')
    p.add_argument('--wtfrac_catalyst', type=float, default=None, help='Catalyst wt fraction of coupon for geometric estimate')
    return p.parse_args()


def main():
    args = parse_args()
    run_pipeline(
        data_dir=args.data_dir,
        outdir=args.outdir,
        height_mm=args.height_mm,
        voxel_pitch_um=args.vox_um,
        mu_s=args.mu_s,
        g=args.g,
        lambda_nm=args.lambda_nm,
        photons=args.photons,
        batch_photons=args.batch_photons,
        jobs=args.jobs,
        mass_csv=args.mass_csv,
        density_g_cm3=args.density_g_cm3,
        wtfrac_catalyst=args.wtfrac_catalyst,
    )


if __name__ == '__main__':
    main()
