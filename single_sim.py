#!/usr/bin/env python
# photon_transport_honeycomb.py
# ❱❱  Methods – photon transport modelling for the honeycomb catalyst lattice
# ❱❱  Outputs a 3-panel figure: STL thumbnail · MC fluence slice · H2-rate vs thickness
# -------------------------------------------------------------------------------
import json, sys, subprocess, pathlib, tempfile
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
import trimesh
df = pd.DataFrame({
    "geom":      ["ACN-2", "ACN-4", "ACN-6"],
    "thick_mm":  [2.0, 4.0, 6.0],
    "rate":      [14.8, 19.2, 9.6]   # <- your steady-state rates
})
df.to_csv("H2_rate_vs_thickness.csv", index=False)
print("CSV written!")
# 1 ───────────────────────────────────────────────────────────────────────────────
# CONFIGURABLE PATHS / CONSTANTS
STL_FILE   = "/Users/aof_mac/Desktop/3DMC/PAPER/ACN-4.stl"         # change if you have other builds
CSV_FILE   = "H2_rate_vs_thickness.csv"
VOX_PITCH  = 25e-6                         # 25 µm isotropic voxel pitch  (m)
PHOTONS    = 1_000_000
MED_BG     = dict(mua=0.0,  mus=0.0,  g=1.0, n=1.0)       # inert background
MED_CAT    = dict(mua=4.5,  mus=65.0, g=0.9, n=1.52)      # photocatalyst ink
SLICE_Z_MM = 0.50                            # z-slice to plot (mm, from bottom)

# 2 ───────────────────────────────────────────────────────────────────────────────
# VOXELISE STL  →  uint8 volume for MCX
def voxelise_stl(stl_path: str, pitch: float) -> tuple[np.ndarray, float]:
    """Return (vol, pitch_mm). Tries pmcx.utils first, else trimesh fallback."""
    try:
        from pmcx.utils import voxelise_mesh            # PMCX ≥ 0.3
        vol, meta = voxelise_mesh(stl_path, pitch_um=pitch*1e6,
                                  tag=1, background=0)
        return vol.astype(np.uint8), pitch*1e3          # mm
    except ModuleNotFoundError:
        print("  · pmcx.utils not found – using trimesh fallback")
    except ImportError:
        pass

    mesh = trimesh.load_mesh(stl_path, process=False)
    vox = mesh.voxelized(pitch)               # trimesh returns VoxelGrid
    vol = vox.matrix.astype(np.uint8)
    return vol, pitch*1e3                     # return mm


vol, pitch_mm = voxelise_stl(STL_FILE, VOX_PITCH)
nz = int(round(SLICE_Z_MM / pitch_mm))

# 3 ───────────────────────────────────────────────────────────────────────────────
# MCX SIMULATION VIA PMCX
from pmcx import MCX
mcx = MCX(device=0)                           # use first CUDA GPU

cfg = {
    "Domain":  {"Volume": vol,
                "LengthUnit": pitch_mm,      # mm per voxel
                "Media": [MED_BG, MED_CAT]},
    "Session": {"Photons": PHOTONS},
    "Optode":  {"Source": {"Type":"pencil",
                           "Pos":[vol.shape[0]//2,
                                  vol.shape[1]//2,
                                  0],        # centre top
                           "Dir":[0,0,1]}},
    "Forward": {"T0":0, "T1":0, "Dt":1}      # CW run
}

res = mcx.run(cfg)
fluence = res["fluence"][..., 0]             # CW fluence (3-D)

# Simple absorbed-energy accounting for Discussion section
abs_rate = (fluence * MED_CAT["mua"]).sum() * (VOX_PITCH*1e3)**3   # J per photon

# 4 ───────────────────────────────────────────────────────────────────────────────
# PLOT 3-PANEL FIGURE
mpl.rcParams.update({"font.size": 9})
fig = plt.figure(figsize=(6.3, 2.4), dpi=300, layout="constrained")
gs  = fig.add_gridspec(1, 3, width_ratios=[1,1,1.2])

# • Panel A – STL thumbnail
ax0 = fig.add_subplot(gs[0], projection="3d")
mesh = trimesh.load(STL_FILE, process=False)
ax0.add_collection3d(mpl.art3d.Poly3DCollection(mesh.triangles, facecolor='lightgrey'))
ax0.set_title("Honeycomb STL", pad=2)
ax0.set_axis_off()
ax0.view_init(elev=20, azim=35)

# • Panel B – MC fluence mid-plane
ax1 = fig.add_subplot(gs[1])
fl2d = fluence[:, :, nz]
im   = ax1.imshow(fl2d.T, origin="lower",
                  extent=[0,vol.shape[0]*pitch_mm,
                          0,vol.shape[1]*pitch_mm],
                  cmap="inferno", norm=mpl.colors.LogNorm())
ax1.set_title("MC fluence (mid-plane)")
ax1.set_xlabel("x (mm)"); ax1.set_ylabel("y (mm)")
cbar = fig.colorbar(im, ax=ax1, shrink=.8, label="fluence (a.u.)")

# • Panel C – H2 evolution vs thickness
ax2 = fig.add_subplot(gs[2])
df = pd.read_csv(CSV_FILE)
ax2.plot(df["thick_mm"], df["rate"], 'o-k', lw=1.2, mfc='white')
ax2.set_xlabel("Lattice thickness (mm)")
ax2.set_ylabel(r"$\mathrm{H_2}$ rate (µmol g$^{-1}$ h$^{-1}$)")
ax2.set_title("Experiment")

fig.suptitle("Photon-transport modelling of the honeycomb catalyst lattice", y=1.04)
fig.savefig("Figure_3panel_honeycomb.png", bbox_inches="tight")
print("Saved Figure_3panel_honeycomb.png")

# 5 ───────────────────────────────────────────────────────────────────────────────
# dump absorbed-energy number for the Discussion (> 90 % benchmark check)
with open("absorbed_energy_fraction.txt", "w") as f:
    f.write(f"{abs_rate:.4e}\n")              # J per photon
print("Absorbed-energy metric written for manuscript.")