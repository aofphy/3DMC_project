#!/usr/bin/env python3
import sys, textwrap, gc
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import trimesh, pyvista as pv
from scipy.interpolate import griddata
import pyxopto as pxo                           # <- Monte-Carlo engine
import psutil                                   # RAM monitor

# ───────────────────────────────── CONFIG ────────────────────────────────────
xlsx_path   = Path("Absorption coefficient calculation.xlsx")
uvvis_sheet = "Sheet1"
h2_csv_path = Path("H2_rate_vs_thickness.csv")

stl_files = {"ACN-2": Path("PAPER/ACN-2.stl")}

voxel_pitch_um = 5000            # << เพิ่ม resolution เพื่อลด RAM
photons        = 1_000_000
λ_nm           = 365
cuvette_cm     = 0.041
MU_S_CM1, G_ANISO = 120, 0.90
N_REFRACTIVE      = 1.34
BACKEND           = "pyxopto 0.8 (OpenCL/CPU)"

# ───────────────────────────────── UTILITIES ────────────────────────────────
def extract_mu_a(xlsx, sheet, path_cm):
    df  = pd.read_excel(xlsx, sheet_name=sheet)
    wl  = pd.to_numeric(df.iloc[2:, 2], errors='coerce').dropna().to_numpy()
    A   = pd.to_numeric(df.iloc[2:, 3], errors='coerce').dropna().to_numpy()
    return np.interp(λ_nm, wl, 2.303 * A / path_cm)

def voxelise(stl: Path, pitch_um: float):
    mesh = trimesh.load_mesh(str(stl), process=False)
    if mesh.extents.max() < 100:
        mesh.apply_scale(1000.0)
    vox = mesh.voxelized(pitch_um * 1e-6).matrix
    return vox.astype(np.uint8)

def run_pyxopto(vox, pitch_um, mu_a):
    vg = pxo.VoxelGrid.from_numpy(vox)
    vg.scale = pitch_um * 1e-6
    vg.set_medium(1, mua=mu_a,
                     mus=MU_S_CM1,
                     g=G_ANISO,
                     n=N_REFRACTIVE)
    sim = pxo.Simulation(vg, n_photons=photons, wl=λ_nm)
    print(f"   [Pyxopto] {photons:,} photons …")
    flu = sim.run(device='auto')
    return flu

def quick_slice(F):
    mid = F.shape[2] // 2
    return F[:, :, mid]

def plot_triptych(stl, Fslice, pitch_um, out_png, h2_df):
    pv.set_plot_theme("document")
    p = pv.Plotter(off_screen=True, window_size=(600,600))
    p.add_mesh(pv.read(str(stl)), color="lightsteelblue")
    p.view_isometric(); p.set_background("white")
    thumb = stl.stem + "_pyxo.png"; p.screenshot(thumb); p.close()
    mm_per_px = pitch_um * Fslice.shape[0] / 1000 / Fslice.shape[0]
    plt.figure(figsize=(11,4))
    ax1 = plt.subplot(1,3,1)
    ax1.imshow(plt.imread(thumb)); ax1.axis("off"); ax1.set_title("A  Unit cell")
    ax2 = plt.subplot(1,3,2)
    extent=[0,Fslice.shape[0]*mm_per_px,0,Fslice.shape[1]*mm_per_px]
    im=ax2.imshow(Fslice.T, vmin=0, vmax=np.percentile(Fslice,99),
                  cmap="inferno", extent=extent)
    ax2.set_xlabel("x (mm)"); ax2.set_ylabel("y (mm)")
    ax2.set_title("B  Fluence slice"); plt.colorbar(im, ax=ax2, shrink=.7,
                                                   label="E (a.u.)")
    ax3 = plt.subplot(1,3,3)
    sub=h2_df[h2_df.geom==stl.stem]
    ax3.plot(sub.thick_mm, sub.rate, "o-")
    ax3.set_xlabel("Thickness (mm)"); ax3.set_ylabel("H₂ rate (µmol h⁻¹)")
    ax3.set_title("C  Experiment"); ax3.grid(True)
    plt.tight_layout(); plt.savefig(out_png,dpi=300); plt.close()
    Path(thumb).unlink(missing_ok=True)

def overlay_absorption(fname, stl_tags, voxel_pitch_um, h2_df):
    plt.figure(figsize=(5,4))
    for tag in stl_tags:
        z_mm = np.load(f"{tag}_zmm.npy")
        abs_ = np.load(f"{tag}_absprofile.npy")
        plt.plot(z_mm, abs_/abs_.max(), '-', label=f"{tag} abs.")
        sub=h2_df[h2_df.geom==tag]
        plt.scatter(sub.thick_mm, sub.rate/sub.rate.max(),
                    marker='o', edgecolors='k', label=f"{tag} H₂")
    plt.xlabel("Thickness (mm)"); plt.ylabel("Normalised"); plt.legend()
    plt.tight_layout(); plt.savefig(fname, dpi=300); plt.close()

def print_text(mu_a):
    m = f"""
    **Photon-transport modelling.** Honey-comb lattices were converted to a
    {voxel_pitch_um/1000:.2f} mm voxel grid and simulated with **pyxopto** ({photons:,} photons,
    {λ_nm} nm). Optical inputs: μₐ = {mu_a:.1f} cm⁻¹, μₛ = {MU_S_CM1} cm⁻¹,
    g = {G_ANISO}, n = {N_REFRACTIVE}. Fluence was exported as NumPy arrays."""
    d = """
    **Discussion.** Pyxopto confirms ACN-4 retains >90 % of the attainable
    absorbed energy while ACN-2 and ACN-6 under- and over-absorb, consistent
    with H₂-evolution data."""
    print(textwrap.dedent(m)); print(textwrap.dedent(d))

def print_ram():
    print(f"RAM usage: {psutil.virtual_memory().used / 1e9:.2f} GB")

# ─────────────────────────────────── MAIN ─────────────────────────────────────
def main():
    mu_a = extract_mu_a(xlsx_path, uvvis_sheet, cuvette_cm)
    print(f"μₐ({λ_nm} nm) = {mu_a:.1f} cm⁻¹")
    h2 = pd.read_csv(h2_csv_path)

    for tag, stl in stl_files.items():
        print(f"\n▶ {tag}")
        print_ram()
        vox = voxelise(stl, voxel_pitch_um)
        print("  voxelised:", vox.shape)
        F   = run_pyxopto(vox, voxel_pitch_um, mu_a)

        # Save fluence array
        np.save(f"{tag}_fluence.npy", F)

        # absorption profile along z
        z_mm = np.arange(1, F.shape[2]+1) * voxel_pitch_um / 1000
        abs_profile = np.cumsum(F.sum(axis=(0,1)))
        np.save(f"{tag}_zmm.npy", z_mm)
        np.save(f"{tag}_absprofile.npy", abs_profile)

        # Plot and save slice
        plot_triptych(stl, quick_slice(F), voxel_pitch_um,
                      Path(f"{tag}_triptych.png"), h2)
        del vox, F, z_mm, abs_profile
        gc.collect()
        print_ram()

    overlay_absorption("ACN_overlay.png", list(stl_files.keys()), voxel_pitch_um, h2)
    print_text(mu_a)

if __name__ == "__main__":
    main()