#!/usr/bin/env python3
"""
Monte Carlo simulation of light distribution in 3D-printed structures
using the PyXOpto library.
"""
import sys
import gc
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib.pyplot as plt
import trimesh
import pyvista as pv

# --- PyXOpto Imports ---
# นี่คือส่วนที่สำคัญที่สุดในการเรียกใช้ PyXOpto สำหรับงาน Voxel
# เราจะใช้โมดูล mcv (Monte Carlo for Voxelized media)
# --- PyXOpto Imports ---
# เราจะใช้โมดูล mcvox (Monte Carlo for Voxelized media)
try:
    from xopto.mcvox import mc as mcv_mc
    from xopto.cl import clinfo
except ImportError:
    print("Error: PyXOpto library not found or not installed correctly.")
    print("Please ensure you have installed it from source.")
    sys.exit(1)

# psutil is used for monitoring RAM usage
try:
    import psutil
except ImportError:
    psutil = None
    print("Warning: psutil not found. RAM usage will not be reported. 'pip install psutil'")


# ───────────────────────────────── CONFIGURATION ───────────────────────────────────

# 1. File Paths
FILE_PATHS = {
    "excel_absorption": Path("Absorption coefficient calculation.xlsx"),
    "uvvis_sheet_name": "Sheet1",
    "h2_rate_csv": Path("H2_rate_vs_thickness.csv"),
    "stl_files": {
        "ACN-2": Path("PAPER/ACN-2.stl"),
        "ACN-4": Path("PAPER/ACN-4.stl"),
        "ACN-6": Path("PAPER/ACN-6.stl"),
    }
}

# 2. Simulation & Voxelization Parameters
VOXEL_PITCH_UM = 500  # Voxel size in micrometers. Smaller value = higher resolution & RAM.
SCALE_IF_SMALL_MM = 100 
SCALE_FACTOR = 1000.0   

# 3. Optical & Physical Parameters for the Monte Carlo Simulation
SIM_PARAMS = {
    "photons": 1000_000,
    "lambda_nm": 365,
    "cuvette_cm": 0.041,
    "mu_s_cm1": 120,       # Scattering coefficient (cm⁻¹)
    "g_aniso": 0.90,       # Anisotropy factor
    "n_refractive": 1.34   # Refractive index of the medium
}


# ─────────────────────────────────── UTILITIES ─────────────────────────────────────

def print_ram() -> None:
    """Prints the current virtual memory usage if psutil is available."""
    if psutil:
        mem = psutil.virtual_memory()
        print(f"RAM usage: {mem.used / 1e9:.2f} GB / {mem.total / 1e9:.2f} GB")
    else:
        print("RAM usage: psutil not installed.")

def extract_mu_a(xlsx_path: Path, sheet: str, path_cm: float, lambda_nm: float) -> float:
    # This function remains the same as it's for data preprocessing.
    try:
        df = pd.read_excel(xlsx_path, sheet_name=sheet)
    except FileNotFoundError:
        print(f"Error: Excel file not found at '{xlsx_path}'")
        sys.exit(1)
    wl = pd.to_numeric(df.iloc[2:, 2], errors='coerce').dropna().to_numpy()
    absorbance = pd.to_numeric(df.iloc[2:, 3], errors='coerce').dropna().to_numpy()
    LN_10 = 2.303
    mu_a_values = LN_10 * absorbance / path_cm
    mu_a_interpolated = np.interp(lambda_nm, wl, mu_a_values)
    return float(mu_a_interpolated)

def voxelise(stl_path: Path, pitch_um: float, min_extent_mm: float, scale_factor: float) -> npt.NDArray[np.uint8]:
    # This function also remains the same.
    try:
        mesh = trimesh.load_mesh(str(stl_path), process=False)
    except Exception as e:
        print(f"Error: Failed to load or process STL file '{stl_path}'.\n{e}")
        sys.exit(1)
    if mesh.extents.max() < min_extent_mm:
        mesh.apply_scale(scale_factor)
    vox_matrix = mesh.voxelized(pitch=pitch_um).matrix
    return vox_matrix.astype(np.uint8)

def run_pyxopto(vox: npt.NDArray[np.uint8], pitch_um: float, mu_a_cm1: float, params: Dict[str, Any]) -> npt.NDArray[np.float32]:
    """
    Runs the Monte Carlo simulation using the PyXOpto library structure.
    """
    print("   [Pyxopto] Setting up simulation...")
    pitch_m = pitch_um * 1e-6  # Convert pitch from micrometers to meters for PyXOpto

    # 1. Define Media Properties
    # PyXOpto requires optical properties in units of [1/m].
    # We must convert our input values from [1/cm].
    media = mcv_mc.mcmedium.Media(
        [
            # Medium 0: Background/Air (voxels with value 0)
            mcv_mc.mcmedium.Medium(mua=0, mus=0, g=1, n=1.0),
            # Medium 1: Our material (voxels with value 1)
            mcv_mc.mcmedium.Medium(
                mua=mu_a_cm1 * 100,             # Convert cm⁻¹ to m⁻¹
                mus=params["mu_s_cm1"] * 100, # Convert cm⁻¹ to m⁻¹
                g=params["g_aniso"],
                n=params["n_refractive"]
            )
        ]
    )

    # 2. Define the Light Source
    # We create a wide Gaussian beam to illuminate the top surface.
    # We calculate the center of the grid to position the source.
    grid_shape_m = np.array(vox.shape) * pitch_m
    source = mcv_mc.mcsource.Gaussian(
        pos=np.array([grid_shape_m[0] / 2, grid_shape_m[1] / 2, 0.0]),  # Center on top surface (z=0)
        dir=np.array([0, 0, 1]),                                         # Pointing straight down
        waist=max(grid_shape_m)                                          # Make beam wide enough to cover the object
    )
    
    # 3. Create the Simulator Object
    # This object ties the volume, properties, and source together.
    # You can specify a GPU device here if available, e.g., cl_devices=clinfo.gpu()
    mc_obj = mcv_mc.Mc(
        grid=vox,
        pitch=pitch_m,
        media=media,
        source=source
    )

    # 4. Run the Simulation
    print(f"   [Pyxopto] Simulating {params['photons']:,} photons...")
    # The run method returns trace, fluence, and detector results. We need the fluence.
    _, fluence_result, _ = mc_obj.run(params["photons"])
    print("   [Pyxopto] Simulation complete.")
    
    # The actual fluence data is in the .F attribute of the result object
    return fluence_result.F

def quick_slice(fluence_array: npt.NDArray, axis: int = 2) -> npt.NDArray:
    # This function remains the same.
    mid_point = fluence_array.shape[axis] // 2
    if axis == 0:
        return fluence_array[mid_point, :, :]
    elif axis == 1:
        return fluence_array[:, mid_point, :]
    else: # axis == 2
        return fluence_array[:, :, mid_point]

def plot_triptych(stl_path: Path, Fslice: npt.NDArray, pitch_um: float, output_path: Path, h2_df: pd.DataFrame) -> None:
    # This function remains the same.
    pv.set_plot_theme("document")
    p = pv.Plotter(off_screen=True, window_size=(600, 600))
    p.add_mesh(pv.read(str(stl_path)), color="lightsteelblue")
    p.view_isometric()
    p.set_background("white")
    
    thumb_path = output_path.with_name(output_path.stem + "_thumb.png")
    p.screenshot(thumb_path)
    p.close()

    plt.figure(figsize=(12, 4))
    
    ax1 = plt.subplot(1, 3, 1)
    ax1.imshow(plt.imread(thumb_path))
    ax1.axis("off")
    ax1.set_title(f"A: Unit Cell ({stl_path.stem})")
    
    ax2 = plt.subplot(1, 3, 2)
    mm_per_side_x = pitch_um * Fslice.shape[0] / 1000
    mm_per_side_y = pitch_um * Fslice.shape[1] / 1000
    extent = [0, mm_per_side_x, 0, mm_per_side_y]
    im = ax2.imshow(Fslice.T, vmin=0, vmax=np.percentile(Fslice, 99.5), cmap="inferno", extent=extent)
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("B: Simulated Fluence Slice")
    plt.colorbar(im, ax=ax2, shrink=0.7, label="Fluence (a.u.)")
    
    ax3 = plt.subplot(1, 3, 3)
    exp_data = h2_df[h2_df.geom == stl_path.stem]
    if not exp_data.empty:
        ax3.plot(exp_data.thick_mm, exp_data.rate, "o-", color='royalblue')
        ax3.set_title("C: Experimental H₂ Rate")
    else:
        ax3.set_title("C: No Experimental Data")
    ax3.set_xlabel("Thickness (mm)")
    ax3.set_ylabel("H₂ rate (µmol h⁻¹)")
    ax3.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    thumb_path.unlink(missing_ok=True)
    print(f"   -> Saved triptych plot to '{output_path}'")

# The overlay plot function does not need changes.
def overlay_absorption_plot(output_dir: Path, stl_tags: List[str], h2_df: pd.DataFrame) -> None:
    plt.figure(figsize=(6, 5))
    for tag in stl_tags:
        z_mm = np.load(output_dir / f"{tag}_zmm.npy")
        abs_profile = np.load(output_dir / f"{tag}_absprofile.npy")
        plt.plot(z_mm, abs_profile / abs_profile.max(), '-', label=f"{tag} Sim. Absorption")
        exp_data = h2_df[h2_df.geom == tag]
        if not exp_data.empty:
            plt.scatter(exp_data.thick_mm, exp_data.rate / exp_data.rate.max(),
                        marker='o', s=60, edgecolors='k', facecolors='none', 
                        label=f"{tag} Exp. H₂ Rate")

    plt.xlabel("Structure Thickness (mm)")
    plt.ylabel("Normalized Value")
    plt.title("Simulated Absorption vs. Experimental Activity")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    output_path = output_dir / "ACN_overlay_comparison.png"
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"\n-> Saved overlay plot to '{output_path}'")


# ─────────────────────────────────── MAIN EXECUTION ──────────────────────────────────
def main():
    """
    Main function to run the entire simulation and analysis pipeline.
    """
    output_dir = Path(f"results_{datetime.now():%Y-%m-%d_%H-%M-%S}")
    output_dir.mkdir(exist_ok=True)
    print(f"Results will be saved in: '{output_dir}'")

    # --- 1. Load Initial Data ---
    mu_a = extract_mu_a(
        FILE_PATHS["excel_absorption"],
        FILE_PATHS["uvvis_sheet_name"],
        SIM_PARAMS["cuvette_cm"],
        SIM_PARAMS["lambda_nm"]
    )
    print(f"μₐ({SIM_PARAMS['lambda_nm']} nm) = {mu_a:.2f} cm⁻¹")
    
    try:
        h2_df = pd.read_csv(FILE_PATHS["h2_rate_csv"])
    except FileNotFoundError:
        print(f"Error: H₂ rate CSV file not found at '{FILE_PATHS['h2_rate_csv']}'")
        sys.exit(1)

    # --- 2. Process Each STL File ---
    for tag, stl_path in FILE_PATHS["stl_files"].items():
        print(f"\n▶ Processing geometry: {tag} ({stl_path})")
        print_ram()

        vox = voxelise(stl_path, VOXEL_PITCH_UM, SCALE_IF_SMALL_MM, SCALE_FACTOR)
        print(f"  Voxelized grid shape: {vox.shape}")
        
        # This now calls our rewritten function
        fluence = run_pyxopto(vox, VOXEL_PITCH_UM, mu_a, SIM_PARAMS)

        # --- 3. Save & Analyze Results (No changes needed here) ---
        np.save(output_dir / f"{tag}_fluence.npy", fluence)

        z_mm = np.arange(1, fluence.shape[2] + 1) * VOXEL_PITCH_UM / 1000
        absorption_profile = np.cumsum(fluence.sum(axis=(0, 1)))
        np.save(output_dir / f"{tag}_zmm.npy", z_mm)
        np.save(output_dir / f"{tag}_absprofile.npy", absorption_profile)
        
        plot_triptych(
            stl_path,
            quick_slice(fluence),
            VOXEL_PITCH_UM,
            output_dir / f"{tag}_triptych.png",
            h2_df
        )
        
        del vox, fluence, z_mm, absorption_profile
        gc.collect()
        print_ram()

    # --- 4. Final Comparison Plot ---
    if len(FILE_PATHS["stl_files"]) > 0:
        overlay_absorption_plot(output_dir, list(FILE_PATHS["stl_files"].keys()), h2_df)
    
    print("\n✅ Pipeline finished successfully.")


if __name__ == "__main__":
    main()