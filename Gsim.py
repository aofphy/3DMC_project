import numpy as np
import matplotlib.pyplot as plt
from stl import mesh # ต้องติดตั้ง: pip install numpy-stl
from mpl_toolkits.mplot3d.art3d import Poly3DCollection # สำหรับการพล็อต STL
import os # สำหรับตรวจสอบการมีอยู่ของไฟล์

# --- Configuration Parameters (พารามิเตอร์การตั้งค่า) ---
# Optical properties of the material (คุณสมบัติทางแสงของวัสดุ)
MU_A = 45.0  # Absorption coefficient (สัมประสิทธิ์การดูดกลืน) (cm^-1) - Updated for 474 nm
MU_S = 18.5 # Scattering coefficient (สัมประสิทธิ์การกระเจิง) (cm^-1) - Updated for 474 nm
G = 0.72     # Anisotropy factor (ปัจจัย Anisotropy, -1 ถึง 1) - Updated for 474 nm

# Simulation parameters (พารามิเตอร์การจำลอง)
NUM_PHOTONS = 100000 # ลดจำนวนโฟตอนลงเพื่อลดเวลาการคำนวณต่อรอบ
# Note: For very complex STL, higher resolution will lead to significantly longer simulation times.
STRUCTURE_RESOLUTION = 30 # Number of voxels along the longest dimension (จำนวน Voxel ตามมิติที่ยาวที่สุด) - Increased for better resolution

# --- Monte Carlo Core Functions (ฟังก์ชันหลักของ Monte Carlo) ---

def get_random_path_length(total_coeff):
    """Calculates the distance a photon travels before its next interaction."""
    if total_coeff == 0:
        return float('inf') # Transparent material (วัสดุโปร่งใส)
    return -np.log(np.random.rand()) / total_coeff

def get_scatter_direction(current_dir, g):
    """Calculates a new photon direction after scattering using Henyey-Greenstein."""
    # Henyey-Greenstein phase function for cos(theta) (ฟังก์ชันเฟส Henyey-Greenstein สำหรับ cos(theta))
    if g == 0: # Isotropic scattering (การกระเจิงแบบ Isotropic)
        cos_theta = 2 * np.random.rand() - 1
    else:
        # Using two random numbers for robustness in Henyey-Greenstein, though one is common.
        rand_val1 = np.random.rand()
        cos_theta = (1 / (2 * g)) * (1 + g**2 - ((1 - g**2) / (1 - g + 2 * g * rand_val1))**2)

    sin_theta = np.sqrt(max(0, 1 - cos_theta**2)) # Ensure non-negative argument for sqrt
    phi = 2 * np.pi * np.random.rand() # Azimuthal angle (มุม Azimuthal)

    # Find two orthogonal vectors to current_dir (หาสองเวกเตอร์ตั้งฉากกับ current_dir)
    # Handle cases where current_dir is aligned with an axis to avoid division by zero or singularity.
    if np.abs(current_dir[2]) > 0.99: # If current_dir is close to Z-axis (up/down)
        axis_x = np.array([1.0, 0.0, 0.0]) # Use X as first orthogonal axis
    else:
        # Cross product with Z-axis to get an orthogonal vector in XY plane
        axis_x = np.cross(current_dir, np.array([0.0, 0.0, 1.0]))
        axis_x = axis_x / np.linalg.norm(axis_x) # Normalize

    axis_y = np.cross(current_dir, axis_x)
    axis_y = axis_y / np.linalg.norm(axis_y) # Normalize

    # Calculate new direction in local coordinate system, then transform back to global.
    new_dir = (current_dir * cos_theta +
               axis_x * (sin_theta * np.cos(phi)) +
               axis_y * (sin_theta * np.sin(phi)))
    return new_dir / np.linalg.norm(new_dir) # Normalize


def run_monte_carlo_simulation(voxel_structure, mu_a, mu_s, g, num_photons, 
                                voxel_world_min, voxel_size_world, total_sim_dims):
    """
    Runs the Monte Carlo simulation on a given voxelized structure.
    voxel_structure: a 3D numpy boolean array (True for material, False for empty)
    voxel_world_min: The world coordinates of the minimum corner of the voxel grid.
    voxel_size_world: The real-world size of each voxel.
    total_sim_dims: The dimensions of the voxel grid (e.g., (20,20,20)).
    """
    total_coeff = mu_a + mu_s
    absorption_map = np.zeros(total_sim_dims, dtype=int) # Use actual sim dims based on STL bbox
    max_absorption = 0

    # Light source: position just above the highest point of the voxel grid
    # Ensure source is above the highest possible Z-coordinate of the voxel structure
    initial_z_source = voxel_world_min[2] + total_sim_dims[2] * voxel_size_world + voxel_size_world * 0.5

    # Initial photon direction: straight down
    initial_dir = np.array([0.0, 0.0, -1.0])

    print("\nกำลังเริ่มการจำลองโฟตอน...")
    # Progress bar parameters
    progress_interval = num_photons // 10 if num_photons >= 10 else 1
    for i in range(num_photons):
        # Progress indicator
        if (i + 1) % progress_interval == 0 or i == num_photons - 1:
            print(f"  จำลองโฟตอนที่ {i + 1}/{num_photons} ({(i + 1) / num_photons * 100:.1f}%)")

        # For a pencil beam, set a fixed initial XY position.
        # Example: center of the top surface projection of the voxel grid.
        # If you want the pencil beam at a specific coordinate, replace these lines.
        center_x_world = voxel_world_min[0] + (total_sim_dims[0] * voxel_size_world) / 2.0
        center_y_world = voxel_world_min[1] + (total_sim_dims[1] * voxel_size_world) / 2.0
        initial_x_world = center_x_world
        initial_y_world = center_y_world
        
        photon_pos_world = np.array([initial_x_world, initial_y_world, initial_z_source])
        photon_dir = initial_dir.copy()

        # Limit interactions per photon to prevent infinite loops in highly transparent materials
        # This is a safety measure; real photons would eventually exit or be absorbed.
        max_interactions = 5000 
        current_interactions = 0

        while current_interactions < max_interactions:
            s = get_random_path_length(total_coeff)

            # Move photon
            photon_pos_world += photon_dir * s

            # Convert world position to voxel coordinates (0 to total_sim_dims[d]-1)
            # Use floor and clamp to ensure indices are within valid range
            vx = int(np.floor((photon_pos_world[0] - voxel_world_min[0]) / voxel_size_world))
            vy = int(np.floor((photon_pos_world[1] - voxel_world_min[1]) / voxel_size_world))
            vz = int(np.floor((photon_pos_world[2] - voxel_world_min[2]) / voxel_size_world))

            # Check if photon is outside the *entire* conceptual simulation volume bounds
            if not (0 <= vx < total_sim_dims[0] and \
                    0 <= vy < total_sim_dims[1] and \
                    0 <= vz < total_sim_dims[2]):
                break # Photon exited the simulation volume

            # Check if photon is in an active voxel (part of the object material)
            if voxel_structure[vx, vy, vz]:
                # Decide if absorbed or scattered
                if total_coeff == 0 or np.random.rand() < (mu_a / total_coeff): # Absorbed
                    absorption_map[vx, vy, vz] += 1
                    if absorption_map[vx, vy, vz] > max_absorption:
                        max_absorption = absorption_map[vx, vy, vz]
                    break # Photon absorbed, stop tracking
                else: # Scattered
                    photon_dir = get_scatter_direction(photon_dir, g)
            else:
                # Photon is in empty space within the simulation volume (e.g., surrounding resin)
                # It continues traveling without interaction.
                # If it travels too far below or above the structure, it's considered exited.
                if photon_pos_world[2] < (voxel_world_min[2] - voxel_size_world * 2) or \
                   photon_pos_world[2] > (initial_z_source + voxel_size_world * 2):
                    break
            
            current_interactions += 1 # Increment interaction count

    print("การจำลองโฟตอนเสร็จสมบูรณ์.")
    return absorption_map, max_absorption

# --- STL Loading and Voxelization (Placeholder for robust voxelization) ---
def load_and_voxelize_stl(file_path, resolution_param):
    """
    Loads an STL file and determines its bounding box and desired voxel dimensions.
    Returns a programmatically generated simple shape (sphere) scaled to fit the STL's bounding box
    for the Monte Carlo simulation, as robust voxelization is complex in this environment.
    """
    min_coords_world = np.zeros(3)
    max_coords_world = np.zeros(3)
    loaded_mesh = None # Initialize loaded_mesh to None
    
    try:
        your_mesh = mesh.Mesh.from_file(file_path)
        print(f"ไฟล์ STL '{file_path}' โหลดสำเร็จแล้ว.")
        
        # Get bounding box of the STL
        all_vertices = your_mesh.vectors.reshape(-1, 3)
        min_coords_world = all_vertices.min(axis=0)
        max_coords_world = all_vertices.max(axis=0)
        loaded_mesh = your_mesh # Store the loaded mesh
        print(f"STL Bounding Box (World Coords): Min {min_coords_world}, Max {max_coords_world}")

        # Calculate dimensions of the bounding box
        dims_world = max_coords_world - min_coords_world
        longest_dim_world = np.max(dims_world)

        # Determine voxel size based on the longest dimension and desired resolution
        # Add a small buffer to voxel_size_world to ensure entire object fits
        voxel_size_world = longest_dim_world / (resolution_param - 1) if resolution_param > 1 else longest_dim_world 
        
        # Calculate the actual dimensions of the voxel grid (may not be exactly `resolution_param` in all axes)
        total_sim_dims = np.ceil(dims_world / voxel_size_world).astype(int)
        
        # Ensure minimum dimension is at least 1 (though it should be positive if STL has volume)
        total_sim_dims[total_sim_dims == 0] = 1 
        total_sim_dims[total_sim_dims < 5] = 5 # Minimum voxel dimension to prevent issues on very small models

        print(f"ขนาด Voxel ที่คำนวณได้: {voxel_size_world:.4f} หน่วย")
        print(f"มิติของกริด Voxel สำหรับการจำลอง: {total_sim_dims[0]}x{total_sim_dims[1]}x{total_sim_dims[2]}")

    except Exception as e:
        print(f"เกิดข้อผิดพลาดในการโหลดหรือประมวลผลไฟล์ STL: {e}")
        print("กำลังใช้ Bounding Box เริ่มต้นและสันนิษฐานว่ามีขนาด 1x1x1 หน่วยสำหรับ placeholder.")
        min_coords_world = np.array([0.0, 0.0, 0.0])
        max_coords_world = np.array([1.0, 1.0, 1.0])
        voxel_size_world = 1.0 / resolution_param # Default to 1 unit cube divided by resolution
        total_sim_dims = np.array([resolution_param, resolution_param, resolution_param])

    # --- Create a spherical placeholder voxel structure ---
    # This structure's size will be scaled by total_sim_dims and voxel_size_world
    
    simulation_voxel_structure = np.zeros(total_sim_dims, dtype=bool)
    
    # Make a sphere within these dimensions
    center_x, center_y, center_z = total_sim_dims[0] // 2, total_sim_dims[1] // 2, total_sim_dims[2] // 2
    # Radius based on the smallest dimension to ensure it fits, with some padding
    radius = (np.min(total_sim_dims) / 2) * 0.8 # 80% of half the smallest dimension
    if radius <= 1: radius = 1 # Minimum radius to ensure a sphere is formed

    for x in range(total_sim_dims[0]):
        for y in range(total_sim_dims[1]):
            for z in range(total_sim_dims[2]):
                if (x - center_x)**2 + (y - center_y)**2 + (z - center_z)**2 <= radius**2:
                    simulation_voxel_structure[x, y, z] = True
    
    print(f"ได้สร้างโครงสร้าง Voxel แบบทรงกลม (placeholder) ขนาด {total_sim_dims[0]}x{total_sim_dims[1]}x{total_sim_dims[2]} สำหรับการจำลอง Monte Carlo แล้ว")
    print("Placeholder นี้จะถูกปรับขนาดให้พอดีกับ Bounding Box ของไฟล์ STL ที่คุณโหลด (หากโหลดสำเร็จ).")
    
    return simulation_voxel_structure, min_coords_world, voxel_size_world, total_sim_dims, loaded_mesh


def plot_stl_mesh(stl_mesh_object, title="STL Model"):
    """
    Plots the loaded STL mesh in a 3D view.
    """
    if stl_mesh_object is None:
        print("ไม่มีข้อมูล STL mesh สำหรับแสดงผล")
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Create a Poly3DCollection from the mesh vectors
    # The `stl_mesh_object.vectors` contains the triangles (each row is a triangle, with 3 vertices)
    mesh_collection = Poly3DCollection(stl_mesh_object.vectors)
    mesh_collection.set_edgecolor('k')  # Add black edges for better visibility
    mesh_collection.set_facecolor('gray') # Set a default face color
    ax.add_collection3d(mesh_collection)

    # Auto-scale axes to fit the mesh
    scale = stl_mesh_object.points.flatten() # Get all coordinate values
    ax.auto_scale_xyz(scale, scale, scale)

    ax.set_title(title, fontsize=16)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    ax.set_box_aspect([1,1,1]) # Equal aspect ratio for a more natural view
    plt.tight_layout()
    plt.show()


# --- Main Execution (การทำงานหลัก) ---
if __name__ == "__main__":
    print("ยินดีต้อนรับสู่โปรแกรมจำลองการกระจายแสงด้วย Monte Carlo ในโครงสร้าง 3 มิติ!")
    print("โปรแกรมนี้จะช่วยให้คุณเข้าใจว่าแสงเดินทางและถูกดูดกลืนอย่างไรภายในวัสดุที่พิมพ์ 3 มิติ")
    print("โปรดทราบว่า: การจำลองนี้จะใช้โครงสร้างทรงกลมเป็น Placeholder สำหรับการคำนวณ Monte Carlo โดยจะปรับขนาดให้เข้ากับ Bounding Box ของไฟล์ STL ที่คุณโหลด (หากโหลดสำเร็จ) การ Voxelization ของ STL ที่ซับซ้อนโดยสมบูรณ์ต้องใช้ไลบรารีเพิ่มเติม")

    stl_file_path = input("\nโปรดป้อนพาธของไฟล์ STL ของคุณ (เช่น 'model.stl') หรือกด Enter เพื่อใช้โครงสร้างทรงกลมเริ่มต้น: ").strip()

    loaded_stl_mesh_data = None # To store the mesh data if loaded

    if stl_file_path and os.path.exists(stl_file_path):
        print(f"กำลังโหลดไฟล์ STL จาก: '{stl_file_path}'...")
        simulation_voxel_structure, voxel_world_min_coords, voxel_size_world_units, sim_dims, loaded_stl_mesh_data = load_and_voxelize_stl(stl_file_path, STRUCTURE_RESOLUTION)
        
        if loaded_stl_mesh_data:
            print(f"\nกำลังแสดงผลโมเดล STL ดั้งเดิม: {os.path.basename(stl_file_path)}...")
            plot_stl_mesh(loaded_stl_mesh_data, title=f"Original STL Model: {os.path.basename(stl_file_path)}")
        else:
            print(f"ไม่สามารถโหลดข้อมูล mesh จาก '{stl_file_path}' เพื่อแสดงผลได้")
    else:
        if stl_file_path:
            print(f"ไม่พบไฟล์: '{stl_file_path}' กำลังใช้โครงสร้างทรงกลมเริ่มต้นสำหรับการจำลอง.")
        else:
            print("ไม่ได้ระบุพาธไฟล์ STL กำลังใช้โครงสร้างทรงกลมเริ่มต้นสำหรับการจำลอง.")

        # Default sphere parameters if no STL or file not found
        sim_dims = np.array([STRUCTURE_RESOLUTION, STRUCTURE_RESOLUTION, STRUCTURE_RESOLUTION])
        simulation_voxel_structure = np.zeros(sim_dims, dtype=bool)
        
        center_x, center_y, center_z = sim_dims[0] // 2, sim_dims[1] // 2, sim_dims[2] // 2
        radius = (np.min(sim_dims) / 2) * 0.8
        if radius <= 1: radius = 1
        for x in range(sim_dims[0]):
            for y in range(sim_dims[1]):
                for z in range(sim_dims[2]):
                    if (x - center_x)**2 + (y - center_y)**2 + (z - center_z)**2 <= radius**2:
                        simulation_voxel_structure[x, y, z] = True
        
        voxel_world_min_coords = np.array([0.0, 0.0, 0.0]) # Assume starts at origin for default
        voxel_size_world_units = 1.0 # Assume each voxel is 1 unit for default

    print(f"\nกำลังรันการจำลอง Monte Carlo ด้วยโฟตอน {NUM_PHOTONS} ตัว...")
    absorption_map, max_absorption = run_monte_carlo_simulation(
        simulation_voxel_structure, MU_A, MU_S, G, NUM_PHOTONS, 
        voxel_world_min_coords, voxel_size_world_units, simulation_voxel_structure.shape
    )
    print("การจำลองเสร็จสมบูรณ์ กำลังแสดงผลลัพธ์...")

    # --- Visualization (การแสดงผล) ---
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Normalize absorption data to 0-1 for colormap
    normalized_absorption = absorption_map / max_absorption if max_absorption > 0 else np.zeros_like(absorption_map)

    # Create colormap: blue (low absorption) to red (high absorption)
    cmap = plt.cm.get_cmap('jet') # Using 'jet' colormap
    colors = cmap(normalized_absorption)
    
    # Make empty space transparent and control opacity of material based on absorption
    # The alpha channel (last dimension) controls transparency.
    # Set alpha to 0 for non-material voxels.
    colors[simulation_voxel_structure == False, 3] = 0.0 
    # For material voxels, set alpha based on whether light was absorbed there.
    # If absorbed, higher opacity (0.8). If material but no absorption, very low opacity (0.08).
    colors[simulation_voxel_structure == True, 3] = np.where(
        normalized_absorption[simulation_voxel_structure == True] > 0, 0.8, 0.08
    )

    # Plot voxels
    ax.voxels(simulation_voxel_structure, facecolors=colors, edgecolors='grey', alpha=0.5) # alpha for overall transparency of edges

    # Add color bar
    m = plt.cm.ScalarMappable(cmap=cmap)
    m.set_array(normalized_absorption)
    cbar = fig.colorbar(m, ax=ax, shrink=0.5, aspect=10)
    cbar.set_label('ระดับการดูดกลืนแสง (ต่ำ: น้ำเงิน, สูง: แดง)', rotation=270, labelpad=15, fontsize=12)
    cbar.ax.tick_params(labelsize=10)


    ax.set_title('ผลลัพธ์การดูดกลืนแสงจาก Monte Carlo ในโครงสร้าง 3 มิติ', fontsize=16)
    ax.set_xlabel('แกน X (Voxel Index)', fontsize=12)
    ax.set_ylabel('แกน Y (Voxel Index)', fontsize=12)
    ax.set_zlabel('แกน Z (Voxel Index)', fontsize=12)
    ax.set_box_aspect([1,1,1]) # Equal aspect ratio
    plt.tight_layout() # Adjust layout to prevent labels overlapping
    plt.show()

    # --- Meaning of the Result (ความหมายของผลลัพธ์) ---
    print("\n--- ความหมายของผลลัพธ์การจำลอง ---")
    print("กราฟ 3 มิติที่แสดงผลคือ 'แผนที่การดูดกลืนแสง' ภายในโครงสร้าง Voxel ที่จำลองขึ้นมาครับ:")
    print("  - **Voxel สีแดง (พื้นที่ที่มีการดูดกลืนแสงสูง):** หมายถึงบริเวณที่แสงเดินทางไปถึงและถูกดูดกลืนไปเป็นจำนวนมาก ซึ่งในบริบทของการพิมพ์ 3 มิติ (โดยเฉพาะเทคโนโลยีที่ใช้แสง เช่น SLA/DLP) บริเวณเหล่านี้คือส่วนที่วัสดุ (เช่น เรซิน) จะเกิดปฏิกิริยาการบ่ม (curing) หรือแข็งตัวขึ้น")
    print("  - **Voxel สีน้ำเงินหรือโปร่งใส (พื้นที่ที่มีการดูดกลืนแสงต่ำ/ไม่มี):** หมายถึงบริเวณที่แสงเดินทางไปไม่ถึง หรือไปถึงน้อยมาก ซึ่งในทางปฏิบัติ บริเวณเหล่านี้อาจไม่เกิดการบ่มหรือไม่แข็งตัวอย่างสมบูรณ์ ทำให้ชิ้นงานมีข้อบกพร่อง เช่น ไม่แข็งแรงพอ หรือมีรูพรุน")
    
    print("\nจากผลลัพธ์นี้ คุณสามารถ:")
    print("1.  **ประเมินความลึกของการบ่ม (Curing Depth):** ดูว่าแสงสามารถทะลุทะลวงเข้าไปในวัสดุได้ลึกแค่ไหน ยิ่งค่า `MU_A` (Absorption Coefficient) ต่ำ และ `MU_S` (Scattering Coefficient) ต่ำ แสงก็จะยิ่งทะลุได้ลึก")
    print("2.  **ตรวจสอบความสม่ำเสมอของการบ่ม (Curing Uniformity):** สังเกตว่าการดูดกลืนแสงกระจายตัวสม่ำเสมอทั่วทั้งโครงสร้างหรือไม่ หากมีบริเวณที่เป็นสีแดงเข้มมากในขณะที่บริเวณใกล้เคียงเป็นสีน้ำเงินอ่อน อาจบ่งชี้ถึงการบ่มที่ไม่สม่ำเสมอ")
    print("3.  **ทำความเข้าใจผลกระทบของคุณสมบัติวัสดุ:**")
    print("    * **`MU_A` (Absorption Coefficient):** หากเพิ่มค่านี้ แสงจะถูกดูดกลืนเร็วขึ้นใกล้พื้นผิว ทำให้การบ่มเกิดขึ้นตื้นกว่าเดิม Voxel สีแดงจะปรากฏอยู่ใกล้แหล่งกำเนิดแสงมากขึ้นและบริเวณที่ลึกกว่าจะกลายเป็นสีน้ำเงิน/โปร่งใส")
    print("    * **`MU_S` (Scattering Coefficient):** หากเพิ่มค่านี้ แสงจะกระเจิงมากขึ้น ทำให้การกระจายแสงไม่เป็นเส้นตรงและแพร่กระจายไปด้านข้างมากขึ้น แสงอาจเดินทางไปถึงพื้นที่ที่ถูกบังได้ แต่ความเข้มอาจลดลงเร็วขึ้น Voxel สีแดงอาจกระจายตัวกว้างขึ้นแต่ความเข้มลดลง")
    print("    * **`G` (Anisotropy Factor):** ควบคุมทิศทางการกระเจิง")
    print("        * `G` ใกล้ 1 (เช่น 0.8): แสงกระเจิงไปข้างหน้าเป็นส่วนใหญ่ ทำให้แสงยังคงเดินทางไปในทิศทางเดิมได้ดี แต่ก็ยังมีการกระจายตัวเล็กน้อย")
    print("        * `G` ใกล้ 0: แสงกระเจิงแบบ Isotropic (ทุกทิศทางเท่ากัน) ทำให้แสงกระจายตัวออกไปด้านข้างและด้านหลังมากขึ้น การทะลุทะลวงในแนวดิ่งอาจลดลง")
    print("        * `G` ใกล้ -1: แสงกระเจิงกลับหลังเป็นส่วนใหญ่ ซึ่งอาจทำให้แสงสะท้อนกลับออกจากวัสดุมากขึ้นและลดประสิทธิภาพการบ่มภายใน")
    print("4.  **ระบุจุดบกพร่องที่อาจเกิดขึ้น:** บริเวณที่เป็นสีน้ำเงินหรือโปร่งใสในแผนที่การดูดกลืนแสง เป็นจุดที่อาจเกิดการบ่มไม่สมบูรณ์และนำไปสู่ข้อบกพร่องในชิ้นงานที่พิมพ์")

    print("\nโดยรวมแล้ว การจำลองนี้เป็นเครื่องมือที่มีคุณค่าในการทำความเข้าใจปฏิสัมพันธ์ระหว่างแสงกับวัสดุ 3 มิติ ซึ่งช่วยในการปรับปรุงการออกแบบวัสดุ พารามิเตอร์การพิมพ์ และคุณภาพของชิ้นงาน 3 มิติได้อย่างมีประสิทธิภาพครับ")

    print("\n--- ข้อจำกัดและข้อควรพิจารณาเพิ่มเติม (เหมือนที่แจ้งในโค้ด) ---")
    print("- **การ Voxelization ของ STL:** การสาธิต Python ปัจจุบันใช้โครงสร้าง placeholder (ทรงกลม) สำหรับโครงสร้าง 3 มิติในการจำลอง Monte Carlo จริงๆ การ Voxelization ที่สมบูรณ์และแข็งแกร่งของไฟล์ STL ใดๆ (รวมถึงการทดสอบจุดในตาข่ายที่ซับซ้อน) นั้นเกี่ยวข้องกับการเขียนโค้ดที่ซับซ้อนใน Python เพียวๆ และโดยทั่วไปต้องใช้ไลบรารีเฉพาะทางเช่น `trimesh` หรือ `scipy.ndimage` ซึ่งอาจไม่สามารถติดตั้งได้ในสภาพแวดล้อมนี้")
    print("- **การแสดงผล 3D แบบโต้ตอบ:** Matplotlib ให้กราฟ 3D แบบสถิต สำหรับการหมุนและการซูม 3D แบบโต้ตอบและเรียลไทม์ที่คล้ายกับเวอร์ชัน HTML/Three.js จะต้องใช้ไลบรารีการแสดงผล Python ขั้นสูงเพิ่มเติม (เช่น `vispy`, `vedo` หรือการรวมเข้ากับเฟรมเวิร์กเว็บ) ซึ่งเกินขอบเขตของบล็อก Python ที่บรรจุในตัวเองในสภาพแวดล้อมนี้")
    print("- **ประสิทธิภาพ:** สำหรับจำนวนโฟตอนที่มากหรือความละเอียด Voxel ที่สูงมาก Python (โดยเฉพาะอย่างยิ่งหากไม่มีส่วนขยายที่คอมไพล์สำหรับลูปหลัก) อาจทำงานช้ากว่าเอ็นจิน V8 ของ JavaScript หรือ C++")
    print("\nสคริปต์ Python นี้แสดงให้เห็นถึงตรรกะหลักของ Monte Carlo สำหรับการขนส่งแสงภายในกริด Voxel 3 มิติ.")
