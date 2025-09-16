import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import argparse

def load_simulation_data(json_filepath):
    """Loads simulation data from a JSON file."""
    with open(json_filepath, 'r') as f:
        data = json.load(f)
    return data

def visualize_data(data, title="Simulation Voxel Absorption"):
    """
    Visualizes the voxel absorption data as a 3D scatter plot.
    """
    active_voxels = data.get('activeVoxels', [])
    if not active_voxels:
        print("No active voxels found in the data to visualize.")
        return

    model_info = data.get('modelInfo', {})
    voxel_size = model_info.get('voxelSize', 1.0)
    bounding_box_min = model_info.get('boundingBoxMin', {'x': 0, 'y': 0, 'z': 0})
    
    max_absorption = data.get('maxAbsorption', 0)

    world_x_coords = []
    world_y_coords = []
    world_z_coords = []
    absorptions = []

    for voxel_data in active_voxels:
        coords = voxel_data.get('coordinates', {})
        absorption = voxel_data.get('absorption', 0)

        # Calculate world coordinates (center of the voxel)
        wx = bounding_box_min.get('x', 0) + (coords.get('x', 0) + 0.5) * voxel_size
        wy = bounding_box_min.get('y', 0) + (coords.get('y', 0) + 0.5) * voxel_size
        wz = bounding_box_min.get('z', 0) + (coords.get('z', 0) + 0.5) * voxel_size

        world_x_coords.append(wx)
        world_y_coords.append(wy)
        world_z_coords.append(wz)
        absorptions.append(absorption)

    # Normalize absorption values for coloring
    # If max_absorption is 0, all normalized values will be 0
    if max_absorption > 0:
        normalized_absorptions = np.array(absorptions) / max_absorption
    else:
        normalized_absorptions = np.zeros(len(absorptions))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Create the scatter plot
    # 'coolwarm' colormap: blue (low) -> white -> red (high)
    # 'viridis', 'plasma', 'inferno' are also good alternatives
    scatter = ax.scatter(world_x_coords, world_y_coords, world_z_coords, 
                         c=normalized_absorptions, cmap='coolwarm', s=50, alpha=0.8)

    # Add a color bar
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.7, aspect=20)
    cbar.set_label('Normalized Absorption')

    ax.set_xlabel('X (world units)')
    ax.set_ylabel('Y (world units)')
    ax.set_zlabel('Z (world units)')
    ax.set_title(title)

    # Attempt to make aspect ratio somewhat equal, might need adjustment based on data
    # For scatter plots, auto-scaling is often sufficient.
    # If you need strict equal aspect, it's more complex in 3D.
    # ax.set_aspect('equal') # This doesn't work directly for 3D scatter in the same way as 2D.
    
    # Set axis limits to tightly bound the data, or use auto-scaling
    if world_x_coords: # Check if there's data
        ax.set_xlim([min(world_x_coords) - voxel_size, max(world_x_coords) + voxel_size])
        ax.set_ylim([min(world_y_coords) - voxel_size, max(world_y_coords) + voxel_size])
        ax.set_zlim([min(world_z_coords) - voxel_size, max(world_z_coords) + voxel_size])


    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize 3D Monte Carlo simulation results from a JSON file.")
    parser.add_argument("json_file", help="Path to the simulation_results.json file")
    args = parser.parse_args()

    try:
        print(f"Loading data from: {args.json_file}")
        sim_data = load_simulation_data(args.json_file)
        if sim_data:
            plot_title = f"Voxel Absorption - {args.json_file.split('/')[-1]}" # Use filename in title
            visualize_data(sim_data, title=plot_title)
        else:
            print("Failed to load simulation data.")
            
    except FileNotFoundError:
        print(f"Error: File not found at {args.json_file}")
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {args.json_file}. Ensure it's a valid JSON.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
