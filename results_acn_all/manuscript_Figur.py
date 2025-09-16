import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mticker

# Load the data from the CSV file
try:
    df = pd.read_csv('summary_metrics.csv')
    # Sort the dataframe by geometry name to ensure consistent plot order
    # This extracts the number from 'ACN-X' and sorts by it
    df['geom_order'] = df['geom'].apply(lambda x: int(x.split('-')[1]))
    df = df.sort_values('geom_order').reset_index(drop=True)
    print("Successfully loaded and processed 'summary_metrics.csv'.")

except FileNotFoundError:
    print("CRITICAL ERROR: 'summary_metrics.csv' not found. Please ensure the file is uploaded and accessible.")
    # Terminate if file is not found, as dummy data is not useful for the user's manuscript.
    exit()


# Set a professional plot style for publication
plt.style.use('seaborn-v0_8-ticks')

# --- Create Figure with Subplots ---
# This creates a figure with two subplots, one on top of the other.
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10.5), constrained_layout=True)
fig.suptitle('Analysis of Simulated and Experimental Performance', fontsize=16, fontweight='bold')

# --- Plot (b): Bar Chart of Key Simulated Optical Metrics ---

# Set the positions and width for the bars
geoms = df['geom']
x = np.arange(len(geoms))
width = 0.25

# Plot the bars for each metric
rects1 = ax1.bar(x - width, df['phi_abs_total'], width, label='Total Absorption ($\Phi_{abs,total}$)', color='#1f77b4', zorder=10)
rects2 = ax1.bar(x, df['Uz'], width, label='Uniformity Index ($U_z$)', color='#ff7f0e', zorder=10)
rects3 = ax1.bar(x + width, df['Lpc'], width, label='Light-per-Catalyst ($L_{pc}$)', color='#2ca02c', zorder=10)


# Add some text for labels, title and axes ticks
ax1.set_ylabel('Metric Value (arbitrary units)', fontsize=12)
ax1.set_title('(b) Key Simulated Optical Metrics', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(geoms, fontsize=11)
ax1.legend(fontsize=11, loc='upper right')
ax1.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

# Add labels on top of the bars
ax1.bar_label(rects1, padding=3, fmt='%.3f', fontsize=9)
ax1.bar_label(rects2, padding=3, fmt='%.3f', fontsize=9)
ax1.bar_label(rects3, padding=3, fmt='%.3f', fontsize=9)

ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
# Set y-limit to be slightly higher than the max value for better visualization
ax1.set_ylim(0, df[['phi_abs_total', 'Uz', 'Lpc']].max().max() * 1.2)


# --- Plot (c): Correlation of Simulation and Experiment ---

x_data = df['Lpc']
y_data = df['H2_per_mg']

# Create the scatter plot of the actual data points
ax2.scatter(x_data, y_data, s=120, c='#d62728', alpha=0.9, edgecolors='k', zorder=10, label='Experimental Data')

# Calculate the linear regression
m, b = np.polyfit(x_data, y_data, 1)

# Generate points for the regression line to ensure it spans the plot
x_fit = np.linspace(x_data.min() * 0.9, x_data.max() * 1.1, 100)
y_fit = m * x_fit + b

# Plot the regression line
ax2.plot(x_fit, y_fit, color='#1f77b4', linestyle='--', linewidth=2, label=f'Linear Fit\ny = {m:.2f}x + {b:.2f}')

# Calculate R-squared value
correlation_matrix = np.corrcoef(x_data, y_data)
correlation_xy = correlation_matrix[0,1]
r_squared = correlation_xy**2

# Add the R-squared value to the plot in a prominent position
ax2.text(0.95, 0.05, f'$R^2 = {r_squared:.4f}$', transform=ax2.transAxes, fontsize=14,
         verticalalignment='bottom', horizontalalignment='right',
         bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.7))


# Add labels, title, and grid
ax2.set_xlabel('Simulated Light-per-Catalyst ($L_{pc}$)', fontsize=12)
ax2.set_ylabel('Experimental H₂ Rate (µmol g⁻¹ h⁻¹)', fontsize=12)
ax2.set_title('(c) Correlation of Simulation and Experiment', fontsize=14, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.7, zorder=0)
ax2.legend(fontsize=11)

# Ensure the plot axes are well-scaled and start from zero
ax2.set_xlim(left=0)
ax2.set_ylim(bottom=0)


# Save the final figure to a file
plt.savefig('manuscript_figure_b_c.png', dpi=300, bbox_inches='tight')

print("Figure 'manuscript_figure_b_c.png' has been generated successfully.")
print(f"R-squared for correlation plot: {r_squared:.4f}")

# Display the plot to the user
plt.show()
