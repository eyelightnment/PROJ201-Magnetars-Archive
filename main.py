import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
import cv2
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from scipy.signal import find_peaks
from PIL import Image

# Set the path to CSV data folder
folder_path = './AllData'

time_bin_no = 250
energy_bin_no = 150
logged_energy_bin_no = 150  # Logged meaning logarithm

blur_coefficient = 2

#these values are manually entered, should get them from input csv's
min_time = 0
start_time = -0.15
min_time = min(min_time, start_time)
max_time = -1 #find from file
min_energy = 10**10 #find from file
max_energy = -1 #find from file

count_treshold = 2 # manual for now, filter for bg noise

# List all CSV files in the folder
csv_files = [file for file in os.listdir(folder_path) if file.endswith('.csv')]

# Ensure output directory exists
output_dir = "heatmaps"
raw_output_dir = "heatmapDataRaw"
os.makedirs(output_dir, exist_ok=True)
os.makedirs(raw_output_dir, exist_ok=True)

#---------------------------BURST CLASSIFICATION-------------------------------------
# Output directory for classified heatmaps
classification_dirs = ["Single_Pulse", "Multiple_Pulses", "Complex", "Unknown"]
base_output_dir = "classified_heatmaps"
#base_output_dir = "debug_dir"

# Delete all contents of the classified heatmaps directory
if os.path.exists(base_output_dir):
    shutil.rmtree(base_output_dir)  # Deletes the directory and its contents
os.makedirs(base_output_dir, exist_ok=True)  # Recreate the base directory

for classification in classification_dirs:
    os.makedirs(os.path.join(base_output_dir, classification), exist_ok=True)

# Delete all contents of the classified heatmaps directory - for raw
if os.path.exists(raw_output_dir):
    shutil.rmtree(raw_output_dir)  # Deletes the directory and its contents
os.makedirs(raw_output_dir, exist_ok=True)  # Recreate the base directory

for classification in classification_dirs:
    os.makedirs(os.path.join(raw_output_dir, classification), exist_ok=True)

def detect_pulses(heatmap):
    heatmap_array = heatmap.values
    heatmap_normalized = cv2.normalize(heatmap_array, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_normalized = heatmap_normalized.astype(np.uint8)

    # Analyze the vertical profile (sum of intensity along rows) for peak detection
    vertical_profile = heatmap_normalized.sum(axis=0)
    
    # Define a window size and percentile for local thresholding
    window_size = 15  # Number of neighboring points to consider
    percentile = 85

    # Calculate the local threshold as a rolling percentile
    local_threshold = np.array(
        [np.percentile(vertical_profile[max(0, i - window_size):min(len(vertical_profile), i + window_size)], percentile)
        for i in range(len(vertical_profile))])

    # Detect peaks using the local threshold
    peaks, properties = find_peaks(vertical_profile, height=local_threshold , distance = 10 , prominence = 200)
    #---------------------DEBUG------------------------------------------------------------------   
    """
    plt.figure(figsize=(10, 6))
    plt.plot(vertical_profile, label="Vertical Profile", color="blue")
    plt.plot(local_threshold, label="Local Threshold", color="green", linestyle="--")
    plt.scatter(peaks, vertical_profile[peaks], color="red", label="Detected Peaks")
    plt.title("Vertical Profile and Detected Peaks")
    plt.xlabel("Index (Rows)")
    plt.ylabel("Summed Intensity")
    plt.legend()
    plt.grid(True)
    plt.show()
    """
    #---------------------------------------------------------------------------------------------

    # Extract peak heights and their indices
    pulse_features=[]
    for i, peak in enumerate(peaks):
        peak_height = properties['peak_heights'][i]
        pulse_features.append({
            'x': peak,  # x-coordinate of the peak
            'height': peak_height  # Intensity of the peak
        })
    
    return pulse_features

def classify_heatmap(pulse_features):
    num_pulses = len(pulse_features)

    if num_pulses == 1:
        return "Single_Pulse"

    elif num_pulses > 1:
        proximity_threshold = 40  # Horizontal proximity threshold for overlapping pulses
        overlaps = any(
            abs(p1['x'] - p2['x']) < proximity_threshold
            for i, p1 in enumerate(pulse_features)
            for p2 in pulse_features[i + 1:]
        )

        if overlaps:
            return "Complex"
        else:
            return "Multiple_Pulses"

    return "Unknown"

#----------------------------------------------BURST CLASSIFICATION ENDS HERE-------------------------------------------------------

#Find maximum time and energy values for normalizing image sizes
for file in csv_files:
    file_path = os.path.join(folder_path, file)  # Full path to the file
    predata = pd.read_csv(file_path)  # Read CSV file into a DataFrame
    max_time = max(max(predata['times']), max_time)
    max_energy = max(max(predata['energies']), max_energy)
    min_energy = min(min(predata['energies']), min_energy)

# Loop through the CSV files and process each one
for file in csv_files:
    sns.set_theme(font_scale=0.5)

    file_path = os.path.join(folder_path, file)  # Full path to the file
    data = pd.read_csv(file_path)  # Read CSV file into a DataFrame

    data = data[data['times'] >= start_time] #ignore prev

    #makes the data normalized by adding start and end entires
    data.loc[-1] = [start_time, min_energy]  # adding a row with mintime/minenergy to start
    data.index = data.index + 1  # shifting index
    data = data.sort_index() # i dont know what this line does but its necessary
    data = data._append({'times' : max_time, 'energies' : max_energy}, ignore_index=True) # adding a row with maxtime/maxenergy to end
    
    # Create bin edges based on minimum and maximum values, divided into bins
    data['time_bin'] = pd.cut(data['times'], bins = time_bin_no)
    data['energy_bin'] = pd.cut(data['energies'], bins=energy_bin_no)

    data['log_energy'] = np.log10(data['energies'])
    data['log_energy_bin'] = pd.cut(data['log_energy'], bins=logged_energy_bin_no)

    # Use a pivot table to count the occurrences in each bin
    heatmap_data = data.pivot_table(index='log_energy_bin', columns='time_bin', aggfunc='size', fill_value=0, observed=False)
    heatmap_data = heatmap_data.sort_index(ascending = False)

    #blur process
    blur_this = heatmap_data.values #get 2d array
    blur_this[blur_this <= count_treshold] = 0 # treshold for noise cancellation
    blur_this = blur_this.astype(float) #make it float type
    blur_this = gaussian_filter(blur_this, sigma = blur_coefficient) #blur

    #blur_this = np.log10(blur_this + 0.001) #log color
    
    #reconstruct heatmap from blurred data
    gen_columns = heatmap_data.columns
    gen_rows = heatmap_data.index
    heatmap_data = pd.DataFrame(data = blur_this, columns = gen_columns, index = gen_rows)
    
    
    # Extract the starting points of the bins for x-axis and y-axis labels
    time_bin_labels = [f"{interval.left:.2f}" for interval in data['time_bin'].cat.categories]
    energy_bin_labels = [f"{(10**interval.left):.2f}" for interval in data['log_energy_bin'].cat.categories]
    
    #Classify heatmaps
    pulse_features = detect_pulses(heatmap_data)
    classification = classify_heatmap(pulse_features)
    
    #values for line graph
    bins_for_line_graph = 500
    i_values_lgraph = [min_time + i / bins_for_line_graph * (max_time - min_time) for i in range(0, bins_for_line_graph)]
    count_per_time = [sum(data['times'].between(i_values_lgraph[i], i_values_lgraph[i+1])) for i in range(0, bins_for_line_graph-1)]
    count_per_time = savgol_filter(count_per_time, 25, 4)

    count_per_time = [val / ((max_time - min_time) / bins_for_line_graph) for val in count_per_time]

    # Plotting the heatmap
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.heatmap(heatmap_data, cmap="viridis", cbar=True , linewidths=0 , cbar_kws={
        "orientation": "vertical",
        "location": "left",
    }, ax=ax)

    # Remove color bar labels
    cbar = ax.collections[0].colorbar  # Access the color bar
    cbar.set_ticks([])  # Remove ticks
    cbar.set_ticklabels([])  # Remove labels

    # Update x-axis tick labels with sampled bin starting points
    tick_positions_x = np.linspace(0, len(time_bin_labels) - 1, 10).astype(int)  # 10 evenly spaced ticks
    ax.set_xticks(tick_positions_x + 0.5)  # Adjust by 0.5 for heatmap alignment
    ax.set_xticklabels([time_bin_labels[pos] for pos in tick_positions_x], rotation=45, ha='right')  # Set corresponding labels

    tick_positions_y = np.linspace(0, len(energy_bin_labels) - 1, 10).astype(int)  # 10 evenly spaced ticks
    energy_labels = [energy_bin_labels[pos] for pos in reversed(tick_positions_y)]

    # Overlay the line graph on the heatmap
    scaled_x = [(i - min_time) / (max_time - min_time) * (len(time_bin_labels) - 1) for i in i_values_lgraph[:-1]]
    scaled_y = np.array(count_per_time) / max(count_per_time) * len(energy_bin_labels)

    line_plot, = plt.plot(scaled_x, len(energy_bin_labels) - scaled_y, color='orange', linewidth=0.5 , label="Count of Photons Over Time")

    # Adding labels for the line graph
    line_graph_labels = [f"{int(val)}" for val in np.linspace(0, max(count_per_time), len(tick_positions_y))]

    # Set energy labels as y-axis tick labels on the left hand side
    ax.set_yticks(tick_positions_y + 0.5)  # Adjust for heatmap alignment
    ax.set_yticklabels(energy_labels, ha='right', va='center', fontsize=4)
    ax.tick_params(axis='y' , length=3 , pad=1)
    ax.set_ylabel("Energy (keV)")
    ax.set_xlabel("Time (s)")
    
    # Create a secondary y-axis for line graph labels on the right-hand side
    ax2 = ax.twinx()  # Create twin axes sharing the x-axis
    ax2.set_yticks(tick_positions_y + 0.5)  # Match the tick positions
    ax2.set_yticklabels(line_graph_labels, ha='left', va='center', fontsize=4)  # Set line graph labels
    ax2.tick_params(axis='y' , length=3 , pad=1)

    # Styling the right-hand labels
    ax2.grid(False)
    ax2.spines['right'].set_visible(False)
    ax2.set_ylabel("# of Photons over Time", fontsize=6)
    
    plt.title(f"Heatmap of Time vs. Energy for {file}")
    plt.legend(handles=[line_plot] , loc="upper right")
    plt.tight_layout()

    # Save the full figure with labels and plots
    output_path = os.path.join(output_dir, f"heatmap_{os.path.splitext(file)[0]}.png")
    
    # Save the classified heatmaps into their respective directories
    output_folder_c = os.path.join(base_output_dir, classification.replace(" ", "_"))
    output_path_c = os.path.join(output_folder_c, f"heatmap_{os.path.splitext(file)[0]}.png")
    plt.savefig(output_path_c, dpi=300, bbox_inches='tight') #save plot - classified
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight') #save plot

    line_plot.remove()  # Remove the line plot from the axes
    plt.title("")
    ax2.get_legend().remove()  # Completely remove the legend, including its box

    # Remove X-axis labels and ticks
    ax.set_xticks([])  # Remove ticks
    ax.set_xticklabels([])  # Remove labels
    ax.set_xlabel("")  # Remove X-axis label
    # Remove Y-axis labels
    ax.set_yticks([])
    ax.set_yticklabels([])
    ax.set_ylabel("")
    ax2.set_yticks([])
    ax2.set_yticklabels([])
    ax2.set_ylabel("")
    cbar.remove()

    # Save the raw heatmap
    #raw_output_path = os.path.join(raw_output_dir, f"rawheatmap_{os.path.splitext(file)[0]}.png")
    output_folder_cr = os.path.join(raw_output_dir, classification.replace(" ", "_"))
    output_path_cr = os.path.join(output_folder_cr, f"heatmap_{os.path.splitext(file)[0]}.png")
    plt.savefig(output_path_cr, dpi=150, bbox_inches='tight', pad_inches=0) #save plot

    plt.close()  # Close the figure to free memory
    print("*", end=" ", flush=True)
