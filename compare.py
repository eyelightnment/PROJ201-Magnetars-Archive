import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tkinter as tk
from PIL import Image, ImageTk
from plottable.plots import image
from PIL import Image, ImageTk, ImageGrab
from skimage.metrics import structural_similarity as ssim

#for image comparison
def compareBF(desA, desB):
    # Match descriptors
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    if (type(desA) == type(None)) or (type(desB) == type(None)):
        return 0
    matches = bf.match(desA, desB)
    
    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)
    
    return len(matches)

def compare(desA, desB):
    if desA is None or desB is None:
        return 0
    if desA.shape != desB.shape:
        desB = cv2.resize(desB, (desA.shape[1], desA.shape[0]))
    # Compute SSIM (returns a value in [-1, 1])
    score, _ = ssim(desA, desB, full=True)
    return score

parent_dir = './heatmapDataRaw/'
subdirectories = ['Complex' , 'Single_Pulse' , 'Multiple_Pulses', 'Test']

"""
save_dir = './comparison_matrices/'
os.makedirs(save_dir, exist_ok=True)

# Wipe the contents of save_dir to avoid confusion
for filename in os.listdir(save_dir):
    file_path = os.path.join(save_dir, filename)
    if os.path.isfile(file_path):
        os.remove(file_path)
"""

for subdir in subdirectories:
    folder_path = os.path.join(parent_dir , subdir)
    image_files = [file for file in os.listdir(folder_path) if file.endswith('.png')]
    images = [cv2.imread(os.path.join(folder_path, file)) for file in image_files] #load all images to a list

    # Shape images
    crop_size_px = 5
    new_images = []
    x, y, c = images[0].shape
    for image in images:
        image = image[crop_size_px : x-crop_size_px, crop_size_px : y-crop_size_px, 0:c] #crop incase theres white space
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) #grayscale
        new_images.append(image)
        #cv2.imshow('image', image)
        #cv2.waitKey(0)

    data_size = len(new_images)

    print(f"# of files: {data_size}, # of combinations: {data_size * (data_size - 1) // 2}")

    # Initialize ORB detector
    orb = cv2.ORB_create(nfeatures = 700 , WTA_K = 4)

    # Find the keypoints and descriptors with ORB
    descriptors = [orb.detectAndCompute(image, None)[1] for image in new_images]

    similarity_data = [[0 for i in range(data_size)] for i in range(data_size)]
    similarity_dataBF = [[0 for i in range(data_size)] for i in range(data_size)]

    for i in range(data_size):
        for j in range(i, data_size):
            similarity = compare(descriptors[i], descriptors[j])
            similarity_data[i][j] = similarity
            similarity_data[j][i] = similarity
            similarityBF = compareBF(descriptors[i], descriptors[j])
            similarity_dataBF[i][j] = similarityBF
            similarity_dataBF[j][i] = similarityBF

    # Normalize data entries
    temp_data = [row[:] for row in similarity_data]
    temp_dataBF = [row[:] for row in similarity_dataBF]
    for i in range(data_size):
        for j in range(data_size):
            #weighted average of the two methods, currently only SSIM is used
            similarity_data[j][i] = ((temp_data[j][i]) * 2 + (temp_dataBF[j][i] / np.sqrt(temp_dataBF[i][i] * temp_dataBF[j][j])) * 0) / 2
            similarity_data[j][i] = round(similarity_data[j][i] * 100, 1)
            if similarity_data[j][i] == 100:
                similarity_data[j][i] = int(100)

    #
    #   TABLE CREATION STARTS HERE
    #

    """
    Creates a 2D table with images in the first row and column.

    Parameters:
        root: Root Tkinter window or frame.
        image_paths: List of image file paths to be displayed in the first row and column.
        row_headers: List of labels for row headers.
        col_headers: List of labels for column headers.
        values: 2D list of values to be displayed in the table's cells.
    """
    def create_table(root, image_paths, row_headers, col_headers, values):
        # Canvas to hold the grid lines and elements
        canvas = tk.Canvas(root)
        canvas.pack(fill=tk.BOTH, expand=True)

        # Constants for cell size
        cell_width = 55
        cell_height = 55

        # Determine the canvas dimensions dynamically
        canvas_width = (len(col_headers) + 1) * cell_width
        canvas_height = (len(row_headers) + 1) * cell_height

        # Set the canvas size
        canvas.config(width=canvas_width, height=canvas_height)

        # Size of the image in pixels (size of original image)
        width, height = Image.open(image_paths[0]).size
        
        # Setting the points for cropped image
        left = width * 0.05
        top = height * 0.4
        right = width * 0.4
        bottom = height - 10

        # Load and display images
        images = [ImageTk.PhotoImage(Image.open(path).crop((left, top, right, bottom)).resize((cell_width, cell_height))) for path in image_paths]

        # Add column headers (images)
        for col, header in enumerate(col_headers):
            canvas.create_image((col + 1) * cell_width + cell_width // 2, cell_height // 2, image=images[col])

        # Add row headers (images)
        for row, header in enumerate(row_headers):
            canvas.create_image(cell_width // 2, (row + 1) * cell_height + cell_height // 2, image=images[len(col_headers) + row])

        color_palette = ["5555FF", "6655EE", "7755DD", "8855CC", "9955BB", "AA55AA", "BB5599", "CC5588", "DD5577", "EE5566", "FF5555"]
        color_cutoff = 100 #most comparisons dont get higher than this value

        # Add numerical values and draw grid
        number_font = ("Helvetica", 16, "bold")
        for row in range(len(values)):
            for col in range(len(values[row])):
                # Draw grid line for the cell
                x1 = (col + 1) * cell_width
                y1 = (row + 1) * cell_height
                x2 = x1 + cell_width
                y2 = y1 + cell_height
                color_id = int(values[row][col] / color_cutoff * len(color_palette))
                if color_id >= len(color_palette):
                    color_id = len(color_palette) - 1
                canvas.create_rectangle(x1, y1, x2, y2, outline="black", fill="#" + color_palette[color_id])  # Draw grid lines
                
                # Draw the number in the cell
                canvas.create_text(
                    x1 + cell_width // 2, 
                    y1 + cell_height // 2, 
                    text=str(values[row][col]), 
                    font=number_font
                )

        # Keep images referenced to avoid garbage collection
        root.images = images
        
        #Save images to disk
        """
        x = root.winfo_rootx() + canvas.winfo_x()
        y = root.winfo_rooty() + canvas.winfo_y()
        width = canvas.winfo_width()
        height = canvas.winfo_height()

        captured_image = ImageGrab.grab(bbox=(x, y, x + width, y + height))

        save_path = os.path.join(save_dir, f"comparison_{subdir}.png")
        captured_image.save(save_path)
        print(f"Table saved as {save_path}")
        """


    #add folder path to filenames
    image_paths = [os.path.join(folder_path, file) for file in image_files]

    # Create window
    root = tk.Tk()
    root.title(f'Comparison of {subdir} heatmaps')

    # Create table
    create_table(root, image_paths * 2, image_files, image_files, similarity_data)

    # Run the application
    root.mainloop()
