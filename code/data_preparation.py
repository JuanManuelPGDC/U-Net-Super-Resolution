import numpy as np
import os
import glob
import re
from scipy.interpolate import RectBivariateSpline
from sklearn.model_selection import train_test_split
import torch.distributed as dist
import torch
import matplotlib.pyplot as plt
import ast
import numpy as np
import psutil

#! def print_info_of_binary_image(file_path):


def modify_cfg(cfg_filepath, old_rows, old_cols, old_runoff, old_cellsize, new_rows, new_cols, new_runoff, new_cell_size, new_cfg_filepath):
    """
    Modify a configuration file to update dimensions and runoff values.

    Args:
        cfg_filepath (str): Path to the input configuration file.
        old_rows (int): Original number of rows in the DEM.
        old_cols (int): Original number of columns in the DEM.
        old_runoff (int): Original runoff value.
        old_cellsize (float): Original cell size.
        new_rows (int): New number of rows for the DEM.
        new_cols (int): New number of columns for the DEM.
        new_runoff (int): New runoff value.
        new_cell_size (float): New cell size.
        new_cfg_filepath (str): Path where the modified configuration file will be saved.

    Returns:
        None
    """

    if len({old_rows, old_cols, old_runoff, old_cellsize, new_rows, new_cols, new_runoff, new_cell_size}) < 8:
        raise ValueError("Warning: If you pass two or more identical numbers to the function, it will break. Please edit the configuration file manually in that case.")

    with open(cfg_filepath, 'r') as f:
        lines = f.readlines()

    new_lines = []
    count_rows, count_cols, count_runoff, count_cellsize = 0, 0, 0, 0
    for line in lines:
        new_line = line
        if f"{old_rows}" in new_line:
            new_line = new_line.replace(str(old_rows), str(new_rows), 1)
            count_rows += 1
            if count_rows > 3:
                raise ValueError(f"Warning: There are more than three lines with the number of rows {old_rows}. Please check the configuration file.")
        if f"{old_cols}" in new_line :
            new_line = new_line.replace(str(old_cols), str(new_cols), 1)
            count_cols += 1
            if count_cols > 3:
                raise ValueError(f"Warning: There are more than three lines with the number of columns {old_cols}. Please check the configuration file.")
        if f"{old_runoff}" in new_line:
            new_line = new_line.replace(str(old_runoff), str(new_runoff), 1)
            count_runoff += 1
            if count_runoff > 1:
                raise ValueError(f"Warning: There is more than one line with the number of runoff {old_runoff}. Please check the configuration file.")
        if f"{old_cellsize}" in new_line:
            new_line = new_line.replace(str(old_cellsize), str(new_cell_size), 1)
            count_cellsize += 1
            if count_cellsize > 3:
                raise ValueError(f"Warning: There are more than three lines with the cell size {old_cellsize}. Please check the configuration file.")
        new_lines.append(new_line)

    with open(new_cfg_filepath, 'w') as f:
        f.writelines(new_lines)
    
def grow_dem(dem_filepath, new_rows, new_cols, new_cell_size, new_dem_filepath):
    """
    Grow (expand) a DEM (Digital Elevation Model) file by adding rows and/or columns with bilinear interpolation.

    Args:
        dem_filepath (str): Path to the input DEM file.
        new_rows (int): Target number of rows after expansion.
        new_cols (int): Target number of columns after expansion.
        new_cell_size (float): New cell size for the output DEM.
        new_dem_filepath (str): Path where the new DEM file will be saved.

    Returns:
        final_rows (int): Final number of rows after rescaling.
        final_cols (int): Final number of columns after rescaling.
    """
    
    # Read DEM file and parse header
    with open(dem_filepath, 'r') as f:
        lines = f.readlines()
    
    header = {}
    header_lines = 6
    
    for i in range(header_lines):
        line = lines[i].strip().split()
        key = line[0].lower()
        value = float(line[1]) if key in ['xllcorner', 'yllcorner', 'cellsize', 'nodata_value'] else int(line[1])
        header[key] = value
    
    # Extract original parameters
    orig_ncols = header['ncols']
    orig_nrows = header['nrows']
    orig_cellsize = header['cellsize']
    xllcorner = header['xllcorner']
    yllcorner = header['yllcorner']
    nodata_value = header.get('nodata_value', -9999)
    
    # Read DEM data
    data_lines = lines[header_lines:]
    dem_data = np.array([list(map(float, line.strip().split())) for line in data_lines])
    
    # Ensure we're expanding, not shrinking
    if new_rows < orig_nrows or new_cols < orig_ncols:
        print(f"Warning: new dimensions ({new_rows}x{new_cols}) are smaller than original ({orig_nrows}x{orig_ncols})")
        print("This function is designed for expansion. Consider using crop_and_rescale_dem instead.")
    
    # Calculate how many rows/cols to add
    rows_to_add = max(0, new_rows - orig_nrows)
    cols_to_add = max(0, new_cols - orig_ncols)
    
    # Expand the DEM by padding with edge values ONLY at bottom and right
    if rows_to_add > 0 or cols_to_add > 0:
        # Padding only at bottom and right (no top, no left)
        pad_top = 0
        pad_bottom = rows_to_add
        pad_left = 0
        pad_right = cols_to_add
        
        # Pad the DEM using 'edge' mode:
        # 'edge' repeats the border values.
        # It extends the last column/row values into the new padding area
        expanded_dem = np.pad(dem_data, 
                             ((pad_top, pad_bottom), (pad_left, pad_right)), 
                             mode='edge')
        
        # Coordinate system adjustment:
        # Since we only pad bottom and right, coordinates don't change
        # (we're not moving the top-left origin)
        new_yllcorner = yllcorner - rows_to_add*orig_cellsize  # No change since no top padding
        new_xllcorner = xllcorner  # No change since no left padding
    else:
        expanded_dem = dem_data
        new_yllcorner = yllcorner
        new_xllcorner = xllcorner
    
    expanded_rows, expanded_cols = expanded_dem.shape
    
    # Calculate scaling factor based on cell sizes
    scale_factor = orig_cellsize / new_cell_size
    
    # Calculate final dimensions after resampling
    final_rows = int(expanded_rows * scale_factor)
    final_cols = int(expanded_cols * scale_factor)
    
    # Bilinear interpolation using scipy if rescaling is needed
    if scale_factor != 1.0:
        # Create coordinate arrays for original data
        x_orig = np.arange(expanded_cols)
        y_orig = np.arange(expanded_rows)
        
        # Create coordinate arrays for new data
        x_new = np.linspace(0, expanded_cols - 1, final_cols)
        y_new = np.linspace(0, expanded_rows - 1, final_rows)
        
        # Create interpolation function
        interpolator = RectBivariateSpline(y_orig, x_orig, expanded_dem, kx=1, ky=1)
        
        # Apply interpolation
        rescaled_dem = interpolator(y_new, x_new)
        
        # Adjust cell size and coordinates for the final rescaling
        final_xllcorner = new_xllcorner
        final_yllcorner = new_yllcorner
    else:
        rescaled_dem = expanded_dem
        final_xllcorner = new_xllcorner
        final_yllcorner = new_yllcorner
    
    # Update header for the new DEM
    new_header = {
        'ncols': final_cols,
        'nrows': final_rows,
        'xllcorner': final_xllcorner,
        'yllcorner': final_yllcorner,
        'cellsize': new_cell_size,
        'nodata_value': int(nodata_value)
    }
    
    # Write the new DEM file
    with open(new_dem_filepath, 'w') as f:
        # Write header
        f.write(f"ncols         {new_header['ncols']}\n")
        f.write(f"nrows         {new_header['nrows']}\n")
        f.write(f"xllcorner     {new_header['xllcorner']}\n")
        f.write(f"yllcorner     {new_header['yllcorner']}\n")
        f.write(f"cellsize      {new_header['cellsize']}\n")
        f.write(f"NODATA_value  {new_header['nodata_value']}\n")
        
        # Write data
        for row in rescaled_dem:
            f.write(' '.join([f"{val:.6f}" if val != nodata_value else str(int(nodata_value)) 
                             for val in row]) + '\n')
            
    print(f"New expanded and rescaled DEM file saved to {new_dem_filepath}")
    print(f"Original dimensions: {orig_nrows}x{orig_ncols}")
    print(f"Expanded dimensions: {expanded_rows}x{expanded_cols}")
    print(f"Final dimensions: {final_rows}x{final_cols}")

    return final_rows, final_cols

def crop_and_rescale_dem(dem_filepath, new_cropped_rows, new_cropped_cols, new_cell_size, new_dem_filepath):
    """
    Crop and rescale a DEM (Digital Elevation Model) file with bilinear interpolation.

    Args:
        dem_filepath (str): Path to the input DEM file.
        new_cropped_rows (int): Number of rows to keep after cropping.
        new_cropped_cols (int): Number of columns to keep after cropping.
        new_cell_size (float): New cell size for the output DEM.
        new_dem_filepath (str): Path where the new DEM file will be saved.

    Returns:
        final_rows (int): Final number of rows after rescaling.
        final_cols (int): Final number of columns after rescaling.
    """
    
    # Read DEM file and parse header
    with open(dem_filepath, 'r') as f:
        lines = f.readlines()
    
    header = {}
    header_lines = 6
    
    for i in range(header_lines):
        line = lines[i].strip().split()
        key = line[0].lower()
        value = float(line[1]) if key in ['xllcorner', 'yllcorner', 'cellsize', 'nodata_value'] else int(line[1])
        header[key] = value
    
    # Extract original parameters
    orig_ncols = header['ncols']
    orig_nrows = header['nrows']
    orig_cellsize = header['cellsize']
    xllcorner = header['xllcorner']
    yllcorner = header['yllcorner']
    nodata_value = header.get('nodata_value', -9999)
    
    # Read DEM data
    data_lines = lines[header_lines:]
    dem_data = np.array([list(map(float, line.strip().split())) for line in data_lines])
    
    # Crop the DEM data first
    cropped_dem = dem_data[:min(new_cropped_rows, orig_nrows), :min(new_cropped_cols, orig_ncols)]
    crop_rows, crop_cols = cropped_dem.shape

    # Calculate how many rows were removed from the bottom (for yllcorner adjustment)
    rows_removed_from_bottom = orig_nrows - crop_rows
    # Adjust yllcorner: if we removed rows from bottom, move yllcorner up
    new_yllcorner = yllcorner + (rows_removed_from_bottom * orig_cellsize)
    
    # Calculate scaling factor based on cell sizes
    scale_factor = orig_cellsize / new_cell_size
    
    # Calculate new dimensions after resampling
    final_rows = int(crop_rows * scale_factor)
    final_cols = int(crop_cols * scale_factor)
    
    # Bilinear interpolation using scipy
    if scale_factor != 1.0:
        # Create coordinate arrays for original data
        x_orig = np.arange(crop_cols)
        y_orig = np.arange(crop_rows)
        
        # Create coordinate arrays for new data
        x_new = np.linspace(0, crop_cols - 1, final_cols)
        y_new = np.linspace(0, crop_rows - 1, final_rows)
        
        # Create interpolation function
        interpolator = RectBivariateSpline(y_orig, x_orig, cropped_dem, kx=1, ky=1) # RectBivariateSpline expects (y, x) order
        
        # Apply interpolation
        rescaled_dem = interpolator(y_new, x_new)
    else:
        rescaled_dem = cropped_dem
    
    # Update header for the new DEM
    new_header = {
        'ncols': final_cols,
        'nrows': final_rows,
        'xllcorner': xllcorner,
        'yllcorner': new_yllcorner,
        'cellsize': new_cell_size,
        'nodata_value': int(nodata_value)
    }
    
    # Write the new DEM file
    with open(new_dem_filepath, 'w') as f:
        # Write header
        f.write(f"ncols         {new_header['ncols']}\n")
        f.write(f"nrows         {new_header['nrows']}\n")
        f.write(f"xllcorner     {new_header['xllcorner']}\n")
        f.write(f"yllcorner     {new_header['yllcorner']}\n")
        f.write(f"cellsize      {new_header['cellsize']}\n")
        f.write(f"NODATA_value  {new_header['nodata_value']}\n")
        
        # Write data
        for row in rescaled_dem:
            f.write(' '.join([f"{val:.6f}" if val != nodata_value else str(int(nodata_value)) 
                             for val in row]) + '\n')
            
    print(f"New cropped and rescaled DEM file saved to {new_dem_filepath}")

    return final_rows, final_cols

def grow_mann(mann_filepath, new_rows, new_cols, final_rows, final_cols, new_mann_filepath):
    """
    Grow (expand) and then rescale a Manning file with bilinear interpolation.
    
    This function performs two steps:
    1. Grow: Expands the original file by adding rows/cols (padding only at bottom and right)
    2. Rescale: Resamples the expanded data to final_rows x final_cols using bilinear interpolation

    Args:
        mann_filepath (str): Path to the input Manning file.
        new_rows (int): Target number of rows after expansion.
        new_cols (int): Target number of columns after expansion.
        final_rows (int): Final number of rows after rescaling.
        final_cols (int): Final number of columns after rescaling.
        new_mann_filepath (str): Path where the new Manning file will be saved.

    Returns:
        None
    """
    
    # Read Manning file
    with open(mann_filepath, 'r') as f:
        lines = f.readlines()

    # Read Manning data (all of it)
    mann_data = np.array([list(map(float, line.strip().split())) for line in lines])
    orig_nrows, orig_ncols = mann_data.shape

    # Ensure we're expanding, not shrinking
    if new_rows < orig_nrows or new_cols < orig_ncols:
        print(f"Warning: new dimensions ({new_rows}x{new_cols}) are smaller than original ({orig_nrows}x{orig_ncols})")
        print("This function is designed for expansion. Consider using crop_and_rescale_mann instead.")

    # STEP 1: Expand the Manning data by padding ONLY at bottom and right
    rows_to_add = max(0, new_rows - orig_nrows)
    cols_to_add = max(0, new_cols - orig_ncols)
    
    if rows_to_add > 0 or cols_to_add > 0:
        # Padding only at bottom and right (no top, no left)
        pad_top = 0
        pad_bottom = rows_to_add
        pad_left = 0
        pad_right = cols_to_add
        
        # Pad the Manning data using 'edge' mode:
        # 'edge' repeats the border values. For Manning coefficients, this makes sense
        # as roughness values tend to have spatial continuity
        expanded_mann = np.pad(mann_data, 
                              ((pad_top, pad_bottom), (pad_left, pad_right)), 
                              mode='edge')
    else:
        expanded_mann = mann_data
    
    expanded_rows, expanded_cols = expanded_mann.shape
    
    # STEP 2: Rescale the expanded data to final dimensions
    if expanded_rows != final_rows or expanded_cols != final_cols:
        # Create coordinate arrays for expanded data
        x_orig = np.arange(expanded_cols)
        y_orig = np.arange(expanded_rows)
        
        # Create coordinate arrays for final dimensions
        x_new = np.linspace(0, expanded_cols - 1, final_cols)
        y_new = np.linspace(0, expanded_rows - 1, final_rows)

        # Create interpolation function
        # RectBivariateSpline expects (y, x) order
        interpolator = RectBivariateSpline(y_orig, x_orig, expanded_mann, kx=1, ky=1)

        # Apply interpolation to get final dimensions
        final_mann = interpolator(y_new, x_new)
        
    else:
        # If expanded dimensions equal final dimensions, no need to interpolate
        final_mann = expanded_mann

    # Write the new Manning file
    with open(new_mann_filepath, 'w') as f:
        for row in final_mann:
            f.write(' '.join([f"{val:.6f}" for val in row]) + '\n')

    print(f"New expanded and rescaled Manning file saved to {new_mann_filepath}")
    print(f"Original dimensions: {orig_nrows}x{orig_ncols}")
    print(f"Expanded dimensions: {expanded_rows}x{expanded_cols}")
    print(f"Final dimensions: {final_rows}x{final_cols}")

def crop_and_rescale_mann(mann_filepath, new_cropped_rows, new_cropped_cols, final_rows, final_cols, new_mann_filepath):
    """
    Crop and then rescale a Manning file with bilinear interpolation.
    
    This function performs two steps:
    1. Crop: Takes only the first new_cropped_rows and new_cropped_cols from the original file
    2. Rescale: Resamples the cropped data to final_rows x final_cols using bilinear interpolation

    Args:
        mann_filepath (str): Path to the input Manning file.
        new_cropped_rows (int): Number of rows to keep after cropping.
        new_cropped_cols (int): Number of columns to keep after cropping.
        final_rows (int): Final number of rows after rescaling.
        final_cols (int): Final number of columns after rescaling.
        new_mann_filepath (str): Path where the new Manning file will be saved.

    Returns:
        None
    """
    
    # Read Manning file
    with open(mann_filepath, 'r') as f:
        lines = f.readlines()

    # Read Manning data (all of it)
    mann_data = np.array([list(map(float, line.strip().split())) for line in lines])
    orig_nrows, orig_ncols = mann_data.shape

    # STEP 1: Crop the Manning data
    cropped_mann = mann_data[:min(new_cropped_rows, orig_nrows), :min(new_cropped_cols, orig_ncols)]
    crop_rows, crop_cols = cropped_mann.shape
    
    # STEP 2: Rescale the cropped data to final dimensions
    if crop_rows != final_rows or crop_cols != final_cols:
        # Create coordinate arrays for cropped data
        x_orig = np.arange(crop_cols)
        y_orig = np.arange(crop_rows)
        
        # Create coordinate arrays for final dimensions
        x_new = np.linspace(0, crop_cols - 1, final_cols)
        y_new = np.linspace(0, crop_rows - 1, final_rows)

        # Create interpolation function
        # RectBivariateSpline expects (y, x) order
        interpolator = RectBivariateSpline(y_orig, x_orig, cropped_mann, kx=1, ky=1)

        # Apply interpolation to get final dimensions
        final_mann = interpolator(y_new, x_new)
        
    else:
        # If cropped dimensions equal final dimensions, no need to interpolate
        final_mann = cropped_mann

    # Write the new Manning file
    with open(new_mann_filepath, 'w') as f:
        for row in final_mann:
            f.write(' '.join([f"{val:.6f}" for val in row]) + '\n')

    print(f"New cropped and rescaled Manning file saved to {new_mann_filepath}")

def crop_runoff_map(rmap_filepath, new_cropped_rows, new_cropped_cols, new_rmap_filepath):
    """
    Crop a runoff map file to specified dimensions.

    Args:
        rmap_filepath (str): Path to the input runoff map file.
        new_cropped_rows (int): Number of rows to keep after cropping.
        new_cropped_cols (int): Number of columns to keep after cropping.
        new_rmap_filepath (str): Path where the new cropped runoff map file will be saved.

    Returns:
        None
    """
    
    # Read runoff map file
    with open(rmap_filepath, 'r') as f:
        lines = f.readlines()
    
    # Crop the runoff map data
    rmap_data = np.array([list(map(int, line.strip().split())) for line in lines])
    orig_nrows, orig_ncols = rmap_data.shape
    
    cropped_rmap = rmap_data[:min(new_cropped_rows, orig_nrows), :min(new_cropped_cols, orig_ncols)]

    # Write the new cropped runoff map file
    with open(new_rmap_filepath, 'w') as f:
        for row in cropped_rmap:
            f.write(' '.join([str(val) for val in row]) + '\n')

    print(f"New cropped runoff map saved to {new_rmap_filepath}")

def create_runoff_map(rows, cols, n_runoff, new_rmap_filepath):
    """
    Create a uniform runoff map file with specified dimensions and runoff value.
    
    This function creates a text file with 'rows' number of rows and 'cols' number of columns,
    where every cell contains the same runoff value 'n_runoff'.

    Args:
        rows (int): Number of rows in the runoff map.
        cols (int): Number of columns in the runoff map.
        n_runoff (int): Uniform runoff value to fill the entire map.
        new_rmap_filepath (str): Path where the new runoff map file will be saved.

    Returns:
        None
    """

    row_string = ' '.join([str(int(n_runoff))] * cols) + '\n'

    with open(new_rmap_filepath, 'w') as f:
        for _ in range(rows):
            f.write(row_string)
    
    print(f"Runoff map created and saved to: {new_rmap_filepath}")    

def make_patches(full_filepath, desired_H, desired_W, stride_cells, extra_cells, chunk_filepath):
    """
    Divide a data file into overlapping patches and saves them as separate files.
    
    Args:
        full_filepath (str): Path to the file to be divided
        desired_H (int): Desired height of the patches
        desired_W (int): Desired width of the patches
        stride_cells (int): Stride (step) to move the extraction window (the same on both axes)
        extra_cells (int): Extra cells to add to the patch size
        chunk_filepath (str): Base path to save the patches (without extension)
    """
    
    # Read the file
    with open(full_filepath, 'r') as f:
        lines = f.readlines()
    
    # If it is a DEM, slope or catchment file, skip the first 6 lines (header)
    if 'dem' in full_filepath.lower() or 'slope' in full_filepath.lower() or 'catch' in full_filepath.lower():
        lines = lines[6:]
    
    data = []
    for line in lines:
        row = [float(x) for x in line.strip().split()]
        data.append(row)
    
    data = np.array(data)
    original_H, original_W = data.shape
    
    chunk_counter = 1
    
    # We start from (stride_cells, stride_cells) to have a margin at the top and on the left
    row = stride_cells
    while row + desired_H + extra_cells <= original_H:
        col = stride_cells
        while col + desired_W + extra_cells <= original_W:
            # Extract the chunk (including the margin)
            chunk_start_row = row - extra_cells
            chunk_end_row = row + desired_H + extra_cells
            chunk_start_col = col - extra_cells
            chunk_end_col = col + desired_W + extra_cells
            
            chunk = data[chunk_start_row:chunk_end_row, chunk_start_col:chunk_end_col]
            
            # Save the chunk
            chunk_filename = f"{chunk_filepath}{chunk_counter}.txt"
            
            # Create the directory if it does not exist
            os.makedirs(os.path.dirname(chunk_filename), exist_ok=True)
            
            # Save as a text file
            np.savetxt(chunk_filename, chunk, fmt='%.6f', delimiter=' ')
            
            print(f"Saved chunk {chunk_counter}: {chunk_filename} (shape: {chunk.shape})")
            chunk_counter += 1
            
            # Move to the right with stride desired_W
            col += desired_W
        
        # Move down with stride desired_H
        row += desired_H
    
    print(f"Total chunks created: {chunk_counter - 1}")

def create_wse_patch_from_h_and_dem_patches(h_patch_filepath, dem_patch_filepath, wse_patch_filepath):
    """
    Creates WSE (Water Surface Elevation) patches from height (H) and DEM patches.
    
    Args:
        h_patch_filepath (str): Path to the height (H) patch file.
        dem_patch_filepath (str): Path to the DEM (Z) patch file.
        wse_patch_filepath (str): Base path to save the WSE (H+Z) patch.
    """
    
    h_patches = np.loadtxt(h_patch_filepath)
    dem_patches = np.loadtxt(dem_patch_filepath)
    
    if h_patches.shape != dem_patches.shape:
        raise ValueError(f"The H and DEM patches must have the same dimensions, but they have {h_patches.shape} and {dem_patches.shape} respectively.")
    
    wse_patches = h_patches + dem_patches
    
    np.savetxt(wse_patch_filepath, wse_patches, fmt='%.6f', delimiter=' ')

    print(f"WSE patches saved to: {wse_patch_filepath}")

def natural_key(s):
    """Converts a string into a list of numbers and text for natural sorting."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]

def load_info_model(config_path):
    config = {}
    with open(config_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip()
            value = re.split(r'\s+#', value, maxsplit=1)[0].strip()  # trims the inline comment
            try:
                config[key] = ast.literal_eval(value)
            except Exception:
                config[key] = value
    return config

def load_coarse_simulation_data(filepath):
    """
    Loads and stacks all coarse simulation data files.
    
    Args:
        filepath (str): Path to the coarse data files
        
    Returns:
        torch.Tensor: Tensor of shape (N_coarse, H_coarse, W_coarse, 1)
    """
    files = glob.glob(os.path.join(filepath, "*.txt"))
    files.sort(key=natural_key) # natural order

    data_list = []
    
    for file in files:
        data = np.loadtxt(file, dtype=np.float32) # Ensure float32 for PyTorch compatibility
        data = np.expand_dims(data, axis=-1) # Add channel dimension (H, W) -> (H, W, 1)
        data_list.append(data)
    
    data_array = np.stack(data_list, axis=0) # (N_coarse, H, W, 1)
    
    print(f"Coarse simulation data shape: {data_array.shape}")
    return torch.from_numpy(data_array).float() # Convert to PyTorch Tensor

def load_fine_simulation_data(filepath):
    """
    Loads and stacks all fine simulation data files.
    
    Args:
        filepath (str): Path to the fine data files
        
    Returns:
        torch.Tensor: Tensor of shape (N_fine, H_fine, W_fine, 1)
    """
    files = glob.glob(os.path.join(filepath, "*.txt"))
    files.sort(key=natural_key) # natural order
    
    data_list = []
    
    for file in files:
        data = np.loadtxt(file, dtype=np.float32)
        data = np.expand_dims(data, axis=-1) # Add channel dimension (H_fine, W_fine) -> (H_fine, W_fine, 1)
        data_list.append(data)
    
    data_array = np.stack(data_list, axis=0) # (N_fine, H_fine, W_fine, 1)
    
    print(f"Fine simulation data shape: {data_array.shape}")
    return torch.from_numpy(data_array).float() # Convert to PyTorch Tensor

def load_z_fine_data(filepath):
    """
    Loads and stacks all z_fine simulation data files.
    
    Args:
        filepath (str): Path to the z_fine data files
        
    Returns:
        torch.Tensor: Tensor of shape (N_fine, H_fine, W_fine, 1)
    """
    files = glob.glob(os.path.join(filepath, "*.txt"))
    files.sort(key=natural_key) # natural order

    data_list = []
    
    for file in files:
        data = np.loadtxt(file, dtype=np.float32)
        data = np.expand_dims(data, axis=-1) # Add channel dimension (H_fine, W_fine) -> (H_fine, W_fine, 1)
        data_list.append(data)
    
    data_array = np.stack(data_list, axis=0) # (N_fine, H_fine, W_fine, 1)
    
    print(f"z_fine simulation data shape: {data_array.shape}")
    return torch.from_numpy(data_array).float() # Convert to PyTorch Tensor
    
def load_fine_topographic_features(filepaths_list):
    """
    Loads and stacks all fine topographic feature files.
    
    Args:
        filepaths_list (list): List of paths, one for each topographic channel
        
    Returns:
        torch.Tensor: Tensor of shape (N_topo, H_topo, W_topo, N_topo_channels)
    """
    all_channels_data = []
    
    for channel_idx, filepath in enumerate(filepaths_list):
        files = glob.glob(os.path.join(filepath, "*.txt"))
        files.sort(key=natural_key) # natural order

        channel_data = []
        
        for file in files:
            data = np.loadtxt(file, dtype=np.float32)
            channel_data.append(data)
        
        channel_array = np.stack(channel_data, axis=0) # (N_topo, H_topo, W_topo)
        all_channels_data.append(channel_array)
    
    # Stack all channels: (N_topo_channels, N_topo, H_topo, W_topo)
    all_data = np.stack(all_channels_data, axis=0)
    
    # Reorganize to (N_topo, H_topo, W_topo, N_topo_channels)
    all_data = np.transpose(all_data, (1, 2, 3, 0))
    
    print(f"Fine topographic features shape: {all_data.shape}")
    return torch.from_numpy(all_data).float() # Convert to PyTorch Tensor

def split_dataset(coarse_data, fine_data, topo_data, z_fine_data, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, random_state=42):
    """
    Splits datasets into train, validation, and test while maintaining consistency.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum 1"
    
    n_coarse = coarse_data.shape[0]
    n_fine = fine_data.shape[0]
    n_topo = topo_data.shape[0]
    n_z_fine = z_fine_data.shape[0]

    assert n_coarse == n_fine, f"Coarse data({n_coarse} samples) and Fine data({n_fine} samples) must have the same number of samples"
    assert n_coarse % n_topo == 0, f"N_coarse ({n_coarse}) must be a multiple of N_topo ({n_topo})"
    assert n_topo == n_z_fine, f"Topographic features data({n_topo} samples) and z_fine data({n_z_fine} samples) must have the same number of samples"
    
    indices = np.arange(n_coarse)
    
    train_indices, temp_indices = train_test_split(
        indices, 
        train_size=train_ratio, 
        random_state=random_state
    )
    
    val_size_adjusted = val_ratio / (val_ratio + test_ratio)
    val_indices, test_indices = train_test_split(
        temp_indices, 
        train_size=val_size_adjusted, 
        random_state=random_state
    )
    
    train_topo_indices = train_indices % n_topo
    val_topo_indices = val_indices % n_topo
    test_topo_indices = test_indices % n_topo

    train_z_fine_indices = train_indices % n_z_fine
    val_z_fine_indices = val_indices % n_z_fine
    test_z_fine_indices = test_indices % n_z_fine

    splits = {
        'coarse': {
            'train': coarse_data[train_indices],
            'val': coarse_data[val_indices],
            'test': coarse_data[test_indices]
        },
        'fine': {
            'train': fine_data[train_indices],
            'val': fine_data[val_indices],
            'test': fine_data[test_indices]
        },
        'topo': {
            'train': topo_data[train_topo_indices],
            'val': topo_data[val_topo_indices],
            'test': topo_data[test_topo_indices]
        },
        'z_fine': {
            'train': z_fine_data[train_z_fine_indices],
            'val': z_fine_data[val_z_fine_indices],
            'test': z_fine_data[test_z_fine_indices]
        }
    }
    
    return splits

def get_files_sorted(folder):
    files = glob.glob(os.path.join(folder, "*.txt"))
    files.sort(key=natural_key)
    return files

#! test of passing only data paths instead of loading everything into memory
def load_and_split_all_data_paths(coarse_folder, fine_folder, topo_folders, z_folder,
                                  train_ratio=0.7, val_ratio=0.1, test_ratio=0.2,
                                  random_state=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum 1"
    
    coarse_paths = get_files_sorted(coarse_folder)
    fine_paths   = get_files_sorted(fine_folder)
    if z_folder is not None:
        z_paths      = get_files_sorted(z_folder)
    else:
        z_paths = []

    n = len(coarse_paths)
    indices = np.arange(n)
    train_idx, temp_idx = train_test_split(indices, train_size=train_ratio, random_state=random_state)
    val_size_adjusted = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(temp_idx, train_size=val_size_adjusted, random_state=random_state)

    splits = {
        'train': train_idx,
        'val':   val_idx,
        'test':  test_idx
    }

    paths = {
        'coarse_paths': coarse_paths,
        'fine_paths': fine_paths,
        'topo_folders': topo_folders,
        'z_paths': z_paths
    }

    return splits, paths

def load_data_paths_per_split(coarse_folder_train, fine_folder_train,
                              coarse_folder_val,   fine_folder_val,
                              coarse_folder_test,  fine_folder_test,
                              topo_folders, z_folder):
    """
    Reads only the paths of each split, already previously separated into folders.
    It does not do any random splitting.
    """
    def paths_for_split(coarse_folder, fine_folder):
        coarse_paths = get_files_sorted(coarse_folder)
        fine_paths   = get_files_sorted(fine_folder)
        assert len(coarse_paths) > 0, f"There are no .txt files in {coarse_folder}"
        assert len(coarse_paths) == len(fine_paths), \
            f"coarse ({len(coarse_paths)}) and fine ({len(fine_paths)}) from {coarse_folder} do not match"
        z_paths = get_files_sorted(z_folder) if z_folder is not None else []
        return {'coarse_paths': coarse_paths, 'fine_paths': fine_paths,
                'topo_folders': topo_folders, 'z_paths': z_paths}

    paths = {'train': paths_for_split(coarse_folder_train, fine_folder_train),
             'val':   paths_for_split(coarse_folder_val,   fine_folder_val),
             'test':  paths_for_split(coarse_folder_test,  fine_folder_test)}

    # Trivial indices 0..N-1 per split, to reuse the per-rank sharding as is
    splits = {name: np.arange(len(p['coarse_paths'])) for name, p in paths.items()}
    return splits, paths

def load_local_data(paths, indices, dtype=torch.float32, device="cpu", patch_based_mapping=False):
    """
    Unified function to load local dynamic and static data on each rank.
    
    Args:
        paths (dict): Dictionary with paths ('coarse_paths', 'fine_paths', 'topo_folders', 'z_paths').
        indices (list): List of indices to load.
        dtype (torch.dtype): Data type.
        device (str): Device ('cpu' or 'cuda').
        patch_based_mapping (bool): 
            - True: Uses the complex logic of extracting IDs from the coarse file name
              to select the corresponding topographic map from a sorted list. (For Patch-based UNet).
            - False: Uses the simple logic of loading everything and repeating the static maps to match 
              N_dyn (For Full-scale or Partitioned where the domain is fixed).
    """

    def natural_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]

    # Internal function to extract the ID from the file name (Only used if patch_based_mapping=True)
    def get_chunk_id_from_name(filepath):
        basename = os.path.basename(filepath)
        # Look for _DIGIT.txt at the end
        match = re.search(r'_(\d+)\.[a-zA-Z]+$', basename)
        if match: return int(match.group(1))
        # Look for red_DIGIT
        match_red = re.search(r'red_(\d+)', filepath)
        if match_red: return int(match_red.group(1))
        # Fallback: last number
        digits = re.findall(r'\d+', basename)
        if digits: return int(digits[-1])
        raise ValueError(f"Could not extract ID from file: {basename}")

    # DYNAMIC DATA LOADING (Common to both methods)
    local_coarse_paths = [paths['coarse_paths'][i] for i in indices]
    local_fine_paths   = [paths['fine_paths'][i]   for i in indices]

    coarse_np = [np.loadtxt(p) for p in local_coarse_paths]
    fine_np   = [np.loadtxt(p) for p in local_fine_paths]

    # Add channel and stack
    coarse_np = np.stack(coarse_np, axis=0)[..., np.newaxis] 
    fine_np   = np.stack(fine_np,   axis=0)[..., np.newaxis] 

    coarse = torch.tensor(coarse_np, dtype=dtype, device=device)
    fine   = torch.tensor(fine_np,   dtype=dtype, device=device)

    N_local, H, W, _ = fine.shape
    
    # STATIC DATA LOADING (Branched Logic)
    
    # Z Fine
    z_tensor = torch.zeros((N_local, H, W, 1), dtype=dtype, device=device)

    if 'z_paths' in paths and paths['z_paths']:
        z_paths_sorted = sorted(paths['z_paths'], key=natural_key)
        
        if patch_based_mapping:
            # PATCH-BASED MODE (ID-based mapping)
            n_z_chunks = len(z_paths_sorted)
            # Load all the master maps
            z_data_list = [np.loadtxt(zp) for zp in z_paths_sorted]
            all_z_chunks = np.stack(z_data_list, axis=0)[..., np.newaxis] 
            
            final_z_list = []
            for c_path in local_coarse_paths:
                chunk_id = get_chunk_id_from_name(c_path)
                chunk_idx = chunk_id - 1
                if chunk_idx < 0 or chunk_idx >= n_z_chunks:
                     # Simple correction in case the ID is 0-based or out of range
                     chunk_idx = max(0, min(chunk_idx, n_z_chunks - 1))
                final_z_list.append(all_z_chunks[chunk_idx])
            
            final_z_np = np.stack(final_z_list, axis=0)
            z_tensor = torch.tensor(final_z_np, dtype=dtype, device=device)
            
        else:
            # FULL-RANGE/PARTITIONED MODE (Simple repetition)
            # Loads all available Z maps and stacks them in depth or repeats them
            z_np_list = [np.loadtxt(zp) for zp in z_paths_sorted]
            if len(z_np_list) > 1:
                z_np = np.stack(z_np_list, axis=-1) # (H, W, n_z) - Rare, usually Z is 1 layer
            else:
                z_np = z_np_list[0][..., np.newaxis] # (H, W, 1)
            
            # Repeat to match the current dynamic batch (N_local)
            z_tensor = torch.tensor(np.stack([z_np]*N_local, axis=0), dtype=dtype, device=device)


    # Topo (DEM, Slope, Catchment)
    # We assume 3 channels by default, it will be adjusted if data is loaded
    topo_tensor = torch.zeros((N_local, H, W, 3), dtype=dtype, device=device)

    if 'topo_folders' in paths and paths['topo_folders'] is not None:
        n_features = len(paths['topo_folders'])
        
        # Load all topo paths
        paths_by_feature = []
        for folder in paths['topo_folders']:
            files = glob.glob(os.path.join(folder, "*.txt"))
            if not files: raise ValueError(f"No files found in {folder}")
            paths_by_feature.append(sorted(files, key=natural_key))
            
        if patch_based_mapping:
            # === PATCH-BASED MODE (ID-based mapping) ===
            n_topo_chunks = len(paths_by_feature[0])
            
            # Load masters (42, H, W, 3)
            all_topo_chunks_list = []
            for i_chunk in range(n_topo_chunks):
                chunk_features = []
                for i_feat in range(n_features):
                    f_path = paths_by_feature[i_feat][i_chunk]
                    chunk_features.append(np.loadtxt(f_path))
                all_topo_chunks_list.append(np.stack(chunk_features, axis=-1))
            
            topo_np_all_chunks = np.stack(all_topo_chunks_list, axis=0)

            # Assign
            final_topo_list = []
            for c_path in local_coarse_paths:
                chunk_id = get_chunk_id_from_name(c_path)
                chunk_idx = chunk_id - 1
                if chunk_idx < 0 or chunk_idx >= n_topo_chunks:
                     chunk_idx = max(0, min(chunk_idx, n_topo_chunks - 1))
                final_topo_list.append(topo_np_all_chunks[chunk_idx])
                
            final_topo_np = np.stack(final_topo_list, axis=0)
            topo_tensor = torch.tensor(final_topo_np, dtype=dtype, device=device)
            
        else:
            # FULL-RANGE/PARTITIONED MODE (Simple repetition)
            # Here we assume each folder has a single file (the complete map) 
            
            topo_list = []
            # We flatten the list: we load everything in the folders
            for feat_paths in paths_by_feature:
                for tp in feat_paths:
                    topo_list.append(np.loadtxt(tp))
            
            # We stack everything along the channel dimension (H, W, n_total_files)
            topo_np = np.stack(topo_list, axis=-1) 
            
            # We repeat to match N_local
            topo_tensor = torch.tensor(np.stack([topo_np]*N_local, axis=0), dtype=dtype, device=device)

    return coarse, topo_tensor, fine, z_tensor


def load_and_split_all_data(coarse_filepath, fine_filepath, topo_filepaths_list, z_fine_filepath, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, random_state=42):
    """
    Wrapper function that loads all data and splits it.
    """
    print("Loading coarse, fine, and topographic data...")
    
    coarse_data = load_coarse_simulation_data(coarse_filepath)
    fine_data = load_fine_simulation_data(fine_filepath)
    topo_data = load_fine_topographic_features(topo_filepaths_list)
    z_fine_data = load_z_fine_data(z_fine_filepath)
    
    splits = split_dataset(coarse_data, fine_data, topo_data, z_fine_data, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, random_state=random_state)

    return splits

def create_train_validation_test_datasets_per_rank(splits, world_size, global_rank, deterministic=True, seed=42):
    """
    Creates deterministic rank-wise splits for train/val/test. This does not mean that if we train twice the same model, 
    we will get the same results, since shuffling inside each epoch is still random, and also the algorithms themselves may be non-deterministic.
    But at least the data each rank sees will be the same between runs.

    Args:
        splits (dict): Dictionary with data divided by split_dataset()
        world_size (int): Total number of ranks (processes)
        global_rank (int): Current process rank
        deterministic (bool): If True, uses a fixed seed for shuffling
        seed (int): Seed for random number generator if deterministic is True

    Returns:
        tuple: (X_train, y_train, z_fine_train,
                X_val, y_val, z_fine_val,
                X_test, y_test, z_fine_test)
               where X_* are tuples of (coarse_data, topo_data),
               y_* are fine_data and z_fine_* are fine z (DEM values)
    """
    def split_for_rank(data):
        n = data.shape[0]
        if deterministic:
            # deterministic permutation identical across runs
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            data = data[perm]
        per_rank = n // world_size
        start = global_rank * per_rank
        end = (global_rank + 1) * per_rank if global_rank < world_size - 1 else n
        return data[start:end]

    # sanity checks: all splits must have same length across modalities
    for split_name in ['train', 'val', 'test']:
        n_coarse = splits['coarse'][split_name].shape[0]
        n_fine = splits['fine'][split_name].shape[0]
        n_topo = splits['topo'][split_name].shape[0]
        n_z_fine = splits['z_fine'][split_name].shape[0]

        assert n_coarse == n_fine == n_topo == n_z_fine, \
            f"Inconsistent sample counts in {split_name}: coarse={n_coarse}, fine={n_fine}, topo={n_topo}, z_fine={n_z_fine}"

    # TRAIN
    X_train = (
        split_for_rank(splits['coarse']['train']),
        split_for_rank(splits['topo']['train'])
    )
    y_train = split_for_rank(splits['fine']['train'])
    z_fine_train = split_for_rank(splits['z_fine']['train'])

    # VAL
    X_val = (
        split_for_rank(splits['coarse']['val']),
        split_for_rank(splits['topo']['val'])
    )
    y_val = split_for_rank(splits['fine']['val'])
    z_fine_val = split_for_rank(splits['z_fine']['val'])

    # TEST
    X_test = (
        split_for_rank(splits['coarse']['test']),
        split_for_rank(splits['topo']['test'])
    )
    y_test = split_for_rank(splits['fine']['test'])
    z_fine_test = split_for_rank(splits['z_fine']['test'])

    return (
        X_train, y_train, z_fine_train,
        X_val, y_val, z_fine_val,
        X_test, y_test, z_fine_test
    )

def print_memory_usage(tag, global_rank, device):
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / (1024 ** 3)  # GB
    print(f"[Rank {global_rank}] {tag}: CPU RAM = {mem:.2f} GB", flush=True)
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        print(f"[Rank {global_rank}] {tag}: GPU mem allocated = {allocated:.2f} GB, reserved = {reserved:.2f} GB", flush=True)

def diagnose_all_data(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Diagnoses common data problems for PyTorch Tensors in distributed training.
    Each rank computes its stats, and only rank 0 prints them all.
    X_* are tuples: (X_coarse, X_topo), where X_topo has shape [N, H, W, C].
    y_* are Tensors of shape [N, H, W, 1].
    """

    def compute_stats(Xc, Xt, y):
        stats = {}

        # NaN / Inf
        stats['nan'] = torch.isnan(Xc).any() or torch.isnan(Xt).any() or torch.isnan(y).any()
        stats['inf'] = torch.isinf(Xc).any() or torch.isinf(Xt).any() or torch.isinf(y).any()

        # Ranges
        stats['Xc_range'] = (Xc.min().item(), Xc.max().item())
        stats['Xt_range'] = [(Xt[:, :, :, c].min().item(), Xt[:, :, :, c].max().item()) for c in range(Xt.shape[3])]
        stats['y_range']  = (y.min().item(), y.max().item())

        # Variances
        stats['Xc_var'] = torch.var(Xc).item()
        stats['Xt_var'] = [torch.var(Xt[:, :, :, c]).item() for c in range(Xt.shape[3])]
        stats['y_var'] = torch.var(y).item()

        # Means
        stats['Xc_mean'] = torch.mean(Xc).item()
        stats['Xt_mean'] = [torch.mean(Xt[:, :, :, c]).item() for c in range(Xt.shape[3])]
        stats['y_mean'] = torch.mean(y).item()

        # Sizes
        stats['N'] = Xc.shape[0]

        return stats

    # Compute stats locally per rank
    local_stats = {
        'train': compute_stats(X_train[0], X_train[1], y_train),
        'val':   compute_stats(X_val[0], X_val[1], y_val),
        'test':  compute_stats(X_test[0], X_test[1], y_test)
    }

    # Gather all stats to rank 0
    if dist.is_initialized():
        all_stats = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_stats, local_stats)
    else:
        all_stats = [local_stats]

    # Only rank 0 prints
    if not dist.is_initialized() or dist.get_rank() == 0:
        print("\n🔬 DATA DIAGNOSIS (GLOBAL VIEW)")
        print("=" * 60)
        for r, stats in enumerate(all_stats):
            print(f"\n--- Rank {r} ---")
            if stats is None:
                # In some environments all_gather_object may leave entries as None if not received;
                # skip these to avoid "None is not subscriptable" errors.
                print(f"No stats available for rank {r} (None). Skipping.")
                continue
            for split in ['train', 'val', 'test']:
                s = stats.get(split)
                if s is None:
                    print(f"No '{split}' stats for rank {r}.")
                    continue
                print(f"\n📊 {split.upper()} STATISTICS:")
                print(f"Samples: {s['N']}")
                print(f"NaN present: {s['nan']}, Inf present: {s['inf']}")
                print(f"X_coarse range: {s['Xc_range']}, mean: {s['Xc_mean']:.6f}, var: {s['Xc_var']:.6f}")
                for c, (rmin, rmax) in enumerate(s['Xt_range']):
                    print(f"X_topo channel {c} range: [{rmin:.6f}, {rmax:.6f}], mean: {s['Xt_mean'][c]:.6f}, var: {s['Xt_var'][c]:.6f}")
                print(f"y range: {s['y_range']}, mean: {s['y_mean']:.6f}, var: {s['y_var']:.6f}")
        print("=" * 60)

def normalize_all_datasets_minmax(X_train_coarse, X_train_topo, y_train_fine, z_fine_train,
                                   X_val_coarse, X_val_topo, y_val_fine, z_fine_val,
                                   X_test_coarse, X_test_topo, y_test_fine, z_fine_test,
                                   device,
                                   log1p_exp1m_transform=False):
    """
    Performs Min-Max normalization on all datasets.
    
    Note: Normalization parameters (min/max) are computed ONLY from the training set
          to avoid data leakage.
    """
    if log1p_exp1m_transform: # Apply log1p to handle skewed distributions, which are h_fine and h_coarse
        X_train_coarse = torch.log1p(X_train_coarse)
        X_val_coarse   = torch.log1p(X_val_coarse)
        X_test_coarse  = torch.log1p(X_test_coarse)
        y_train_fine = torch.log1p(y_train_fine)
        y_val_fine   = torch.log1p(y_val_fine)  
        y_test_fine  = torch.log1p(y_test_fine)

    # Compute min/max from training data (from all ranks if DDP. We use all_reduce to get global min/max)
    Xc_min, Xc_max = compute_global_minmax_distributed(X_train_coarse, device=device)
    Xt_min, Xt_max = compute_global_minmax_distributed(X_train_topo, dim=(0,1,2), device=device)
    y_min,  y_max  = compute_global_minmax_distributed(y_train_fine, device=device)
    z_min, z_max = None, None
    z_min,  z_max  = compute_global_minmax_distributed(z_fine_train, device=device)

    # Coarse
    X_train_coarse = (X_train_coarse - Xc_min) / (Xc_max - Xc_min + 1e-8)
    X_val_coarse   = (X_val_coarse - Xc_min) / (Xc_max - Xc_min + 1e-8)
    X_test_coarse  = (X_test_coarse - Xc_min) / (Xc_max - Xc_min + 1e-8)

    # Topographic features (channel-wise)
    X_train_topo = (X_train_topo - Xt_min) / (Xt_max - Xt_min + 1e-8)
    X_val_topo   = (X_val_topo - Xt_min) / (Xt_max - Xt_min + 1e-8)
    X_test_topo  = (X_test_topo - Xt_min) / (Xt_max - Xt_min + 1e-8)

    # Fine (output)
    y_train_fine = (y_train_fine - y_min) / (y_max - y_min + 1e-8)
    y_val_fine   = (y_val_fine - y_min) / (y_max - y_min + 1e-8)
    y_test_fine  = (y_test_fine - y_min) / (y_max - y_min + 1e-8)

    # z_fine
    z_fine_train = (z_fine_train - z_min) / (z_max - z_min + 1e-8)
    z_fine_val   = (z_fine_val - z_min) / (z_max - z_min + 1e-8)
    z_fine_test  = (z_fine_test - z_min) / (z_max - z_min + 1e-8)

    if not dist.is_initialized() or dist.get_rank() == 0:  # Only rank 0 prints
        print("Normalization parameters:")
        print(f"Xc_min: {Xc_min.item():.6f}, Xc_max: {Xc_max.item():.6f}")
        print("Xt_min per channel:", Xt_min.flatten().tolist())
        print("Xt_max per channel:", Xt_max.flatten().tolist())
        print(f"y_min:  {y_min.item():.6f}, y_max:  {y_max.item():.6f}")
        print(f"z_min:  {z_min.item():.6f}, z_max:  {z_max.item():.6f}")

    return (
        X_train_coarse, X_train_topo, y_train_fine, z_fine_train,
        X_val_coarse, X_val_topo, y_val_fine, z_fine_val,
        X_test_coarse, X_test_topo, y_test_fine, z_fine_test,
        # Return min/max values for inverse transformation later if needed for denormalization
        (Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max, z_min, z_max)
    )

def compute_global_minmax_distributed(tensor, dim=None, device=None):
    """
    Computes the global min and max of a tensor across all ranks (DDP).
    
    Args:
        tensor (torch.Tensor): Local tensor of the current rank.
        dim (tuple or None): Dimensions over which to compute the local min/max before synchronizing.
                             E.g.: (0,1,2) to normalize channel by channel (channel being the last dim).
                             If None, computes the global min/max of the whole tensor.
        device (torch.device or None): Device where the local tensors are moved before all_reduce.

    Returns:
        global_min, global_max (torch.Tensor): Tensors with the global min/max.
    """
    # Local min and max
    local_min = tensor.amin(dim=dim, keepdim=True) if dim is not None else torch.min(tensor)
    local_max = tensor.amax(dim=dim, keepdim=True) if dim is not None else torch.max(tensor)

    # Move to the GPU of the current rank
    local_min = local_min.to(device)
    local_max = local_max.to(device)

    if dist.is_available() and dist.is_initialized():
        global_min = local_min.clone()
        global_max = local_max.clone()
        dist.all_reduce(global_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
        # Return to the host (CPU) to save or print them
        return global_min.cpu(), global_max.cpu()
    else:
        return local_min.cpu(), local_max.cpu()

def prepare_real_case_inputs(
    H_COARSE_REAL_CASE_DATA_PATH,
    Z_FINE_PATH,
    TOPO_DATA_PATHS,
    norm_params,
    device,
    H_FINE_REAL_CASE_DATA_PATH=None,
    LOG1P_EXP1M_TRANSFORM=False
):
    """
    Loads, normalizes, transforms and prepares the data of a real case for evaluation.
    Returns (X_real_case, y_real_case, z_fine_real_case)
    where X_real_case = (Xc_real_case, Xt_real_case).
    """

    # --- Load h_coarse ---
    Xc_min, Xc_max = norm_params[0], norm_params[1]
    Xc_real_case = load_coarse_simulation_data(H_COARSE_REAL_CASE_DATA_PATH)
    if LOG1P_EXP1M_TRANSFORM:
        Xc_real_case = torch.log1p(Xc_real_case)
    Xc_real_case = (Xc_real_case - Xc_min) / (Xc_max - Xc_min + 1e-8)
    Xc_real_case = Xc_real_case.to(device)

    # --- Load h_fine (optional) ---
    y_real_case = None
    if H_FINE_REAL_CASE_DATA_PATH is not None:
        y_min, y_max = norm_params[4], norm_params[5]
        y_real_case = load_fine_simulation_data(H_FINE_REAL_CASE_DATA_PATH)
        if LOG1P_EXP1M_TRANSFORM:
            y_real_case = torch.log1p(y_real_case)
        y_real_case = (y_real_case - y_min) / (y_max - y_min + 1e-8)
        y_real_case = y_real_case.to(device)

    # --- Load z_fine ---
    z_min, z_max = norm_params[6], norm_params[7]
    z_fine_real_case = load_z_fine_data(Z_FINE_PATH)
    z_fine_real_case = (z_fine_real_case - z_min) / (z_max - z_min + 1e-8)
    z_fine_real_case = z_fine_real_case.to(device)

    # --- Load topo ---
    Xt_min, Xt_max = norm_params[2], norm_params[3]
    Xt_real_case = load_fine_topographic_features(TOPO_DATA_PATHS)
    Xt_real_case = (Xt_real_case - Xt_min) / (Xt_max - Xt_min + 1e-8)
    Xt_real_case = Xt_real_case.to(device)

    # --- Expand topo & z_fine to match coarse length ---
    num_groups = Xc_real_case.shape[0] // Xt_real_case.shape[0]
    Xt_real_case = Xt_real_case.repeat(num_groups, 1, 1, 1)
    z_fine_real_case = z_fine_real_case.repeat(num_groups, 1, 1, 1)

    # --- Package inputs X---
    X_real_case = (Xc_real_case, Xt_real_case)

    return X_real_case, y_real_case, z_fine_real_case

def plot_pixel_value_distribution(y_tensor, save_path, bins=100, log_scale=True, title="Depth distribution", x_range=None):
    """
    Draws a histogram of the pixel value distribution
    in a (N, H, W, 1) or (N, H, W) tensor, and saves it to a file.

    Args:
        y_tensor (torch.Tensor or np.ndarray): Tensor with the depth values.
        save_path (str): Path to save the figure.
        bins (int): Number of bins for the histogram.
        log_scale (bool): If True, uses a logarithmic scale on the Y axis.
        title (str): Plot title.
        x_range (tuple): (min, max) range of values to show on the X axis.
    """
    if isinstance(y_tensor, torch.Tensor):
        y_np = y_tensor.detach().cpu().numpy()
    else:
        y_np = y_tensor

    # Flatten all values
    pixel_values = y_np.reshape(-1)

    # Filter if an X range is specified
    if x_range is not None:
        pixel_values = pixel_values[(pixel_values >= x_range[0]) & (pixel_values <= x_range[1])]

    plt.figure(figsize=(8, 5))
    plt.hist(pixel_values, bins=bins, color='steelblue', edgecolor='black')
    
    if log_scale:
        plt.yscale('log')
    
    if x_range:
        plt.xlim(x_range)

    plt.xlabel("Depth value")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Histogram saved to: {save_path}")
