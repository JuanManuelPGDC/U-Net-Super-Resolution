from __future__ import annotations
import torch
import numpy as np
import re
import glob
import os
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr
from unet_model import ResizeWithBicubic, ResizeWithClassicalSubGrid
import pickle
from itertools import zip_longest
from collections import Counter
from collections import defaultdict


def save_tensor_as_ascii_grids(tensor, xllcorner, yllcorner, cell_size, filename, extension_archivo, NODATA_value=-9999):
    """
    Saves each batch of a tensor of size (batch, H, W, 1) as an ASCII grid file.
    """
    # Ensure tensor is on CPU and convert to NumPy
    tensor_np = tensor.cpu().numpy() if isinstance(tensor, torch.Tensor) else tensor
    batch_size, nrows, ncols, channels = tensor_np.shape
    assert channels == 1, "Only one channel is supported for saving in ASCII grid format."
    
    for i in range(batch_size):
        data = tensor_np[i, :, :, 0]
        full_name = f"{filename}_{i}.{extension_archivo}"
        with open(full_name, "w") as f:
            f.write(f"ncols         {ncols}\n")
            f.write(f"nrows         {nrows}\n")
            f.write(f"xllcorner     {xllcorner}\n")
            f.write(f"yllcorner     {yllcorner}\n")
            f.write(f"cellsize      {cell_size}\n")
            f.write(f"NODATA_value  {NODATA_value}\n")
            for row in data:
                f.write(" ".join(str(x) if not np.isnan(x) else str(NODATA_value) for x in row) + "\n")

def save_file_as_ascii_grids(initial_filepath, xllcorner, yllcorner, cell_size, filename, extension_archivo, NODATA_value=-9999):
    """
    Reads a text file with data (batch, H, W, 1) and saves each batch as an ASCII grid file.
    The text file must contain data compatible with np.loadtxt.
    """
    data = np.loadtxt(initial_filepath, dtype=np.float32) # Ensure float32
    
    if data.ndim == 2:
        # Assume a single batch and a single channel
        data = data[np.newaxis, :, :, np.newaxis]
    elif data.ndim == 3:
        # Assume (batch, H, W) -> add channel dimension
        data = data[:, :, :, np.newaxis]
    elif data.ndim == 4:
        pass # Already in correct shape
    else:
        raise ValueError("Text file does not have a compatible format (2D, 3D, or 4D).")

    batch_size, nrows, ncols, channels = data.shape
    assert channels == 1, "Only one channel is supported for saving in ASCII grid format."

    for i in range(batch_size):
        grid = data[i, :, :, 0]
        full_name = f"{filename}_{i}.{extension_archivo}"
        with open(full_name, "w") as f:
            f.write(f"ncols         {ncols}\n")
            f.write(f"nrows         {nrows}\n")
            f.write(f"xllcorner     {xllcorner}\n")
            f.write(f"yllcorner     {yllcorner}\n")
            f.write(f"cellsize      {cell_size}\n")
            f.write(f"NODATA_value  {NODATA_value}\n")
            for row in grid:
                f.write(" ".join(str(x) if not np.isnan(x) else str(NODATA_value) for x in row) + "\n")

def load_and_stitch_and_plot_tensors_from_files(folders_to_search_list, file_pattern_list, 
                                                n_samples, n_subs, n_cols, 
                                                title_list, cmap_list,
                                                save_path='./stitched_predictions_plots'):
    
    # --- Helper: Natural Order ---
    def natural_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]

    # --- Helper: Robust Stitching ---
    def stitch_tensor(tensor_flat, n_samples, n_subs, n_cols):
        if n_cols is None: raise ValueError("Missing n_cols")
        n_rows = n_subs // n_cols
        
        stitched_list = []
        # Now tensor_flat is correctly ordered:
        # [Sample1_Chunk1...Sample1_Chunk42, Sample2_Chunk1...]
        for i in range(n_samples):
            # Extract all the chunks of a SINGLE sample
            patches = tensor_flat[i*n_subs : (i+1)*n_subs]
            
            rows_images = []
            for r in range(n_rows):
                row_patches = patches[r*n_cols : (r+1)*n_cols]
                    # Concatenate horizontally
                if len(row_patches) > 0:
                    row_img = torch.cat(list(row_patches), dim=1) 
                    rows_images.append(row_img)
            
            if rows_images:
                full_img = torch.cat(rows_images, dim=0)
                stitched_list.append(full_img)
            
        if not stitched_list:
            raise ValueError("Could not create stitched images (empty list).")

        return torch.stack(stitched_list, dim=0)

    # --- Processing ---
    stitched_tensors_per_variable = []
    
    # Check that the number of folders matches the sub-chunks (subs)
    # We assume folders_to_search_list is ordered: red_1, red_2... red_42
    if len(folders_to_search_list) != n_subs:
        print(f"⚠️ Warning: You have {len(folders_to_search_list)} folders but n_subs={n_subs}. Make sure they match spatially.")

    for pattern in file_pattern_list:
        print(f"Searching for files for pattern: {pattern}...")
        
        # Temporary structure: files_matrix[sample_index][chunk_index]
        files_matrix = [[None for _ in range(n_subs)] for _ in range(n_samples)]
        
        # We iterate over the folders (which represent the spatial CHUNKS)
        for chunk_idx, folder in enumerate(folders_to_search_list):
            if chunk_idx >= n_subs: break # Safety

            found_in_folder = glob.glob(os.path.join(folder, pattern))
            # Sort by name to ensure Sample 1 comes before Sample 2
            found_in_folder.sort(key=natural_key)
            
            # Take only the needed ones (in case there is junk in the folder)
            found_in_folder = found_in_folder[:n_samples]
            
            if len(found_in_folder) < n_samples:
                print(f"❌ Critical Error: In folder '{folder}' I only found {len(found_in_folder)} files for '{pattern}', I need {n_samples}.")
                return

            # Assign each file to its corresponding Sample
            for sample_idx, f_path in enumerate(found_in_folder):
                files_matrix[sample_idx][chunk_idx] = f_path

        # FLATTEN THE LIST IN THE CORRECT ORDER
        # Desired order: [Sample1_Chunk1, Sample1_Chunk2... Sample1_Chunk42, Sample2_Chunk1...]
        files_to_load = []
        for s in range(n_samples):
            for c in range(n_subs):
                file_path = files_matrix[s][c]
                if file_path is None:
                    print(f"❌ Error: Missing file for Sample {s}, Chunk {c}")
                    return
                files_to_load.append(file_path)

        print(f"  -> Loading {len(files_to_load)} ordered files...")

        data_list = []
        for f in files_to_load:
            try:
                if f.endswith('.txt'):
                    arr = np.loadtxt(f, dtype=np.float32)
                else:
                    arr = torch.load(f, map_location='cpu')
                    if isinstance(arr, torch.Tensor): arr = arr.numpy()
                
                if arr.ndim == 2: arr = arr[..., np.newaxis]
                data_list.append(arr)
            except Exception as e:
                print(f"Error reading {f}: {e}")
                return

        # Create tensor and stitch
        tensor_flat = torch.tensor(np.stack(data_list, axis=0)) # (Total, H, W, C)
        
        try:
            stitched_img = stitch_tensor(tensor_flat, n_samples, n_subs, n_cols)
            stitched_tensors_per_variable.append(stitched_img)
        except Exception as e:
            print(f"Error stitching for {pattern}: {e}")
            return

    # --- Plotting ---
    if not stitched_tensors_per_variable:
        print("No tensors to plot.")
        return

    n_vars = len(stitched_tensors_per_variable)
    fig, axes = plt.subplots(n_samples, n_vars, figsize=(5 * n_vars, 5 * n_samples))
    
    if n_samples == 1 and n_vars == 1: axes = np.array([[axes]])
    elif n_samples == 1: axes = axes.reshape(1, -1)
    elif n_vars == 1: axes = axes.reshape(-1, 1)

    for i in range(n_samples):
        for j in range(n_vars):
            ax = axes[i, j]
            # Access: Variable J, Sample I
            img = stitched_tensors_per_variable[j][i, :, :, 0].cpu().numpy()
            
            cmap = cmap_list[j] if j < len(cmap_list) else 'viridis'
            title = title_list[j] if j < len(title_list) else f"Var {j}"
            
            vmin, vmax = None, None
            if 'Binary' in title or 'Bin' in title: vmin, vmax = -1, 1
            
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{title}\nSample {i+1}")
            ax.axis('off')
            
            # Colorbar only in the last column to avoid clutter, or in all of them if you prefer
            if j == n_vars - 1:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                 plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved successfully to: {save_path}")
    
def visualize_predictions(model, X_test, y_test, z_fine_test,
                                  save_path, total_pixels_to_crop_on_each_dim, cell_size_ratio,
                                  log1p_exp1m_transform=False,
                                  normalization_parameters=None,
                                  n_samples=5, cmap='terrain', seed=42,
                                  device='cpu', clip_value_min=None, clip_value_max=None,
                                  error_threshold=0.01,
                                  grouping_parameter_for_subgrid_rows=1,
                                  grouping_parameter_for_subgrid_cols=1,
                                  specific_indices=None,
                                  PATCH_BASED_MAPPING=False,
                                  NUMBER_OF_SUBDOMAINS=None,
                                  NUMBER_OF_COLUMNS_IN_SUBDOMAINS=None
                                  ):
    """
    Visualizes and compares UNet vs Bicubic (with central crop) vs Ground Truth.
    Adds an absolute error map between UNet and Ground Truth,
    showing only errors greater than `error_threshold`.
    """
    cmap_reds = plt.cm.viridis.copy()
    cmap_reds.set_bad(color='white')  # to set the color used to mark pixels < error_threshold

    np.random.seed(seed)
    model.eval()
    model.to(device)

    X_coarse, X_topo = X_test
    N_total_entries = X_coarse.shape[0]

    # --------------------------------------------------------------
    # 1. INDEX SELECTION (Time Steps vs Images)
    # --------------------------------------------------------------
    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
        if N_total_entries % NUMBER_OF_SUBDOMAINS != 0:
            raise ValueError(f"Total data ({N_total_entries}) not divisible by subdomains ({NUMBER_OF_SUBDOMAINS})")
        N_time_steps = N_total_entries // NUMBER_OF_SUBDOMAINS
        max_index = N_time_steps
        print(f"Patch-Based mode: {N_total_entries} patches represent {N_time_steps} complete maps.")
    else:
        max_index = N_total_entries

    if specific_indices is not None:
        indices = np.array(specific_indices)
        if np.any(indices >= max_index) or np.any(indices < 0):
            raise ValueError(f"Indices out of range [0, {max_index-1}]")
        n_samples = len(indices)
        print(f"Visualizing {n_samples} specific samples: {indices}")
    else:
        n_samples = min(n_samples, max_index)
        indices = np.random.choice(max_index, n_samples, replace=False)
        print(f"Visualizing {n_samples} random samples: {indices}")

    # --------------------------------------------------------------
    # 2. PATCH BATCH PREPARATION (Expanded Indices)
    # --------------------------------------------------------------
    # If Patch-Based, we expand the indices (e.g.: idx 0 -> patches 0 to 41)
    # If Normal, the indices are direct.
    
    expanded_indices = []
    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
        for idx in indices:
            start = idx * NUMBER_OF_SUBDOMAINS
            end = start + NUMBER_OF_SUBDOMAINS
            expanded_indices.extend(range(start, end))
    else:
        expanded_indices = indices
    
    # Load data (Patches or complete images depending on the case)
    # Note: Here we load ALL the necessary patches at once.
    Xc_sub = X_coarse[expanded_indices].to(device)
    Xt_sub = X_topo[expanded_indices].to(device)
    y_sub = y_test[expanded_indices].to(device)
    z_fine_sub = z_fine_test[expanded_indices].to(device)

    # --------------------------------------------------------------
    # 3. PREDICTION AND CROPPING (On individual patches)
    # --------------------------------------------------------------
    with torch.no_grad():
        pred = model(Xc_sub, Xt_sub)

    # Denormalize
    if normalization_parameters is not None:
        Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max, z_min, z_max = normalization_parameters
        Xc_min, Xc_max = Xc_min.to(device), Xc_max.to(device)
        Xt_min, Xt_max = Xt_min.to(device), Xt_max.to(device)
        y_min, y_max = y_min.to(device), y_max.to(device)
        z_min, z_max = z_min.to(device), z_max.to(device)

        Xc_sub = Xc_sub * (Xc_max - Xc_min + 1e-8) + Xc_min
        Xt_sub = Xt_sub * (Xt_max - Xt_min + 1e-8) + Xt_min
        pred = pred * (y_max - y_min + 1e-8) + y_min
        y_sub = y_sub * (y_max - y_min + 1e-8) + y_min
        z_fine_sub = z_fine_sub * (z_max - z_min + 1e-8) + z_min

    if log1p_exp1m_transform: # inverse transform
        pred = torch.expm1(pred)
        y_sub = torch.expm1(y_sub)
        Xc_sub = torch.expm1(Xc_sub)

    # Central crop of the targets y_sub and z_fine_sub so they match pred dimensions (normally they already match, this is in case there is a non-integer //2 division)
    H_pred, W_pred = pred.shape[1:3]
    H_true_y, W_true_y = y_sub.shape[1:3]
    H_true_z, W_true_z = z_fine_sub.shape[1:3]
    crop_h_y = (H_true_y - H_pred) // 2
    crop_w_y = (W_true_y - W_pred) // 2
    crop_h_z = (H_true_z - H_pred) // 2
    crop_w_z = (W_true_z - W_pred) // 2
    y_sub_cropped = y_sub[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]
    z_fine_sub_cropped = z_fine_sub[:, crop_h_z:H_true_z - crop_h_z, crop_w_z:W_true_z - crop_w_z, :]

    # Central crop of the inputs Xc_sub and Xt_sub so they match pred dimensions
    crop_coarse = (total_pixels_to_crop_on_each_dim // cell_size_ratio) // 2
    Xc_sub_cropped = Xc_sub[:, crop_coarse:-crop_coarse, crop_coarse:-crop_coarse, :]
    crop_topo = total_pixels_to_crop_on_each_dim // 2
    Xt_sub_cropped = Xt_sub[:, crop_topo:-crop_topo, crop_topo:-crop_topo, :]

    # Bicubic resize
    target_h_resize, target_w_resize = y_sub_cropped.shape[1], y_sub_cropped.shape[2] 
    resize_layer_bicubic = ResizeWithBicubic(target_h_resize, target_w_resize).to(device)
    with torch.no_grad():
        bicubic = resize_layer_bicubic(Xc_sub_cropped[:, :, :, :1])  # Only the first channel, already cropped (coarse input)

    # Classical Subgrid resize
    target_h_resize, target_w_resize = y_sub.shape[1], y_sub.shape[2] #! We use dimensions BEFORE cropping so the subgrid algorithm is performed correctly
    resize_layer_subgrid = ResizeWithClassicalSubGrid(target_h_resize, target_w_resize).to(device)
    with torch.no_grad():
        classical_subgrid = resize_layer_subgrid(
            coarse_depth=Xc_sub[:, :, :, :1],   # Coarse depth map (no crop)
            fine_dem=Xt_sub[:, :, :, :1],       # Fine DEM (no crop)
            group_size_rows=grouping_parameter_for_subgrid_rows, 
            group_size_cols=grouping_parameter_for_subgrid_cols
        )
    classical_subgrid = classical_subgrid[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]

    # --------------------------------------------------------------
    # 4. STITCHING - Only if Patch-Based
    # --------------------------------------------------------------
    # Apply Stitching or Pass Through Directly
    n_samples = len(indices) if specific_indices is not None else n_samples
    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None: # In case it is Patch-Based
        # We are stitching patches that are ALREADY CROPPED AND PROCESSED
        pred    = stitch_tensor(pred, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        y_sub_cropped       = stitch_tensor(y_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        z_fine_sub_cropped  = stitch_tensor(z_fine_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        
        bicubic = stitch_tensor(bicubic, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        classical_subgrid = stitch_tensor(classical_subgrid, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        
        Xc_sub_cropped      = stitch_tensor(Xc_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        Xt_sub_cropped      = stitch_tensor(Xt_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)


    # Clip values if specified
    if clip_value_min is not None:
        pred = torch.clamp(pred, min=clip_value_min)
        bicubic = torch.clamp(bicubic, min=clip_value_min)
        classical_subgrid = torch.clamp(classical_subgrid, min=clip_value_min)
    if clip_value_max is not None:
        pred = torch.clamp(pred, max=clip_value_max)
        bicubic = torch.clamp(bicubic, max=clip_value_max)
        classical_subgrid = torch.clamp(classical_subgrid, max=clip_value_max)

    # # --- Per-Sample Volume Comparison Study (Skipping it) ---
    # sum_depth_coarse = torch.sum(Xc_sub, dim=(1, 2, 3))
    # sum_depth_subgrid = torch.sum(classical_subgrid, dim=(1, 2, 3))
    # depth_diff_per_sample = sum_depth_coarse * (cell_size_ratio **2) - sum_depth_subgrid
    # print("\n--- Depth Comparison (Coarse vs. Subgrid) per Sample ---")
    # for i in range(n_samples):
    #     vol_coarse = sum_depth_coarse[i].item() * (cell_size_ratio **2)
    #     vol_subgrid = sum_depth_subgrid[i].item()
    #     diff = depth_diff_per_sample[i].item()
    #     relative_error = (diff / vol_coarse) * 100 if vol_coarse > 1e-9 else float('inf')
    #     print(f"Sample {i+1}:")
    #     print(f"  ├─ GT Depth      : {vol_coarse:.4f}")
    #     print(f"  ├─ Subgrid Depth : {vol_subgrid:.4f}")
    #     print(f"  └─ Difference      : {diff:.4f} ({relative_error:.4f} %)")

    # avg_diff = depth_diff_per_sample.mean().item()
    # std_diff = depth_diff_per_sample.std().item()
    # avg_rel_error = (torch.abs(depth_diff_per_sample) / sum_depth_coarse).mean().item() * 100
    # print("\nStatistical Summary:")
    # print(f"  ├─ Mean depth difference: {avg_diff:.4f} (std: {std_diff:.4f})")
    # print(f"  └─ Mean absolute relative error: {avg_rel_error:.4f} %")

    pred_np = pred.cpu().numpy()
    bicubic_np = bicubic.cpu().numpy()
    classical_subgrid_np = classical_subgrid.cpu().numpy()
    coarse_cropped_np = Xc_sub_cropped.cpu().numpy()
    topo_cropped_np = Xt_sub_cropped.cpu().numpy()
    y_np = y_sub_cropped.cpu().numpy()
    z_fine_np = z_fine_sub_cropped.cpu().numpy()

    # If predicting wse instead of h, uncomment. This way we compute the error in h as h=wse-z_fine
    # pred_np = np.maximum(0.0, pred_np - z_fine_np)
    # bicubic_np = np.maximum(0.0, bicubic_np - z_fine_np)
    # y_np = np.maximum(0.0, y_np - z_fine_np)
    
    # Mean relative error over all pixels (dry & wet)
    rel_error_unet = np.mean(np.abs((y_np - pred_np) / (y_np + 1e-3))) * 100
    rel_error_bicubic = np.mean(np.abs((y_np - bicubic_np) / (y_np + 1e-3))) * 100
    rel_error_classical_subgrid = np.mean(np.abs((y_np - classical_subgrid_np) / (y_np + 1e-3))) * 100
    print(f"AVERAGE RELATIVE ERROR (denormalized MAE) OF ALL PIXELS (DRY & WET) OVER THE {n_samples} samples:")
    print(f"UNet:         : {rel_error_unet:.2f}%")
    print(f"Bicubic:     : {rel_error_bicubic:.2f}%")
    print(f"Classical Subgrid: {rel_error_classical_subgrid:.2f}%\n")

    # Mean relative error only over wet pixels (where h_true > threshold)
    mask = np.abs(y_np) > error_threshold
    rel_error_unet = np.mean(np.abs((y_np - pred_np)[mask] / (y_np[mask] + 1e-3))) * 100
    rel_error_bicubic = np.mean(np.abs((y_np - bicubic_np)[mask] / (y_np[mask] + 1e-3))) * 100
    rel_error_classical_subgrid = np.mean(np.abs((y_np - classical_subgrid_np)[mask] / (y_np[mask] + 1e-3))) * 100

    print(f"AVERAGE RELATIVE ERROR (denormalized MAE) OF ONLY THE WET PIXELS (IN REALITY) OVER THE {n_samples} samples:")
    print(f"UNet:         : {rel_error_unet:.2f}%")
    print(f"Bicubic:     : {rel_error_bicubic:.2f}%")
    print(f"Classical Subgrid: {rel_error_classical_subgrid:.2f}%")

    # For plotting
    err_abs_signed = y_np - pred_np
    err_abs_signed_bicubic = y_np - bicubic_np
    err_abs_signed_classical_subgrid = y_np - classical_subgrid_np
    err_rel_signed_np = ((y_np - pred_np) / (np.abs(y_np) + 1e-8)) * 100
    gt_binary = (np.abs(y_np) > error_threshold).astype(int)
    pred_binary = (np.abs(pred_np) > error_threshold).astype(int)
    diff_binary = pred_binary - gt_binary # 0 = Hit (TN/TP); 1 = FP; -1 = FN

    #! for the large figure with the n_samples rows showing all the columns

    output_dir = os.path.dirname(save_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")


    fig, axes = plt.subplots(n_samples, 8, figsize=(25, 3 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_samples):
        # --- 1. Define ALL the images to scale together ---

        # Ground Truth (for col 2)
        gt_img = y_np[i, :, :, 0]
        gt_masked = np.where(np.abs(gt_img) > error_threshold, gt_img, np.nan)

        # Bicubic Resize (for col 3)
        bicubic_img = bicubic_np[i, :, :, 0]
        bicubic_masked = np.where(np.abs(bicubic_img) > error_threshold, bicubic_img, np.nan)

        # Classical Subgrid (for col 4)
        classical_subgrid_img = classical_subgrid_np[i, :, :, 0]
        classical_subgrid_masked = np.where(np.abs(classical_subgrid_img) > error_threshold, classical_subgrid_img, np.nan)

        # UNet Prediction (for col 5)
        pred_np_im = pred_np[i, :, :, 0]
        pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im, np.nan)
        z_fine_img = z_fine_np[i, :, :, 0] # Defined in case you use it in the commented lines

        # --- 2. Compute the common limits for those 4 images ---
        images_to_scale = [gt_masked, bicubic_masked, classical_subgrid_masked, pred_np_masked]
        
        try:
            # We use nanmin/nanmax to ignore the NaNs
            vmin = np.nanmin([np.nanmin(img) for img in images_to_scale])
            vmax = np.nanmax([np.nanmax(img) for img in images_to_scale])
        except ValueError: # Happens if everything is NaN
            vmin = 0
            vmax = 1

        # --- 3. Plot all the columns ---

        # Col 0: Coarse Input (own scale) (!! USES COMMON LIMITS !!)
        coarse_img = coarse_cropped_np[i, :, :, 0]
        coarse_masked = np.where(np.abs(coarse_img) > error_threshold, coarse_img, np.nan)
        axes[i, 0].imshow(coarse_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f"Coarse Input Cropped {indices[i]}")
        
        # Col 1: Topographic (own scale)
        axes[i, 1].imshow(topo_cropped_np[i, :, :, 0], cmap=cmap)
        axes[i, 1].set_title("Topographic Input Cropped")
        
        # Col 2: Ground Truth (!! USES COMMON LIMITS !!)
        # gt_masked = np.where(np.abs(gt_img) > error_threshold, gt_img+z_fine_img, np.nan) #! to plot hZ
        axes[i, 2].imshow(gt_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 2].set_title("Ground Truth")

        # Col 3: Bicubic Resize (!! USES COMMON LIMITS !!)
        axes[i, 3].imshow(bicubic_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 3].set_title("Bicubic Resize")

        # Col 4: Classical Subgrid Resize (!! USES COMMON LIMITS !!)
        axes[i, 4].imshow(classical_subgrid_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 4].set_title("Classical Subgrid Resize")

        # Col 5: UNet Prediction (!! USES COMMON LIMITS !!)
        # pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im+z_fine_img, np.nan) #! to plot hZ
        axes[i, 5].imshow(pred_np_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 5].set_title("UNet Prediction")

        # --- Error Columns (own scales) ---

        # err_bicubic = err_abs_signed_bicubic[i, :, :, 0]
        # err_bicubic_masked = np.where(np.abs(err_bicubic) > error_threshold, err_bicubic, np.nan)
        # im_bicubic = axes[i, 6].imshow(err_bicubic_masked, cmap=cmap_reds)
        # axes[i, 6].set_title(f"Bicubic err abs signed (>{error_threshold})")

        # err_classical_subgrid = err_abs_signed_classical_subgrid[i, :, :, 0]
        # err_classical_subgrid_masked = np.where(np.abs(err_classical_subgrid) > error_threshold, err_classical_subgrid, np.nan)
        # im_classical_subgrid = axes[i, 7].imshow(err_classical_subgrid_masked, cmap=cmap_reds)
        # axes[i, 7].set_title(f"Classical Subgrid err abs signed (>{error_threshold})")
        
        diff_binary_img = diff_binary[i, :, :, 0]
        cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red']) # Value order: -1 (Blue), 0 (White), 1 (Red)       
        im_unet_binary = axes[i, 6].imshow(diff_binary_img, cmap=cmap_binary, vmin=-1, vmax=1)
        axes[i, 6].set_title(f"Bin Err: Blue=FN, Red=FP")

        err_unet = err_abs_signed[i, :, :, 0]
        err_unet_masked = np.where(np.abs(err_unet) > error_threshold, err_unet, np.nan)
        im_unet = axes[i, 7].imshow(err_unet_masked, cmap=cmap_reds)
        axes[i, 7].set_title(f"UNet Abs Err (>{error_threshold})")

        # err_rel_signed = err_rel_signed_np[i, :, :, 0]
        # err_rel_signed_masked = np.where(np.abs(gt_img) > error_threshold, err_rel_signed, np.nan)
        # im_rel = axes[i, 9].imshow(err_rel_signed_masked, cmap='seismic')
        # axes[i, 9].set_title(f"GT err rel signed (>{error_threshold})")

        for j in range(8):
            axes[i, j].axis("off")

    # plt.tight_layout()
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # output_path = os.path.splitext(save_path)[0] + f"_predictions.png"
    # plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    # print(f"Saved all predictions comparison to: {output_path}")
    # plt.close()

    # Individual maps
    for i in range(n_samples):
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(topo_cropped_np[i, :, :, 0], cmap='YlOrRd')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("DEM", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_DEM_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved individual DEM map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_DEM_{i+1}.txt"
        np.savetxt(txt_output_path, topo_cropped_np[i, :, :, 0], fmt="%.6f")
        print(f"Saved individual DEM array to: {txt_output_path}")

        # fig, ax = plt.subplots(figsize=(4, 4))
        # im = ax.imshow(topo_cropped_np[i, :, :, 1], cmap='autumn')
        # ax.axis('off')
        # cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # cbar.ax.set_ylabel("Slope", rotation=270, labelpad=15)
        # output_path = os.path.splitext(save_path)[0] + f"_slope_{i+1}.png"
        # plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        # plt.close()
        # print(f"Saved individual slope map to: {output_path}")

        # fig, ax = plt.subplots(figsize=(4, 4))
        # im = ax.imshow(topo_cropped_np[i, :, :, 2], cmap='YlOrRd')
        # ax.axis('off')
        # cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # cbar.ax.set_ylabel("Catchment area", rotation=270, labelpad=15)
        # output_path = os.path.splitext(save_path)[0] + f"_catch_area_{i+1}.png"
        # plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        # plt.close()
        # print(f"Saved individual catchment area map to: {output_path}")

        fig, ax = plt.subplots(figsize=(4, 4))
        err_img = err_abs_signed[i, :, :, 0]
        err_img_masked = np.where(np.abs(err_img) > error_threshold, err_img, np.nan)
        im = ax.imshow(err_img_masked, cmap=cmap_reds)
        ax.set_title(f"GT err abs signed (>{error_threshold}) — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Error Abs", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_abs_err_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved individual signed abs error map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_abs_err_{i+1}.txt"
        np.savetxt(txt_output_path, err_img, fmt="%.6f")
        print(f"Saved individual signed abs error array to: {txt_output_path}")

        fig, ax = plt.subplots(figsize=(4, 4))
        GT_img = y_np[i, :, :, 0]
        GT_img_masked = np.where(np.abs(GT_img) > error_threshold, GT_img, np.nan)
        im = ax.imshow(GT_img_masked, cmap='winter')
        ax.set_title(f"GT — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("GT", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_GT_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved GT map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_GT_{i+1}.txt"
        np.savetxt(txt_output_path, GT_img, fmt="%.6f")
        print(f"Saved individual GT array to: {txt_output_path}")
        #! for the hZ
        # fig, ax = plt.subplots(figsize=(4, 4))
        # im = ax.imshow(GT_img+z_fine_img, cmap='winter')
        # ax.set_title(f"GT h+z — S. {indices[i]}")
        # ax.axis('off')
        # cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # cbar.ax.set_ylabel("GT h+z", rotation=270, labelpad=15)
        # output_path = os.path.splitext(save_path)[0] + f"_GT_hZ_{i+1}.png"
        # plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        # plt.close()
        # print(f"Saved individual GT hZ map to: {output_path}")
        # txt_output_path = os.path.splitext(save_path)[0] + f"_GT_hZ_{i+1}.txt"
        # np.savetxt(txt_output_path, GT_img+z_fine_img, fmt="%.6f")
        # print(f"Saved individual GT hZ array to: {txt_output_path}")


        fig, ax = plt.subplots(figsize=(4, 4))
        diff_binary_img = diff_binary[i, :, :, 0]
        cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red']) # Value order: -1 (Blue), 0 (White), 1 (Red)  
        im = ax.imshow(diff_binary_img, cmap=cmap_binary, vmin=-1, vmax=1)
        ax.set_title(f"Bin Err: Blue=FN, Red=FP — S. {indices[i]}")
        ax.axis('off')
        output_path = os.path.splitext(save_path)[0] + f"_bin_err_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved Bin Err map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_bin_err_{i+1}.txt"
        np.savetxt(txt_output_path, diff_binary_img, fmt="%.6f")
        print(f"Saved individual Bin Err array to: {txt_output_path}")
        

        fig, ax = plt.subplots(figsize=(4, 4))
        X_coarse_img = coarse_cropped_np[i, :, :, 0]
        X_Coarse_img_masked = np.where(np.abs(X_coarse_img) > error_threshold, X_coarse_img, np.nan)
        im = ax.imshow(X_Coarse_img_masked, cmap='winter')
        ax.set_title(f"X_Coarse_cropped — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("X_Coarse_cropped", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_coarse_cropped_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved X_Coarse_cropped map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_coarse_cropped_{i+1}.txt"
        np.savetxt(txt_output_path, X_coarse_img, fmt="%.6f")
        print(f"Saved individual X_Coarse_cropped array to: {txt_output_path}")

        # fig, ax = plt.subplots(figsize=(4, 4))
        # err_rel_signed_img = err_rel_signed_np[i, :, :, 0]
        # err_rel_signed_masked = np.where(np.abs(GT_img) > error_threshold, err_rel_signed_img, np.nan)
        # im = ax.imshow(err_rel_signed_masked, cmap='seismic')
        # ax.set_title(f"GT err rel signed (>{error_threshold}) — S. {indices[i]}")
        # ax.axis('off')
        # cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # cbar.ax.set_ylabel("% Error Rel", rotation=270, labelpad=15)
        # output_path = os.path.splitext(save_path)[0] + f"_rel_err_{i+1}.png"
        # plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        # plt.close()
        # print(f"Saved individual signed relative error map to: {output_path}")
        # txt_output_path = os.path.splitext(save_path)[0] + f"_rel_err_{i+1}.txt"
        # np.savetxt(txt_output_path, err_rel_signed_masked, fmt="%.6f")
        # print(f"Saved individual signed relative error array to: {txt_output_path}")

        fig, ax = plt.subplots(figsize=(4, 4))
        pred_np_im = pred_np[i, :, :, 0]
        pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im, np.nan)
        im = ax.imshow(pred_np_masked, cmap='winter')
        ax.set_title(f"UNet Prediction — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Prediction", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_pred_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved UNet prediction map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_pred_{i+1}.txt"
        np.savetxt(txt_output_path, pred_np_im, fmt="%.6f")
        print(f"Saved individual UNet prediction array to: {txt_output_path}")
        # #! for the hZ
        # txt_output_path = os.path.splitext(save_path)[0] + f"_pred_hZ_{i+1}.txt"
        # np.savetxt(txt_output_path, pred_np_masked+z_fine_img, fmt="%.6f")
        # print(f"Saved individual UNet prediction hZ array to: {txt_output_path}")
        # #! for the hZ

    return pred_np

# def load_true_and_pred_as_numpy(predictions_root):
#     """
#     Loads and concatenates prediction and ground truth data from multiple batch files stored in rank-specific directories.
#     Args:
#         predictions_root (str): Path to the root directory containing rank_* subdirectories with prediction files.
#     Returns:
#         tuple:
#             - all_trues (np.ndarray): Flattened array of all ground truth values loaded from the batch files.
#             - all_preds (np.ndarray): Flattened array of all predicted values loaded from the batch files.
#     Note:
#         - The function searches for subdirectories matching 'rank_*' within the given root directory.
#         - Within each rank directory, it loads all files matching 'batch*.pt', expecting each to contain a dictionary with 'pred' and 'true' tensors.
#         - All predictions and ground truths are flattened and concatenated into large NumPy arrays.
#         - Useful for aggregating results from distributed or batched inference runs.
#     """

#     all_preds = []
#     all_trues = []

#     # Find all the rank_* folders
#     rank_dirs = sorted(glob.glob(os.path.join(predictions_root, "rank_*")))

#     for rank_dir in rank_dirs:
#         print(f"Loading predictions from {rank_dir}...")
#         pt_files = sorted(glob.glob(os.path.join(rank_dir, "batch*.pt")))

#         for f in pt_files:
#             data = torch.load(f, map_location="cpu")
#             all_preds.append(data["pred"].numpy().flatten())
#             all_trues.append(data["true"].numpy().flatten())

#     # Concatenate into giant arrays
#     all_preds = np.concatenate(all_preds)
#     all_trues = np.concatenate(all_trues)

#     print(f"Total loaded points: {all_preds.shape[0]}")
#     return all_trues, all_preds

def scatter_plot_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', savepath='scatter_plot_sim_vs_pred.png'):
    """
    Generates a plot comparing simulated and predicted points, ignoring NaNs.
    Args:
        sim_points (np.ndarray): Array of simulated values.
        pred_points (np.ndarray): Array of predicted values.
        variable (str): Name of the variable.
        units (str): Units.
        savepath (str): Save path.
    """

    # 1. Ensure they are numpy arrays and flatten them (1D)
    sim_points = np.array(sim_points).flatten()
    pred_points = np.array(pred_points).flatten()

    # 2. REPLACEMENT OF NaNs WITH ZERO
    # np.nan_to_num replaces nan with 0.0 (and also handles infinities if there are any)
    sim_points = np.nan_to_num(sim_points, nan=0.0)
    pred_points = np.nan_to_num(pred_points, nan=0.0)

    # 3. Safety check: If no data remains after cleaning, exit
    if len(sim_points) == 0:
        print("WARNING: The input arrays are empty.")
        return


    min_val = min(sim_points.min(), pred_points.min())
    max_val = max(sim_points.max(), pred_points.max())

    plt.figure(figsize=(8, 8))

    # Hexbin handles large amounts of data well
    hb = plt.hexbin(pred_points, sim_points, gridsize=200, cmap='viridis', mincnt=1, bins='log')
    
    plt.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--') 
    
    plt.xlabel(f'Predicted {variable} ({units})', fontsize=18)
    plt.ylabel(f'Simulated {variable} ({units})', fontsize=18)
    plt.grid(False)

    # Axis calculations (roundings)
    x_min = round(pred_points.min(), 1)
    x_max = round(pred_points.max(), 1)
    y_min = round(sim_points.min(), 1)
    y_max = round(sim_points.max(), 1)

    # Tick generation
    x_min_tick = int(np.floor(x_min))
    x_max_tick = int(np.ceil(x_max))
    if x_min_tick == x_max_tick:
        x_ticks = np.array([x_min_tick])
    else:
        x_ticks = np.linspace(x_min_tick, x_max_tick, num=5)
    
    x_ticks = np.unique(np.concatenate(([x_min_tick, x_max_tick], x_ticks))).astype(int)

    y_min_tick = int(np.floor(y_min))
    y_max_tick = int(np.ceil(y_max))
    if y_min_tick == y_max_tick:
        y_ticks = np.array([y_min_tick])
    else:
        y_ticks = np.linspace(y_min_tick, y_max_tick, num=5)
        
    y_ticks = np.unique(np.concatenate(([y_min_tick, y_max_tick], y_ticks))).astype(int)

    # Ensure the extremes
    x_ticks_full = np.unique(np.append(x_ticks, [x_min, x_max]))
    y_ticks_full = np.unique(np.append(y_ticks, [y_min, y_max]))
    
    plt.xticks(x_ticks_full, fontsize=18)
    plt.yticks(y_ticks_full, fontsize=18)

    # Statistics
    rho, _ = pearsonr(sim_points, pred_points)
    rmse = np.sqrt(np.mean((sim_points - pred_points) ** 2))

    # Statistics text
    plt.text(
        x_min + 0.05 * (x_max - x_min),
        y_max - 0.05 * (y_max - y_min),
        f'$\\rho$ = {rho:.3f}\nRMSE = {rmse:.3f}',
        fontsize=18,
        verticalalignment='top',
        horizontalalignment='left'
    )

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)

    # Color bar
    ax = plt.gca()
    cb_ax = inset_axes(ax, width="4%", height="20%", loc='lower right', borderpad=4)
    cbar = plt.colorbar(hb, cax=cb_ax)
    cbar.ax.set_title('Density', fontsize=12, fontweight='bold', pad=10)
    cbar.ax.text(-0.9, 0, 'Low', va='bottom', ha='right', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.text(-0.9, 1, 'High', va='top', ha='right', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.tick_params(labelsize=8) 
    # cbar.formatter.set_powerlimits((0, 0)) # If we want to format the numbers (e.g. scientific notation or integers)
    # cbar.update_ticks()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300, bbox_inches='tight')
    print(f"Plot saved at: {savepath}")
    plt.close()

def histogram_errors_plot_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', savepath='histogram_errors_plot_sim_vs_pred.png'):
    """
    Generates two error histograms (Sim - Pred): one linear and one logarithmic.
    """

    # 1. DATA OPTIMIZATION (Ravel + isfinite)
    sim_points = np.ravel(sim_points)
    pred_points = np.ravel(pred_points)

    # REPLACEMENT OF NaNs WITH ZERO
    # np.nan_to_num replaces nan with 0.0 (and also handles infinities if there are any)
    sim_points = np.nan_to_num(sim_points, nan=0.0)
    pred_points = np.nan_to_num(pred_points, nan=0.0)

    if len(sim_points) == 0:
        print("WARNING: There are no valid points to plot.")
        return

    # 2. STATISTICS COMPUTATION (Only once)
    errors = sim_points - pred_points
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    rmse = np.sqrt(np.mean(np.square(errors)))

    # We compute the maximum absolute deviation to create a symmetric range. If the error is exactly 0, we give a small margin to avoid a plotting error
    max_abs_err = np.max(np.abs(errors))
    if max_abs_err == 0: 
        max_abs_err = 1.0

    # We define the bin edges manually.
    # We use 51 bins (ODD) so that there is an exact central bar.
    # linspace asks for the number of edges, so we request 52 edges to obtain 51 bars.
    bins_edges = np.linspace(-max_abs_err, max_abs_err, 52)

    # We prepare the statistics text
    textstr = '\n'.join((
        f'RMSE = {rmse:.3f}',
        f'Mean = {mean_error:.3f}',
        f'Std  = {std_error:.3f}',
        f'N    = {len(errors)}'))
    
    # We prepare the file names
    # Separates 'folder/file' from '.png'
    base_name, ext = os.path.splitext(savepath)
    
    # List of configurations: (Is_Logarithmic, Output_Path)
    configs = [
        (False, savepath),
        (True, f"{base_name}_logscale{ext}")
    ]

    # 3. PLOTTING LOOP (Generates the 2 plots)
    for is_log, current_savepath in configs:
        
        plt.figure(figsize=(10, 6))
        
        # plt.hist has a native 'log' parameter that handles the bars better than changing the axis afterwards
        plt.hist(errors, bins=bins_edges, color='skyblue', edgecolor='black', alpha=0.7, zorder=3, log=is_log)
        
        # Reference lines
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error', zorder=4)
        plt.axvline(x=mean_error, color='green', linestyle=':', linewidth=2, label='Mean Error', zorder=4)

        # Labels and Titles
        scale_label = " (Log Scale)" if is_log else ""
        plt.xlabel(f'Error ({variable} in {units}) [Sim - Pred]', fontsize=14)
        plt.ylabel(f'Frequency{scale_label}', fontsize=14)
        # plt.title(f'Error Distribution: {variable}{scale_label}', fontsize=14)
        
        # Ticks
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        
        # Grid (the minor grid helps a lot in log scale)
        if is_log:
            plt.grid(True, which="both", ls="-", alpha=0.2, zorder=0)
        else:
            plt.grid(axis='y', alpha=0.5, linestyle='--', zorder=0)

        plt.legend(fontsize=12)

        # Text box (Stats)
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax = plt.gca()
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', horizontalalignment='right', bbox=props)

        # Saving
        os.makedirs(os.path.dirname(current_savepath), exist_ok=True)
        plt.savefig(current_savepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Plot saved: {current_savepath}")

def confusion_matrix_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', limits=[0.0, 0.1, 0.5, 1.0], savepath='confusion_matrix_sim_vs_pred.png'):
    """
    Generates a visual confusion matrix between simulated and predicted values, showing the relative frequency of matches within defined ranges.
    Args:
        sim_points (np.ndarray): Array of simulated values.
        pred_points (np.ndarray): Array of predicted values.
        variable (str, optional): Name of the variable to show on the axes. Defaults to 'depth'.
        units (str, optional): Units of the variable. Defaults to 'm'.
        limits (list, optional): Limits for the ranges of the confusion matrix. Defaults to [0.0, 0.1, 0.5, 1.0].
        savepath (str, optional): Path where the generated image will be saved. Defaults to 'confusion_matrix_sim_vs_pred.png'.
    The plot includes:
        - Normalized confusion matrix (relative frequency).
        - Range labels on the axes.
        - Numeric frequency in each cell, with adaptive color for legibility.
        - Adjusted ticks and layout optimized for presentation.
    """
    extended_limits = limits + [max(sim_points.max(), pred_points.max()) + 1]
    bins = len(extended_limits) - 1

    conf_matrix, x_edges, y_edges = np.histogram2d(sim_points, pred_points, bins=[extended_limits, extended_limits])
    conf_matrix_freq = conf_matrix / conf_matrix.sum()

    plt.figure(figsize=(8, 8))

    # Create a custom colormap that guarantees white for 0
    colors = ['white', '#deebf7', '#9ecae1', '#3182bd', '#08519c']
    n_bins = 256
    cmap = mcolors.LinearSegmentedColormap.from_list('custom_blues', colors, N=n_bins)
    
    # Ensure exactly 0 maps to white
    norm = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=conf_matrix_freq.max())

    
    # Invert the y axis so that the smaller values are at the top
    plt.imshow(conf_matrix_freq, interpolation='nearest', cmap=cmap, origin='upper', norm=norm)

    plt.xlabel(f'Predicted {variable} ({units})', fontsize=18)
    plt.ylabel(f'Simulated {variable} ({units})', fontsize=18)
    plt.xticks(np.arange(bins) - 0.5, labels=[f'{extended_limits[i]:.2f}' for i in range(bins)], rotation=45, fontsize=18)
    plt.yticks(np.arange(bins) - 0.5, labels=[f'{extended_limits[i]:.2f}' for i in range(bins)], fontsize=18)

    for i in range(bins):
        for j in range(bins):
            freq = conf_matrix_freq[i, j]
            rgba = cmap(norm(freq))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = 'black' if luminance > 0.7 else 'white'
            plt.text(j, i, f'{freq:.3f}', ha='center', va='center', color=text_color, fontsize=18)

    plt.tight_layout()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300)
    plt.close()

def plot_wet_area_vs_time(wet_areas_sim: np.ndarray, wet_areas_pred: np.ndarray, 
                    wet_areas_int: np.ndarray, times: np.ndarray, variable='Depth', units='m',
                    limits=[0.1, 0.5, 1.0], savepath='wet_area_vs_time.png'):
    """
    Generates a comparative plot of flooded area vs time for three datasets
    (simulated, predicted and interpolated) over different depth ranges.
    """
    
    n_ranges = len(limits)
    datasets = [wet_areas_sim, wet_areas_pred, wet_areas_int]
    dataset_names = ['Sim', 'Pred', 'Int']
    
    for i, dataset in enumerate(datasets):
        if dataset.shape[0] != n_ranges:
            raise ValueError(f"{dataset_names[i]} must have {n_ranges} rows (ranges), but has {dataset.shape[0]}")
        if len(times) != dataset.shape[1]:
            raise ValueError(f"times must have {dataset.shape[1]} elements for {dataset_names[i]}, but has {len(times)}")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#77E5E9", "#391BE0", "#030207", "#A51392", "#460246"]
    colors = colors[:n_ranges]
    
    depth_labels = []
    for i in range(n_ranges):
        if i == n_ranges - 1:
            depth_labels.append(f'> {limits[-1]} {units}')
        else:
            depth_labels.append(f'{limits[i]} - {limits[i+1]} {units}')
    
    methodologies = [
        ('Sim.', wet_areas_sim, '-', 2.0),
        ('Pred.', wet_areas_pred, '--', 2.0),
        ('Int.', wet_areas_int, ':', 2.0)
    ]
    
    for method_name, data, line_style, line_width in methodologies:
        for i in range(n_ranges):
            ax.plot(times, data[i], 
                    color=colors[i],
                    linestyle=line_style,
                    linewidth=line_width,
                    alpha=0.9)
    
    legend_elements = []
    
    legend_elements.append(
        Rectangle((0, 0), 1, 1, fc="none", ec="none", alpha=0, label=f'{variable} ({units})')
    )
    for i in range(n_ranges):
        legend_elements.append(
            Line2D([0], [0], color=colors[i], linestyle='-', 
                  linewidth=3, label=depth_labels[i])
        )
    legend_elements.append(
        Rectangle((5, 0), 1, 1, fc="none", ec="none", alpha=0, label=f'')
    )
    for method_name, _, line_style, line_width in methodologies:
        legend_elements.append(
            Line2D([0], [0], color='black', linestyle=line_style, 
                  linewidth=line_width, label=method_name)
        )

    ax.legend(handles=legend_elements, 
             loc='upper left',
             frameon=True, 
             fancybox=True, 
             shadow=True,
             ncol=2,
             bbox_to_anchor=(0.02, 0.98),
             fontsize=14)

    ax.set_xlabel('Time (h)', fontsize=14)
    ax.set_ylabel('Area (km²)', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(0, max(times))
    max_value = max(np.max(wet_areas_sim), np.max(wet_areas_pred), np.max(wet_areas_int))
    ax.set_ylim(0, max_value * 1.15)
    xticks = np.arange(0, int(times[-1]) + 1)
    if len(xticks) > 10:
        step = max(1, int(np.ceil(len(xticks) / 9)))
        xticks = np.unique(np.concatenate(([0, int(times[-1])], xticks[::step])))
    else:
        xticks = np.unique(np.concatenate(([0, int(times[-1])], xticks)))
    ax.set_xticks(xticks)
    ax.tick_params(axis='both', which='major', labelsize=14)
    plt.tight_layout()

    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Comparative plot saved at: {savepath}")
    
def calculate_wet_area(image, cellsize, limits=[0.1, 0.5, 1.0]):
    """
    Calculates the wet area for different depth/velocity ranges in an image.

    Arguments
    ----------
    image : np.ndarray
        2D array with depth/velocity values (H rows × W columns)
    cellsize : float
        Size of each cell/pixel in meters (to compute the real area)
    limits : list, optional
        Depth/velocity limits to classify the areas, by default [0.1, 0.5, 1.0]

    Returns
    -------
    np.ndarray
        1D array with the wet areas for each depth/velocity range.
        Shape: (len(limits),) where each element corresponds to the area in km²
    """

    # Validate that the image is 2D
    if image.ndim != 2:
        raise ValueError("The image must be a 2D array")

    # Validate that cellsize is positive
    if cellsize <= 0:
        raise ValueError("cellsize must be a positive value")
    
    n_ranges = len(limits)
    areas = np.zeros(n_ranges)
    
    # Compute the area of each cell in km²
    cell_area_km2 = (cellsize * cellsize) / 1_000_000  # m² to km²
    
    # Count cells for each depth/velocity range
    for i in range(n_ranges):
        if i == n_ranges - 1:
            # Last range (special): greater than the last limit
            mask = (image >= limits[i])
        else:
            # Remaining initial or intermediate ranges: between limits[i] and limits[i+1]
            mask = (image >= limits[i]) & (image < limits[i+1])

        # Count the number of cells in this range and compute the total area
        num_cells = np.sum(mask)
        areas[i] = num_cells * cell_area_km2
    
    return areas

def plot_metrics(ruta_pkl, metricas, savepath='metrics_evolution.png'):
    """
    Generates a plot of the evolution of metrics (for example, training and validation loss) over the epochs.
    Args:
        ruta_pkl (str): Path to the .pkl file containing the per-epoch metrics.
        metricas (list): List of metric names to plot.
        savepath (str, optional): Path where the generated image will be saved.
    The plot includes:
        - Curves of the selected metrics.
        - Custom labels and logarithmic scale on the Y axis.
        - Legend and format optimized for presentation.
    """
    with open(ruta_pkl, 'rb') as f:
        contenido = pickle.load(f)

    if isinstance(contenido, dict):
        keys = list(contenido.keys())
        num_epochs = len(contenido[keys[0]])
        epochs = list(range(1, num_epochs + 1))
    elif isinstance(contenido, list) and len(contenido) > 0 and isinstance(contenido[0], dict):
        keys = list(contenido[0].keys())
        num_epochs = len(contenido)
        epochs = list(range(1, num_epochs + 1))
    else:
        print("Unsupported pkl file format.")
        return

    plt.figure()
    label_map = {
        'val_loss': 'Validation loss',
        'val_loss_sync': 'Validation loss',
        'loss_sync': 'Training loss',
        'loss': 'Training loss'
    }

    for metrica in metricas:
        if metrica not in keys:
            print(f"Metric '{metrica}' not found in the data.")
            continue

        if isinstance(contenido, dict):
            valores = contenido[metrica]
        else:
            valores = [d.get(metrica, None) for d in contenido]

        label = label_map.get(metrica, metrica)
        plt.plot(epochs, valores, label=label, linewidth=3)

    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Metrics', fontsize=18)
    plt.yscale('log')
    plt.grid(True)
    plt.legend(fontsize=18)
    plt.tick_params(axis='both', which='major', labelsize=18)
    plt.gcf().set_size_inches(12, 6)  # Increases the width of the image
    plt.tight_layout()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, bbox_inches='tight')
    plt.close()
    print(f"Metrics plot saved at {savepath}")

def calculate_rain_x_time_x_surface_in_runoff_map(path_runoff_map, path_hyetographs, cellsize_in_m):
    # Read the runoff map and count occurrences of each integer
    runoff_map = np.loadtxt(path_runoff_map, dtype=int)
    max_label = runoff_map.max()
    counts = np.bincount(runoff_map.flatten(), minlength=max_label + 1)

    # Read the hyetographs, skipping the first row (header with %)
    with open(path_hyetographs, 'r') as f:
        lines = f.readlines()
    data = [line.strip() for line in lines if not line.strip().startswith('%')]
    hyeto_data = np.genfromtxt(data, delimiter=',')
    if hyeto_data.ndim == 1:
        hyeto_data = hyeto_data[np.newaxis, :]
    times = hyeto_data[:, 0]
    hyetographs = hyeto_data[:, 1:]

    # Compute the integral under each hyetograph (compatible with NumPy 1.x and 2.x)
    _trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    integrals = _trapz_fn(hyetographs, x=times, axis=0)

    assert len(counts) == hyetographs.shape[1], f"counts ({len(counts)}) and hyetographs ({hyetographs.shape[1]}) must have the same length"

    print("Counts:", counts)
    print("Integrals:", integrals)
    product = [counts[i]*integrals[i]*cellsize_in_m*cellsize_in_m for i in range(len(counts))]
    print("Product of rain*time*surface for each zone:", product)
    print("Sum of all zones (mm*m²):", sum(product))

def create_constant_rainfall_hyetographs(rain_intensities, duration, output_filepath):
    """
    Generates a plot of constant-rainfall hyetographs for several intensities.

    Parameters
    ----------
    rain_intensities : list of float
        List with the rainfall intensities (mm/h).
    duration : float
        Duration of the rainfall event in hours.
    output_filepath : str
        Path where the image will be saved (.png, .jpg, etc. format).
    """
    plt.figure(figsize=(10,7))

    time = list(range(duration+1))  # Time in hours

    # Automatic colors
    for intensity in rain_intensities:
        plt.plot(time, [intensity]*len(time), label=f"{intensity} mm/h", linewidth=3)
    
    plt.xlabel("Time (h)", fontsize=14)
    plt.ylabel("Rain intensity (mm/h)", fontsize=14)
    plt.title("Constant Rainfall Hyetographs", fontsize=16)
    plt.legend(title="Intensity", loc="upper right", fontsize=14, title_fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # Save and close
    plt.savefig(output_filepath, dpi=300)
    plt.close()
    print(f"Plot saved at {output_filepath}")

def process_logs_outputs_into_files(folder_paths, save_path, number_of_runs_to_write_per_parameter=50):
    """
    Parses .o files, extracts metrics and saves the results, limiting the number of rows
    per parameter combination and computing the statistics over those same data.
    """
    os.makedirs(save_path, exist_ok=True)
    # --- Headers and Result Lists (unchanged) ---
    header_common = [
        "global_loss", "global_mse", "global_mae", "global_masked_mse", "global_masked_mae",
        "global_vol_error", "global_far", "global_hit", "global_csi",
        "real_loss", "real_mse", "real_mae", "real_masked_mse", "real_masked_mae",
        "real_vol_error", "real_far", "real_hit", "real_csi"
    ]
    header_MAEMassWetDry = ["name", "lambda", "beta"] + header_common
    header_MAESoftcsi = ["name", "alpha"] + header_common
    # ... (the rest of the headers and result lists)
    header_MSESoftcsi = ["name", "alpha"] + header_common
    header_MAEWetSoftcsi = ["name", "alpha"] + header_common
    header_MAEMSE = ["name", "omega"] + header_common
    header_failed_run = ["name", "FailReason"]
    results_mae_mass_wetdry, results_mae_softcsi, results_mse_softcsi, results_mae_wet_softcsi, results_mae_mse, results_failed_run = [], [], [], [], [], []

    # --- File Search and Processing (unchanged) ---
    # (All the logic for searching, filtering by job, and parsing each file is identical)
    def natural_sort_key(s): return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', os.path.basename(s))]
    files = []
    for folder in folder_paths:
        files.extend(sorted(glob.glob(os.path.join(folder, "Models*.o")), key=natural_sort_key))
    best_by_conf = {}
    for fp in files:
        name = os.path.basename(fp).strip()
        m = re.match(r"(.+)-(\d+)\.o$", name)
        if m:
            conf, job = m.group(1), int(m.group(2))
            prev = best_by_conf.get(conf)
            if (prev is None) or (job > prev[0]): best_by_conf[conf] = (job, fp)
        else: best_by_conf[name] = (-1, fp)
    files = sorted([v[1] for v in best_by_conf.values()], key=natural_sort_key)
    for file in files:
        file_name = os.path.basename(file)
        with open(file, "r", encoding="utf-8", errors="ignore") as f: content = f.read()
        which_loss = re.search(r"WHICH_LOSS:\s*(\S+)", content)
        alpha_csi_mae = re.search(r"ALPHA_CSI:\s*([0-9.eE+-]+)", content)
        beta = re.search(r"BETA_MASS:\s*([0-9.eE+-]+)", content)
        lambd = re.search(r"LAMBDA_DRY:\s*([0-9.eE+-]+)", content)
        alpha_csi_mse = re.search(r"ALPHA_CSI_MSE:\s*([0-9.eE+-]+)", content)
        alpha_csi_wet_mae = re.search(r"ALPHA_CSI_WETMAE:\s*([0-9.eE+-]+)", content)
        omega = re.search(r"OMEGA_MSE:\s*([0-9.eE+-]+)", content)
        which_loss = which_loss.group(1) if which_loss else ""
        alpha_csi_mae = float(alpha_csi_mae.group(1)) if alpha_csi_mae else float('nan')
        beta = float(beta.group(1)) if beta else float('nan')
        lambd = float(lambd.group(1)) if lambd else float('nan')
        alpha_csi_mse = float(alpha_csi_mse.group(1)) if alpha_csi_mse else float('nan')
        alpha_csi_wet_mae = float(alpha_csi_wet_mae.group(1)) if alpha_csi_wet_mae else float('nan')
        omega = float(omega.group(1)) if omega else float('nan')
        def extract_metrics(block):
            def get(pattern):
                m = re.search(pattern, block)
                return float(m.group(1)) if m else float('nan')
            return [get(p) for p in [r"Loss:\s*([0-9.eE+-]+)", r"MSE:\s*([0-9.eE+-]+)", r"MAE:\s*([0-9.eE+-]+)", r"Masked MSE:\s*([0-9.eE+-]+)", r"Masked MAE:\s*([0-9.eE+-]+)", r"Volume Rel Error.*\(%\):\s*([0-9.eE+-]+)", r"FAR=([0-9.eE+-]+)%", r"HIT=([0-9.eE+-]+)%", r"CSI=([0-9.eE+-]+)%"]]
        global_block = re.search(r"=== Global Test Results ===(.*?)={5,}", content, re.DOTALL)
        real_block = re.search(r"=== Real Case Results ===(.*?)={5,}", content, re.DOTALL)
        global_metrics = extract_metrics(global_block.group(1)) if global_block else [float('nan')]*9
        real_metrics = extract_metrics(real_block.group(1)) if real_block else [float('nan')]*9
        if which_loss == "MAEMassConservationAndWetDryLoss": results_mae_mass_wetdry.append([file_name, lambd, beta] + global_metrics + real_metrics)
        elif which_loss == "MAESoftCSILoss": results_mae_softcsi.append([file_name, alpha_csi_mae] + global_metrics + real_metrics)
        elif which_loss == "MSESoftCSILoss": results_mse_softcsi.append([file_name, alpha_csi_mse] + global_metrics + real_metrics)
        elif which_loss == "WetMAEWithSoftCSILoss": results_mae_wet_softcsi.append([file_name, alpha_csi_wet_mae] + global_metrics + real_metrics)
        elif which_loss == "MAEMSELoss": results_mae_mse.append([file_name, omega] + global_metrics + real_metrics)
        else: results_failed_run.append([file_name, "WHICH_LOSS missing or invalid"])

    # --- File Formatting and Saving ---
    output_configs = [
        (results_mae_mass_wetdry, os.path.join(save_path, "MAEMassConservationAndWetDryLoss.txt"), os.path.join(save_path, "MAEMassConservationAndWetDryLoss_Averages.txt"), header_MAEMassWetDry),
        (results_mae_softcsi, os.path.join(save_path, "MAESoftCSILoss.txt"), os.path.join(save_path, "MAESoftCSILoss_Averages.txt"), header_MAESoftcsi),
        (results_mse_softcsi, os.path.join(save_path, "MSESoftCSILoss.txt"), os.path.join(save_path, "MSESoftCSILoss_Averages.txt"), header_MSESoftcsi),
        (results_mae_wet_softcsi, os.path.join(save_path, "WetMAEWithSoftCSILoss.txt"), os.path.join(save_path, "WetMAEWithSoftCSILoss_Averages.txt"), header_MAEWetSoftcsi),
        (results_mae_mse, os.path.join(save_path, "MAEMSELoss.txt"), os.path.join(save_path, "MAEMSELoss_Averages.txt"), header_MAEMSE),
    ]
    def format_row(row, header, length_flag=35):
        row_filled = list(zip_longest(row, header, fillvalue="NaN"))
        return "".join(str("NaN" if isinstance(x[0], float) and np.isnan(x[0]) else x[0]).ljust(length_flag)[:length_flag] for x in row_filled)
    def format_header(header, length_flag=35):
        return "".join(str(h).ljust(length_flag)[:length_flag] for h in header)
    
    # --- Identification and Extraction of Failed Runs (unchanged) ---
    # (The code to identify and save the FailedRuns is identical)
    with open(os.path.join(save_path, "FailedRuns.txt"), "w") as f: f.write(format_header(header_failed_run) + "\n")
    if results_failed_run:
        with open(os.path.join(save_path, "FailedRuns.txt"), "a") as f:
            for row in results_failed_run: f.write(format_row(row, header_failed_run) + "\n")
    for filtered_results, path, _, header in output_configs:
        metric_indices_range = range(header.index("global_loss"), header.index("real_csi") + 1)
        for row in filtered_results[:]:
            row_floats = [float(x) if str(x).replace('.', '', 1).isdigit() else np.nan for x in row]
            metrics_values = [row_floats[i] for i in metric_indices_range]
            if any(np.isnan(v) or v <= 0 for v in metrics_values):
                reasons = [f"{header[i]} is invalid" for i, v in enumerate(row_floats) if i in metric_indices_range and (np.isnan(v) or v <= 0)]
                with open(os.path.join(save_path, "FailedRuns.txt"), "a") as f: f.write(format_row([row[0], "; ".join(reasons)], header_failed_run) + "\n")
                filtered_results.remove(row)
    runs_malas_reentrenar, runs_malas_inferencia = [], []
    with open(os.path.join(save_path, "FailedRuns.txt"), "r") as f: lines = f.readlines()[1:]
    for line in lines:
        if not line.strip(): continue
        name, reason = line.strip().split()[0], " ".join(line.strip().split()[1:])
        match = re.match(r".*_(\d+)_(\d+)_(\d+)-.*", name)
        if match:
            model, n_config, n_try = map(int, match.groups())
            if "WHICH_LOSS" in reason or "GLOBAL" in reason: runs_malas_reentrenar.append((model, n_config, n_try))
            else: runs_malas_inferencia.append((model, n_config, n_try))
    with open(os.path.join(save_path, "FailedRuns_Retrain.txt"), "w") as f: f.write("% model n_config n_try\n"); [f.write(f"{r[0]} {r[1]} {r[2]}\n") for r in runs_malas_reentrenar]
    with open(os.path.join(save_path, "FailedRuns_Inference.txt"), "w") as f: f.write("% model n_config n_try\n"); [f.write(f"{r[0]} {r[1]} {r[2]}\n") for r in runs_malas_inferencia]

    # ============================================================
    # MODIFIED: Writing and computing means over the limited data
    # ============================================================
    for filtered_results, path, avg_path, header in output_configs:
        if not filtered_results:
            print(f"\nNo valid results for {os.path.basename(path)}")
            continue

        param_cols = [h for h in header if h not in ["name"] + header_common]
        param_indices = [header.index(h) for h in param_cols]
        metric_cols = [h for h in header if h in header_common]
        metric_indices = [header.index(h) for h in metric_cols]
        
        # 1. Group all the valid results by parameters
        all_grouped_by_params = {}
        for row in filtered_results:
            params_key = tuple(row[i] for i in param_indices)
            all_grouped_by_params.setdefault(params_key, []).append(row)
        
        # 2. Create the final list of results to write (with the limit)
        results_to_write = []
        print(f"\n📝 Summary for {os.path.basename(path)}:")
        for params, rows in all_grouped_by_params.items():
            num_found = len(rows)
            print(f"  - For parameters {params}: Found {num_found} valid runs.", end="")

            if num_found < number_of_runs_to_write_per_parameter:
                print(f" (Warning: fewer than the {number_of_runs_to_write_per_parameter} requested)")
            else:
                print()
            
            # Apply the limit to the rows that will be written
            results_to_write.extend(rows[:number_of_runs_to_write_per_parameter])

        # 3. Save the results file with the limited rows
        with open(path, "w") as f:
            f.write(format_header(header) + "\n")
            for row in results_to_write:
                f.write(format_row(row, header) + "\n")
        print(f"-> Results (max. {number_of_runs_to_write_per_parameter} per config) saved in {path}.")

        # 4. MODIFIED: Group again, but now only the 'results_to_write'
        avg_groups = {}
        for row in results_to_write:
            params_key = tuple(row[i] for i in param_indices)
            metrics_vals = [float(row[i]) if str(row[i]) not in ["nan", "NaN", "None"] else np.nan for i in metric_indices]
            avg_groups.setdefault(params_key, []).append(metrics_vals)

        # 5. Compute and save the averages over the limited groups
        avg_rows = []
        for params, metrics_list in avg_groups.items():
            arr = np.array(metrics_list, dtype=float)
            means = np.nanmean(arr, axis=0)
            stds = np.nanstd(arr, axis=0)
            
            avg_row = list(params)
            for m, s in zip(means, stds):
                avg_row += [m, s]
            avg_rows.append(avg_row)

        header_avg = param_cols
        for m in metric_cols:
            header_avg += [f"{m}_mean", f"{m}_std"]
        
        with open(avg_path, "w") as f:
            f.write(format_header(header_avg) + "\n")
            for row in avg_rows:
                f.write(format_row(row, header_avg) + "\n")
        print(f"-> Means and standard deviations (over the written runs) saved in {avg_path}.")

    return runs_malas_reentrenar, runs_malas_inferencia

def plot_output_results_and_detect_outliers_from_files(
    file_paths, 
    save_paths, 
    which_metrics_to_check, 
    delete_outliers=False, 
    path_of_outliers=None,
    N_big=10,  # <-- New argument
    N_low=10   # <-- New argument
):
    """
    Reads result files, detects outliers (IQR) and extreme values (N largest/smallest),
    optionally deletes them, and generates plots.

    - Detects outliers using the IQR method for each group of repetitions.
    - Detects the N_big largest and N_low smallest values for each group.
    - If delete_outliers is True, deletes the associated .o, .e, etc. files (only from IQR outliers).
    - Generates plots for 1 or 2 parameters.

    Parameters
    ----------
    file_paths : list of str
        Paths to the .txt files with results.
    save_paths : list of str
        Paths where the generated plots will be saved.
    which_metrics_to_check : list of str
        Names of the columns (metrics) in which outliers/extremes will be searched.
    delete_outliers : bool, optional
        If True, the files of the detected (IQR) outliers will be deleted.
    path_of_outliers : str, optional
        Path to the directory containing the log files (.o, .e) to delete.
        It is mandatory if delete_outliers is True.
    N_big : int, optional
        Number of largest values to report per group.
    N_low : int, optional
        Number of smallest values to report per group.

    Returns
    -------
    dict
        A dictionary with the results of the analysis:
        { file_path: { metric: {'iqr': [], 'big': [], 'low': []} } }
    """
    if len(file_paths) != len(save_paths):
        raise ValueError("file_paths and save_paths must have the same length")

    if delete_outliers and (not path_of_outliers or not os.path.isdir(path_of_outliers)):
        raise ValueError("If 'delete_outliers' is True, a valid 'path_of_outliers' must be provided.")

    # The returned dictionary will now contain 'iqr', 'big', and 'low' per metric
    all_analysis_results = {} 

    metrics_full_list = [
        "global_loss", "global_mse", "global_mae", "global_masked_mse", "global_masked_mae",
        "global_vol_error", "global_far", "global_hit", "global_csi",
        "real_loss", "real_mse", "real_mae", "real_masked_mse", "real_masked_mae",
        "real_vol_error", "real_far", "real_hit", "real_csi"
    ]
    metrics_to_plot = [
        "global_mae", "global_masked_mae", "global_vol_error", "global_far", "global_hit", "global_csi",
        "real_mae", "real_masked_mae", "real_vol_error", "real_far", "real_hit", "real_csi"
    ]

    for file_path, save_path in zip(file_paths, save_paths):
        # --- Data Reading and Parsing (unchanged) ---
        if not os.path.isfile(file_path): continue
        with open(file_path, "r") as f: lines = f.readlines()
        if len(lines) < 2: continue
        header = lines[0].strip().split()
        all_data = np.array([line.strip().split() for line in lines[1:] if line.strip()], ndmin=2)
        names = np.array([line.strip().split()[0] for line in lines[1:] if line.strip()])
        parameters_to_study = [col for col in header if col not in metrics_full_list and col != "name"]
        if not parameters_to_study: continue
        
        param_idx = [header.index(p) for p in parameters_to_study]
        params = np.array([[float(row[i]) for i in param_idx] for row in all_data])

        # --- Outlier and Extreme Detection PER GROUP ---
        analysis_for_file = {}
        if len(parameters_to_study) == 1:
            param_values = params[:, 0]
            unique_vals = np.unique(param_values)
            param_name = parameters_to_study[0]
            
            for metric_to_check in which_metrics_to_check:
                if metric_to_check not in header: continue
                metric_idx_check = header.index(metric_to_check)
                metric_data_full_col = all_data[:, metric_idx_check].astype(float)
                
                # Lists to store the formatted strings
                outlier_names_for_metric = []
                big_values_for_metric = []
                low_values_for_metric = []

                for val in unique_vals:
                    group_mask = (param_values == val)
                    metric_vals_group = metric_data_full_col[group_mask]
                    names_group = names[group_mask]
                    if metric_vals_group.size == 0: continue

                    # 1. Outlier Detection (IQR)
                    if len(metric_vals_group) >= 4:
                        q1, q3 = np.percentile(metric_vals_group, [25, 75])
                        iqr = q3 - q1
                        if iqr > 0: # Only if iqr is not 0
                            lower_bound, upper_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                            outlier_mask_group = (metric_vals_group < lower_bound) | (metric_vals_group > upper_bound)
                            outlier_names = names_group[outlier_mask_group]
                            if outlier_names.size > 0:
                                for name in outlier_names:
                                    outlier_names_for_metric.append(f"{name} (at {param_name}={val})")
                    
                    # 2. Detection of N_low and N_big
                    sorted_indices = np.argsort(metric_vals_group)

                    # N_low smallest
                    actual_N_low = min(N_low, len(sorted_indices))
                    low_indices = sorted_indices[:actual_N_low]
                    for idx in low_indices:
                        name = names_group[idx]
                        value = metric_vals_group[idx]
                        low_values_for_metric.append(f"{name} (value: {value:.4e}) (at {param_name}={val})")
                        
                    # N_big largest (we invert the indices)
                    actual_N_big = min(N_big, len(sorted_indices))
                    big_indices = sorted_indices[-actual_N_big:][::-1] # We take the last N and invert them
                    for idx in big_indices:
                        name = names_group[idx]
                        value = metric_vals_group[idx]
                        big_values_for_metric.append(f"{name} (value: {value:.4e}) (at {param_name}={val})")

                # Save the results for this metric
                if outlier_names_for_metric or big_values_for_metric or low_values_for_metric:
                    analysis_for_file[metric_to_check] = {
                        'iqr': outlier_names_for_metric,
                        'big': big_values_for_metric,
                        'low': low_values_for_metric
                    }
        all_analysis_results[file_path] = analysis_for_file

        # ============================================================
        # Outlier Deletion Logic (IQR)
        # ============================================================
        if delete_outliers and analysis_for_file:
            print(f"\n🗑️  Searching for outlier (IQR) files to delete in: {path_of_outliers}")
            base_names_to_delete = set()

            # 1. Collect the base names of the outliers (ONLY from 'iqr')
            for metric, data_dict in analysis_for_file.items():
                outlier_list = data_dict.get('iqr', []) # <-- We only get the 'iqr' list
                if not outlier_list:
                    continue
                
                for outlier_string in outlier_list:
                    filename_part = outlier_string.split(' (at ')[0]
                    base_name = filename_part.split('-')[0]
                    base_names_to_delete.add(base_name)
            
            # 2. Search and delete
            if not base_names_to_delete:
                print("  - No outliers (IQR) found to delete.")
                
            for base_name in sorted(list(base_names_to_delete)):
                pattern_to_delete = os.path.join(path_of_outliers, f"{base_name}-*")
                files_to_delete = glob.glob(pattern_to_delete)
                
                if not files_to_delete:
                    print(f"  - No files found for the base outlier '{base_name}'")
                
                for f_to_delete in files_to_delete:
                    try:
                        os.remove(f_to_delete)
                        print(f"  - ✅ Outlier file deleted: {os.path.basename(f_to_delete)}")
                    except OSError as e:
                        print(f"  - 🔥 Error deleting {os.path.basename(f_to_delete)}: {e}")

        # ============================================================
        # Plotting Logic (unchanged)
        # ============================================================
        metric_plot_idx = [header.index(m) for m in metrics_to_plot if m in header]
        results = np.array([[float(row[i]) for i in metric_plot_idx] for row in all_data])
        
        # --- Case 1 parameter ---
        if len(parameters_to_study) == 1:
            param_values = params[:, 0]
            unique_vals = np.unique(param_values)
            for j, metric in enumerate([m for m in metrics_to_plot if m in header]):
                means, mins, maxs = [], [], []
                for val in unique_vals:
                    metric_vals = results[param_values == val, j]
                    means.append(np.mean(metric_vals))
                    mins.append(np.min(metric_vals))
                    maxs.append(np.max(metric_vals))
                plt.figure(figsize=(8, 5))
                plt.fill_between(unique_vals, np.array(mins, dtype=float), np.array(maxs, dtype=float), color='lightgray', alpha=0.7, label='Range [min, max]')
                plt.plot(unique_vals, np.array(means, dtype=float), 'o-', color='blue', linewidth=2, markersize=6, label='Average')
                plt.xlabel(parameters_to_study[0], fontsize=14)
                plt.xscale('symlog', linthresh=1e-4)
                plt.xticks(fontsize=14)
                plt.ylabel(metric, fontsize=14)
                plt.yticks(fontsize=14)
                plt.grid(True, linestyle='--', alpha=0.5)
                plt.legend()
                plt.tight_layout()
                save_file = save_path + f"{metric}_vs_{parameters_to_study[0]}.png"
                plt.savefig(save_file, dpi=200)
                plt.close()

        # --- Case 2 parameters ---
        elif len(parameters_to_study) == 2:
            p1, p2 = parameters_to_study
            p1_vals, p2_vals = np.unique(params[:, 0]), np.unique(params[:, 1])
            for j, metric in enumerate([m for m in metrics_to_plot if m in header]):
                z = np.zeros((len(p2_vals), len(p1_vals)))
                for i1, v1 in enumerate(p1_vals):
                    for i2, v2 in enumerate(p2_vals):
                        mask = (params[:, 0] == v1) & (params[:, 1] == v2)
                        z[i2, i1] = np.mean(results[mask, j]) if np.any(mask) else np.nan
                plt.figure(figsize=(8, 6))
                pcm = plt.pcolormesh(p1_vals, p2_vals, z, cmap='viridis', shading='auto')
                cbar = plt.colorbar(pcm)
                cbar.set_label(metric, rotation=270, labelpad=15)
                plt.xlabel(p1, fontsize=14)
                plt.xticks(p1_vals, fontsize=14)
                plt.ylabel(p2, fontsize=14)
                plt.yticks(p2_vals, fontsize=14)
                min_x_val = np.min(np.abs(p1_vals[p1_vals != 0])) if np.any(p1_vals != 0) else 1e-4
                min_y_val = np.min(np.abs(p2_vals[p2_vals != 0])) if np.any(p2_vals != 0) else 1e-4
                plt.xscale('symlog', linthresh=min_x_val)
                plt.yscale('symlog', linthresh=min_y_val)
                plt.xlim(p1_vals.min(), p1_vals.max())
                plt.ylim(p2_vals.min(), p2_vals.max())
                plt.tight_layout()
                save_file = save_path + f"{metric}_heatmap_{p1}_{p2}.png"
                plt.savefig(save_file, dpi=200)
                plt.close()
            
    return all_analysis_results

def plot_alpha_omega_comparison(file_paths, save_paths, plot_std_instead_of_minmax = False):
    """
    Compares the results (mean and min/max range) of multiple files
    in a single plot per metric.

    Assumes each input file studies a SINGLE parameter.

    Parameters
    ----------
    file_paths : list of str
        Paths to the .txt files with results (e.g. one per loss function).
    save_paths : str
        PREFIX of the path where the plots will be saved. The name of the
        metric will be added automatically (e.g. "./plots/comparison_").
    """

    # Metric definition (based on your previous function)
    metrics_full_list = [
        "global_loss", "global_mse", "global_mae", "global_masked_mse", "global_masked_mae",
        "global_vol_error", "global_far", "global_hit", "global_csi",
        "real_loss", "real_mse", "real_mae", "real_masked_mse", "real_masked_mae",
        "real_vol_error", "real_far", "real_hit", "real_csi"
    ]
    metrics_to_plot = [
        "global_mae", "global_masked_mae", "global_vol_error", "global_far", "global_hit", "global_csi",
        "real_mae", "real_masked_mae", "real_vol_error", "real_far", "real_hit", "real_csi"
    ]

    all_file_data = [] # List to store the processed data of each file
    param_name_global = None # To store the name of the parameter (e.g. 'lr')

    # --- 1. Pre-processing: Read all the files ---
    for file_path in file_paths:
        if not os.path.isfile(file_path):
            print(f"Warning: File {file_path} not found, it will be skipped.")
            continue
            
        with open(file_path, "r") as f: lines = f.readlines()
        if len(lines) < 2: continue

        header = lines[0].strip().split()
        all_data = np.array([line.strip().split() for line in lines[1:] if line.strip()], ndmin=2)
        parameters_to_study = [col for col in header if col not in metrics_full_list and col != "name"]

        if len(parameters_to_study) != 1:
            print(f"Warning: File {file_path} does not study 1 parameter. It will be skipped.")
            continue
        
        current_param_name = parameters_to_study[0]

        if param_name_global is None:
            param_name_global = current_param_name 
        elif param_name_global != current_param_name:
            print(f"Warning: Parameter '{current_param_name}' in {os.path.basename(file_path)} differs from the first one ('{param_name_global}').")
            print(f"           '{param_name_global}' will be used as the X axis label.")

        param_idx = header.index(current_param_name) 
        params = np.array([float(row[param_idx]) for row in all_data])
        
        metric_plot_idx = [header.index(m) for m in metrics_to_plot if m in header]
        results = np.array([[float(row[i]) for i in metric_plot_idx] for row in all_data])
        
        param_values = params
        unique_vals = np.unique(param_values)
        metrics_data_for_file = {}

        for j, metric in enumerate([m for m in metrics_to_plot if m in header]):
            
            # <<< CHANGE: Lists for min, max, mean and std >>>
            means, mins, maxs, stds = [], [], [], []
            
            for val in unique_vals:
                metric_vals = results[param_values == val, j]
                if metric_vals.size > 0:
                    means.append(np.mean(metric_vals))
                    mins.append(np.min(metric_vals))
                    maxs.append(np.max(metric_vals))
                    stds.append(np.std(metric_vals))
                else:
                    means.append(np.nan) 
                    mins.append(np.nan)
                    maxs.append(np.nan)
                    stds.append(np.nan)
            
            # <<< CHANGE: Save the statistics dictionary >>>
            metrics_data_for_file[metric] = {
                "mean": np.array(means, dtype=float),
                "min": np.array(mins, dtype=float),
                "max": np.array(maxs, dtype=float),
                "std": np.array(stds, dtype=float)
            }
        
        legend_name = os.path.basename(file_path).split('.')[0]
        
        all_file_data.append({
            "legend_name": legend_name,
            "x_values": unique_vals,
            "metrics": metrics_data_for_file
        })

    if not all_file_data:
        print("No valid data were processed. No plots will be generated.")
        return

    # --- 2. Plotting: Create one plot per metric ---
    print(f"\n📈 Generating comparison plots with prefix: {save_paths}")
    
    metrics_to_iterate = all_file_data[0]["metrics"].keys()
    colors = ["#c03207", "#078B07", "#1F06A8", '#d62728', '#9467bd']  # Define your custom colors here

    for metric in metrics_to_iterate:
        plt.figure(figsize=(8, 5))
        
        # Draw the curve for each file
        for idx, file_data in enumerate(all_file_data):
            if metric in file_data["metrics"]:

                # <<< CHANGE: Extract all the statistics >>>
                x_vals = file_data["x_values"]
                stats = file_data["metrics"][metric]
                means = 100*stats["mean"]
                mins = 100*stats["min"]
                maxs = 100*stats["max"]
                stds = 100*stats["std"]
                label = file_data["legend_name"]

                # Draw the mean line
                plot_line = plt.plot(
                    x_vals, 
                    means, 
                    'o-', 
                    linewidth=2, 
                    markersize=6, 
                    label=label,
                    color=colors[idx % len(colors)]  # Use custom colors
                )
                
                # <<< CHANGE: Add the shading (fill_between) >>>
                # Get the color that matplotlib just used
                line_color = plot_line[0].get_color()
                
                if plot_std_instead_of_minmax:
                    # Fill the area between the mean and the standard deviation with the same color
                    plt.fill_between(
                        x_vals,
                        means - stds,
                        means + stds,
                        color=line_color,
                        alpha=0.2, # <-- This is the "light shade"
                        label=None # Do not add to the legend
                    )
                else:
                    # Fill the area between min and max with the same color
                    plt.fill_between(
                        x_vals,
                        mins,
                        maxs,
                        color=line_color,
                        alpha=0.2, # <-- This is the "light shade"
                        label=None # Do not add to the legend
                    )
        # Plot configuration (unchanged)
        plt.xlabel(r'$\alpha$', fontsize=18) 
        plt.xscale('symlog', linthresh=1e-4)
        plt.xticks(fontsize=16)
        plt.ylabel('MAE (cm)', fontsize=16)
        plt.yticks(fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(fontsize=14,
           loc='upper left')
        plt.tight_layout()
        
        # Save the plot
        save_file = save_paths + f"{metric}_comparison.png"
        plt.savefig(save_file, dpi=200)
        plt.close()
        print(f"  - Plot saved: {save_file}")

    print("--- Plotting process completed. ---")

def print_analysis_list(title, string_list, param_name_guess="parameter"):
    """
    Takes a list of analysis strings and prints it grouped
    by the value of the parameter.
    """
    if not string_list:
        print(f"    {title}: None.")
        return
    
    print(f"    {title}:")
    grouped_items = defaultdict(list)
    param_name_found = param_name_guess
    
    # Regex to find the parameter and its value (always at the end)
    param_regex = re.compile(r"\(at (.+?)=([\d.e-]+)\)")
    # Regex to find the main name (everything before the first " (at")
    name_regex = re.compile(r"^(.*?)\s\(")

    for s in string_list:
        param_match = param_regex.search(s)
        name_match = name_regex.search(s) # Searches from the beginning
        
        if param_match and name_match:
            param_name, value_str = param_match.groups()
            param_name_found = param_name
            param_value = float(value_str)
            
            # The 'display_name' is everything there is before the " (at"
            display_name = name_match.group(1).strip()
            grouped_items[param_value].append(display_name)
        else:
            grouped_items["_formato_desconocido_"].append(s)

    sorted_param_values = sorted([k for k in grouped_items.keys() if k != "_formato_desconocido_"])
    
    for param_value in sorted_param_values:
        names_list = grouped_items[param_value]
        print(f"      - For {param_name_found} = {param_value}:")
        for name in names_list:
            print(f"        - {name}")

    if "_formato_desconocido_" in grouped_items:
        print(f"      - With unrecognized format:")
        for name in grouped_items["_formato_desconocido_"]:
            print(f"        - {name}")

def borrar_outputs(directories_outputs, bases_file_path):
    """
    Deletes files in a list of directories based on the prefixes
    listed in a text file.

    For each line in 'bases_file_path' (e.g. 'Models_18_78_48-3841964.o'),
    it extracts the prefix up to and including the hyphen (e.g. 'Models_18_78_48-').
    Then, it searches for and deletes all the files that start with that prefix
    in each of the directories of 'directories_outputs'.

    Parameters
    ----------
    directories_outputs : list of str or str
        A list of paths to directories where to search, or a single path (str).
    bases_file_path : str
        Path to the .txt file that contains the bases of the files to delete.
    """

    # --- 1. Make the function robust (accept string or list) ---
    if isinstance(directories_outputs, str):
        directories_outputs = [directories_outputs] # Convert string to list

    # --- 2. Read the bases file and extract the prefixes ---
    base_names_to_delete = set()
    try:
        with open(bases_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue  # Ignore empty lines

                # Find the first hyphen
                hyphen_index = line.find('-')

                if hyphen_index != -1:
                    # Extract the base UP TO the hyphen (inclusive)
                    base_name = line[:hyphen_index + 1]
                    base_names_to_delete.add(base_name)
                else:
                    print(f"Warning: Line '{line}' in {bases_file_path} ignored (no hyphen found).")

    except FileNotFoundError:
        print(f"🔥 Error: Could not find the bases file: {bases_file_path}")
        return
    except Exception as e:
        print(f"🔥 Error reading the file {bases_file_path}: {e}")
        return

    if not base_names_to_delete:
        print(f"ℹ️ The file '{bases_file_path}' was empty or contained no valid lines. Nothing will be deleted.")
        return

    print(f"ℹ️ Prefix bases to delete: {sorted(list(base_names_to_delete))}")

    # --- 3. Iterate over the directories and delete files ---
    total_borrados = 0
    for directory in directories_outputs:
        if not os.path.isdir(directory):
            print(f"Error: The directory '{directory}' does not exist or is not a directory. Skipping.")
            continue

        print(f"\n📂 Checking directory: {directory}")
        
        for base_name in sorted(list(base_names_to_delete)):
            # We create the search pattern, e.g.: /path/to/logs/Models_18_78_48-*
            pattern_to_delete = os.path.join(directory, f"{base_name}*")

            # We use glob to find all the files that match
            files_to_delete = glob.glob(pattern_to_delete)

            if not files_to_delete:
                # Optional: print if nothing is found
                # print(f"  - No files found for the base '{base_name}'")
                pass

            for f_to_delete in files_to_delete:
                try:
                    os.remove(f_to_delete)
                    print(f"  - ✅ File deleted: {os.path.basename(f_to_delete)}")
                    total_borrados += 1
                except OSError as e:
                    print(f"  - 🔥 Error deleting {os.path.basename(f_to_delete)}: {e}")

    print(f"\n--- Process completed. Total files deleted: {total_borrados} ---")

def extract_bicubic_and_subgrid_metrics_from_logs(subgrid_files, bicubic_files, number_of_samples_max=None):
    """
    Reads a list of log files, extracts specific metrics for Subgrid and Bicubic,
    optionally filters to keep the top N (based on csi_global),
    and returns the data organized in lists.

    Args:
        subgrid_files (list): List of paths to the log files for Subgrid.
        bicubic_files (list): List of paths to the log files for Bicubic.
        number_of_samples_max (int, optional):
            The maximum number of simulations (the best ones) to keep per group,
            based on 'csi_global'. If None, all of them are returned.

    Returns:
        dict: A dictionary containing 16 lists with the extracted metrics.
    """
    # Dictionary to store all the final metric lists
    results = {
        "mae_global_bicubic": [], "masked_mae_global_bicubic": [], "vol_err_global_bicubic": [], "csi_global_bicubic": [],
        "mae_real_bicubic": [], "masked_mae_real_bicubic": [], "vol_err_real_bicubic": [], "csi_real_bicubic": [],
        "mae_global_subgrid": [], "masked_mae_global_subgrid": [], "vol_err_global_subgrid": [], "csi_global_subgrid": [],
        "mae_real_subgrid": [], "masked_mae_real_subgrid": [], "vol_err_real_subgrid": [], "csi_real_subgrid": []
    }

    def _parse_file(filepath):
        """Helper function to process a single log file."""
        metrics = {}
        try:
            with open(filepath, 'r') as f:
                content = f.read()
        except FileNotFoundError:
            print(f"⚠️  Warning: The file was not found: {filepath}")
            return None

        # Regular expressions to find the text blocks
        global_match = re.search(r"=== Global Test Results ===(.+?)===========================", content, re.DOTALL)
        real_match = re.search(r"=== Real Case Results ===(.+?)===========================", content, re.DOTALL)

        # Process block "Global Test Results"
        if global_match:
            block = global_match.group(1)
            mae_match = re.search(r"MAE:\s+([\d.]+)", block)
            masked_mae_match = re.search(r"Masked MAE:\s+([\d.]+)", block)
            vol_err_match = re.search(r"Volume Rel Error.*?\(%\):\s+([\d.]+)", block)
            csi_match = re.search(r"Threshold.*CSI=([\d.]+)%", block)

            if mae_match:
                metrics['mae_global'] = float(mae_match.group(1)) * 100
            if masked_mae_match:
                metrics['masked_mae_global'] = float(masked_mae_match.group(1)) * 100
            if vol_err_match:
                metrics['vol_err_global'] = float(vol_err_match.group(1))
            if csi_match:
                metrics['csi_global'] = float(csi_match.group(1))

        # Process block "Real Case Results"
        if real_match:
            block = real_match.group(1)
            mae_match = re.search(r"MAE:\s+([\d.]+)", block)
            masked_mae_match = re.search(r"Masked MAE:\s+([\d.]+)", block)
            vol_err_match = re.search(r"Volume Rel Error.*?\(%\):\s+([\d.]+)", block)
            csi_match = re.search(r"Threshold.*CSI=([\d.]+)%", block)

            if mae_match:
                metrics['mae_real'] = float(mae_match.group(1)) * 100
            if masked_mae_match:
                metrics['masked_mae_real'] = float(masked_mae_match.group(1)) * 100
            if vol_err_match:
                metrics['vol_err_real'] = float(vol_err_match.group(1))
            if csi_match:
                metrics['csi_real'] = float(csi_match.group(1))

        return metrics

    def _process_and_filter_list(file_list):
        """
        Helper to parse a list of files, filter by the top N (if requested)
        and return the list of metric dictionaries (simulations).
        """
        # 1. Parse all the files and store their metrics (as dicts)
        simulations_data = []
        for file in file_list:
            parsed_data = _parse_file(file)
            if parsed_data:
                simulations_data.append(parsed_data)
        
        # 2. If filtering is not requested, or there is no data, return everything
        if number_of_samples_max is None or not simulations_data:
            return simulations_data

        # 3. Filtering: Sort by csi_global (higher is better)
        def get_csi_safe(sim):
            csi = sim.get('csi_global')
            return csi if csi is not None else -1.0 # Treat Nones/missing as the worst

        sorted_simulations = sorted(
            simulations_data,
            key=get_csi_safe,
            reverse=True
        )
        
        # 4. Return only the top N
        print(f"Filtering {len(simulations_data)} simulations to the top {number_of_samples_max} by csi_global.")
        return sorted_simulations[:number_of_samples_max]

    # --- Fill in the Bicubic data ---
    # 1. Get the list of simulations (already filtered if necessary)
    processed_bicubic_data = _process_and_filter_list(bicubic_files)

    # 2. Populate the final results dictionary
    for parsed_data in processed_bicubic_data:
        results["mae_global_bicubic"].append(parsed_data.get('mae_global'))
        results["masked_mae_global_bicubic"].append(parsed_data.get('masked_mae_global'))
        results["vol_err_global_bicubic"].append(parsed_data.get('vol_err_global'))
        results["csi_global_bicubic"].append(parsed_data.get('csi_global'))
        results["mae_real_bicubic"].append(parsed_data.get('mae_real'))
        results["masked_mae_real_bicubic"].append(parsed_data.get('masked_mae_real'))
        results["vol_err_real_bicubic"].append(parsed_data.get('vol_err_real'))
        results["csi_real_bicubic"].append(parsed_data.get('csi_real'))

    # --- Fill in the Subgrid data ---
    # 1. Get the list of simulations (already filtered if necessary)
    processed_subgrid_data = _process_and_filter_list(subgrid_files)

    # 2. Populate the final results dictionary
    for parsed_data in processed_subgrid_data:
        results["mae_global_subgrid"].append(parsed_data.get('mae_global'))
        results["masked_mae_global_subgrid"].append(parsed_data.get('masked_mae_global'))
        results["vol_err_global_subgrid"].append(parsed_data.get('vol_err_global'))
        results["csi_global_subgrid"].append(parsed_data.get('csi_global'))
        results["mae_real_subgrid"].append(parsed_data.get('mae_real'))
        results["masked_mae_real_subgrid"].append(parsed_data.get('masked_mae_real'))
        results["vol_err_real_subgrid"].append(parsed_data.get('vol_err_real'))
        results["csi_real_subgrid"].append(parsed_data.get('csi_real'))

    return results

def plot_comparison_bicubic_vs_subgrid(global_bicubic, global_subgrid, real_bicubic, real_subgrid, save_path='.'):
    """
    Creates and saves comparison images between Bicubic (red) and Subgrid (blue).

    For each metric, it generates two plots (Global and Real) with data points,
    and a dashed line for the mean of each method.

    Args:
        global_bicubic (dict): Test Set metrics for Bicubic.
        global_subgrid (dict): Test Set metrics for Subgrid.
        real_bicubic (dict): Real Case metrics for Bicubic.
        real_subgrid (dict): Real Case metrics for Subgrid.
        save_path (str, optional): Directory where the images will be saved.
                                   By default, it is the current directory.
    """
    # 1. Make sure the save directory exists
    os.makedirs(save_path, exist_ok=True)
    
    metrics = list(global_bicubic.keys())
    
    # 2. Iterate over each metric to create its two plots
    for metric in metrics:

        # --- Plot 1: Global (Test Set) ---
        fig_global, ax_global = plt.subplots(figsize=(6, 5))
        
        gb_data = global_bicubic.get(metric, [])
        gs_data = global_subgrid.get(metric, [])

        x_bicubic_g = np.random.normal(0, 0.04, size=len(gb_data))
        x_subgrid_g = np.random.normal(1, 0.04, size=len(gs_data))
        
        # Puntos
        ax_global.scatter(x_bicubic_g, gb_data, alpha=0.7, color='coral', edgecolor='k', linewidth=0.5, s=80, label='Bicubic')
        ax_global.scatter(x_subgrid_g, gs_data, alpha=0.7, color='dodgerblue', edgecolor='k', linewidth=0.5, s=80, label='Subgrid')

        # Mean lines (ignoring NaNs in the computation)
        if len(gb_data) > 0:
            mean_gb = np.nanmean(gb_data)
            ax_global.axhline(y=mean_gb, color='coral', linestyle='--', linewidth=2, label='Mean Bicubic')
        if len(gs_data) > 0:
            mean_gs = np.nanmean(gs_data)
            ax_global.axhline(y=mean_gs, color='dodgerblue', linestyle='--', linewidth=2, label='Mean Subgrid')

        # Style
        ax_global.set_ylabel(metric, fontsize=14, weight='bold')
        ax_global.set_xticks([0, 1])
        ax_global.set_xticklabels(['Bicubic', 'Subgrid'], fontsize=12)
        ax_global.grid(True, linestyle='--', alpha=0.6, axis='y')
        ax_global.legend(fontsize=10)

        # Save
        clean_metric_name = metric.replace(' ', '_').replace('(', '').replace(')', '').replace('%', 'perc')
        filename_global = f"comparison_BI_SG_global_{clean_metric_name}.png"
        full_path_global = os.path.join(save_path, filename_global)
        plt.tight_layout()
        plt.savefig(full_path_global, dpi=150)
        plt.close(fig_global)

        # --- Plot 2: Real Case ---
        fig_real, ax_real = plt.subplots(figsize=(6, 5))

        rb_data = real_bicubic.get(metric, [])
        rs_data = real_subgrid.get(metric, [])

        x_bicubic_r = np.random.normal(0, 0.04, size=len(rb_data))
        x_subgrid_r = np.random.normal(1, 0.04, size=len(rs_data))

        # Puntos
        ax_real.scatter(x_bicubic_r, rb_data, alpha=0.7, color='coral', edgecolor='k', linewidth=0.5, s=80, label='Bicubic')
        ax_real.scatter(x_subgrid_r, rs_data, alpha=0.7, color='dodgerblue', edgecolor='k', linewidth=0.5, s=80, label='Subgrid')
        
        # Mean lines
        if len(rb_data) > 0:
            mean_rb = np.nanmean(rb_data)
            ax_real.axhline(y=mean_rb, color='coral', linestyle='--', linewidth=2, label='Mean Bicubic')
        if len(rs_data) > 0:
            mean_rs = np.nanmean(rs_data)
            ax_real.axhline(y=mean_rs, color='dodgerblue', linestyle='--', linewidth=2, label='Mean Subgrid')
        
        # Style
        ax_real.set_ylabel(metric, fontsize=14, weight='bold')
        ax_real.set_xticks([0, 1])
        ax_real.set_xticklabels(['Bicubic', 'Subgrid'], fontsize=12)
        ax_real.grid(True, linestyle='--', alpha=0.6, axis='y')
        ax_real.legend(fontsize=10)

        # Save
        filename_real = f"comparison_BI_SG_real_{clean_metric_name}.png"
        full_path_real = os.path.join(save_path, filename_real)
        plt.tight_layout()
        plt.savefig(full_path_real, dpi=150)
        plt.close(fig_real)

def _parse_file(filepath):
    """Helper function to process a single log file from the topographic study."""
    metrics = {}
    try:
        with open(filepath, 'r') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"⚠️  Warning: The file was not found: {filepath}")
        return None

    # 1. Extract the Training Time
    time_match = re.search(r"Total training time:.*?\((\d+\.\d+)\s+minutes\)", content)
    if time_match:
        metrics['time'] = round(float(time_match.group(1)), 2)

    # 2. Regular expressions for the results blocks
    global_match = re.search(r"=== Global Test Results ===(.+?)===========================", content, re.DOTALL)
    real_match = re.search(r"=== Real Case Results ===(.+?)===========================", content, re.DOTALL)

    # 3. Process block "Global Test Results"
    if global_match:
        block = global_match.group(1)
        mae_match = re.search(r"MAE:\s+([\d.]+)", block)
        masked_mae_match = re.search(r"Masked MAE:\s+([\d.]+)", block)
        vol_err_match = re.search(r"Volume Rel Error.*?\(%\):\s+([\d.]+)", block)
        csi_match = re.search(r"Threshold.*CSI=([\d.]+)%", block)
        
        # We multiply by 100 so they are 'cm' (as in your original function)
        if mae_match:
            metrics['mae_global'] = float(mae_match.group(1)) * 100
        if masked_mae_match:
            metrics['masked_mae_global'] = float(masked_mae_match.group(1)) * 100
        if vol_err_match:
            metrics['vol_err_global'] = float(vol_err_match.group(1))
        if csi_match:
            metrics['csi_global'] = float(csi_match.group(1))

    # 4. Process block "Real Case Results"
    if real_match:
        block = real_match.group(1)
        mae_match = re.search(r"MAE:\s+([\d.]+)", block)
        masked_mae_match = re.search(r"Masked MAE:\s+([\d.]+)", block)
        vol_err_match = re.search(r"Volume Rel Error.*?\(%\):\s+([\d.]+)", block)
        csi_match = re.search(r"Threshold.*CSI=([\d.]+)%", block)

        if mae_match:
            metrics['mae_real'] = float(mae_match.group(1)) * 100
        if masked_mae_match:
            metrics['masked_mae_real'] = float(masked_mae_match.group(1)) * 100
        if vol_err_match:
            metrics['vol_err_real'] = float(vol_err_match.group(1))
        if csi_match:
            metrics['csi_real'] = float(csi_match.group(1))
    
    return metrics

def extract_study_metrics(log_files_dict, save_path, number_of_samples_max=50, calculate_average_of_averages=False):
    """
    Reads logs, filters the best ones by CSI, extracts metrics and saves mean summaries.

    Args:
        log_files_dict (dict): Groups -> List of files.
        save_path (str): Output directory.
        number_of_samples_max (int): Top N simulations to save.
        calculate_average_of_averages (bool): If True, saves an extra file with
                                              the mean of the means of all the groups.
    """
    
    metric_keys = [
        "time", "mae_global", "masked_mae_global", "vol_err_global", "csi_global",
        "mae_real", "masked_mae_real", "vol_err_real", "csi_real"
    ]
    
    # Output dictionary: metric -> group -> list of values
    final_results = {key: defaultdict(list) for key in metric_keys}

    # --- 1. LOG PROCESSING AND FILTERING ---
    for group_name, file_list in log_files_dict.items():
        print(f"Processing group: {group_name} ({len(file_list)} files)")
        
        group_simulations = [] 
        for file in file_list:
            parsed_data = _parse_file(file)
            if parsed_data:
                group_simulations.append({'filepath': file, 'metrics': parsed_data})

        if not group_simulations:
            print(f"  -> No valid data found for {group_name}.")
            continue

        # Helper function to sort
        def get_csi_safe(sim_wrapper):
            csi = sim_wrapper['metrics'].get('csi_real')
            return csi if csi is not None else -1.0

        sorted_simulations = sorted(group_simulations, key=get_csi_safe, reverse=True)
        top_n_simulations = sorted_simulations[:number_of_samples_max]

        # Save the list of best files as .txt
        os.makedirs(save_path, exist_ok=True)
        clean_group_name = group_name.replace(' ', '_').replace('=', '')
        output_txt_path = os.path.join(save_path, f"top_{number_of_samples_max}_files_{clean_group_name}.txt")
        try:
            with open(output_txt_path, 'w') as f:
                f.write(f"# Top {len(top_n_simulations)} files for: {group_name}\n")
                for sim_wrapper in top_n_simulations:
                    filename = os.path.basename(sim_wrapper['filepath'])
                    f.write(f"{filename}\n")
        except Exception as e:
            print(f"-> ⚠️ Error saving the file list: {e}")

        # Populate final_results only with the TOP N
        for sim_wrapper in top_n_simulations:
            sim_dict = sim_wrapper['metrics'] 
            for key in metric_keys:
                val = sim_dict.get(key)
                final_results[key][group_name].append(val)


    # --- 2. MEAN COMPUTATION PER GROUP AND SAVING ---
    print("\n📊 Computing means and saving summaries...")

    # Auxiliary structure to store the computed means: {metric: {group: mean_val}}
    calculated_means = {key: {} for key in metric_keys}
    
    avg_file_path = os.path.join(save_path, "metrics_averages_per_group.txt")
    
    try:
        with open(avg_file_path, 'w') as f:
            f.write(f"=== SUMMARY OF MEANS (Top {number_of_samples_max} samples) ===\n")
            f.write("Average values for each metric and group.\n\n")

            for metric in metric_keys:
                f.write(f"--- {metric.upper()} ---\n")

                # We iterate over the groups that have data for this metric
                groups_for_metric = final_results[metric]

                for group_name, values in groups_for_metric.items():
                    # Filter out Nones before computing the mean
                    clean_values = [v for v in values if v is not None]
                    
                    if clean_values:
                        mean_val = np.mean(clean_values)
                        std_val = np.std(clean_values)
                        calculated_means[metric][group_name] = mean_val
                        f.write(f"  {group_name}: {mean_val:.6f} ± {std_val:.6f}\n")
                    else:
                        f.write(f"  {group_name}: N/A (No valid data)\n")
                f.write("\n")
        print(f"-> Means per group saved in: {avg_file_path}")

    except Exception as e:
        print(f"-> ⚠️ Error saving the means per group: {e}")


    # --- 3. 'MEAN OF MEANS' COMPUTATION (OPTIONAL) ---
    if calculate_average_of_averages:
        avg_avg_file_path = os.path.join(save_path, "metrics_global_average_of_averages.txt")
        try:
            with open(avg_avg_file_path, 'w') as f:
                f.write("=== MEAN OF MEANS (GLOBAL AVERAGE) ===\n")
                f.write("Arithmetic average of the means of each group.\n")
                f.write(f"Groups considered: {list(log_files_dict.keys())}\n\n")

                f.write(f"{'METRIC':<25} | {'MEAN OF MEANS':<15}\n")
                f.write("-" * 45 + "\n")
                
                for metric in metric_keys:
                    # We retrieve the group means we computed in the previous step
                    group_means_list = list(calculated_means[metric].values())
                    
                    if group_means_list:
                        avg_of_avgs = np.mean(group_means_list)
                        std_of_avgs = np.std(group_means_list)
                        f.write(f"{metric:<25} | {avg_of_avgs:.6f} ± {std_of_avgs:.6f}\n")
                    else:
                        f.write(f"{metric:<25} | N/A\n")
            
            print(f"-> Mean of means saved in: {avg_avg_file_path}")

        except Exception as e:
            print(f"-> ⚠️ Error saving the mean of means: {e}")


    # Convert the defaultdicts to normal dicts for the original return
    final_results_dict = {key: dict(value) for key, value in final_results.items()}
    return final_results_dict

def plot_study_comparison(results_dict, save_path='.', metric_name_map=None, 
                          name_of_images='comparison', max_groups_per_plot=10,
                          global_real_comparison=False):
    """
    Creates and saves comparison images for a study with N categories.
    FIXED: Now it draws all the individual metrics if global_real_comparison is False.
    """

    # 1. Make sure the save directory exists
    os.makedirs(save_path, exist_ok=True)
    if metric_name_map is None:
        metric_name_map = {}

    # Define the base metrics that have a global and a real version
    COMPARISON_METRICS = ["mae", "masked_mae", "vol_err", "csi"]

    all_metric_keys = list(results_dict.keys())
    
    # -------------------------------------------------------------
    # Loop 1: Individual plots
    # -------------------------------------------------------------

    # [!!!] FIX HERE [!!!]
    if global_real_comparison:
        # If we are going to compare, we EXCLUDE from the individual plot the metrics that have a pair
        # to avoid having repeated plots (one individual and one comparative).
        metrics_to_plot_individual = [
            k for k in all_metric_keys 
            if k not in (m + '_global' for m in COMPARISON_METRICS) 
            and k not in (m + '_real' for m in COMPARISON_METRICS)
        ]
    else:
        # If we are NOT going to compare, we plot ALL of them individually
        metrics_to_plot_individual = all_metric_keys

    for metric_key in metrics_to_plot_individual:
        group_data_dict = results_dict.get(metric_key, {})
        all_group_names = list(group_data_dict.keys())
        if not all_group_names:
            # print(f"Skipping metric (no data): {metric_key}") # Optional to avoid clutter
            continue
        
        # --- Pagination Logic ---
        for i_chunk, start_index in enumerate(range(0, len(all_group_names), max_groups_per_plot)):
            group_names_chunk = all_group_names[start_index : start_index + max_groups_per_plot]
            if not group_names_chunk: continue

            # FIGURE configuration
            width = max(6, 1.5 * len(group_names_chunk)) 
            fig, ax = plt.subplots(figsize=(width, 5))

            # Iterate over each category
            for i_local, group_name in enumerate(group_names_chunk):
                data = [d for d in group_data_dict[group_name] if d is not None]
                if not data: continue

                color = plt.cm.tab10(i_local % 10) 

                # Scatter points
                x_jitter = np.random.normal(i_local, 0.04, size=len(data)) 
                ax.scatter(x_jitter, data, alpha=0.7, color=color, edgecolor='k', 
                           linewidth=0.5, s=80, marker='o', zorder=3)

                # Mean line
                mean_val = np.nanmean(data)
                ax.plot([i_local - 0.4, i_local + 0.4], [mean_val, mean_val], 
                        color=color, linestyle='--', linewidth=2.5, zorder=2)

            # Style and Save
            display_name = metric_name_map.get(metric_key, metric_key.replace("_", " ").title())
            ax.set_ylabel(display_name, fontsize=18)
            ax.tick_params(axis='both', labelsize=18)
            ax.set_xticks(range(len(group_names_chunk)))
            ax.set_xticklabels(group_names_chunk, fontsize=18, rotation=0)
            ax.grid(True, linestyle='--', alpha=0.6, axis='y')
            
            # If paginated, we add a suffix
            suffix = f"_part_{i_chunk + 1}" if len(all_group_names) > max_groups_per_plot else ""
            filename = f"{name_of_images}_{metric_key}{suffix}.png"
            
            full_path = os.path.join(save_path, filename)
            plt.tight_layout()
            plt.savefig(full_path, dpi=300)
            plt.close(fig)


    # -------------------------------------------------------------
    # Loop 2: Global (O) vs Real (X) comparison plots
    # -------------------------------------------------------------
    if global_real_comparison:
        
        for base_metric in COMPARISON_METRICS:
            key_global = f"{base_metric}_global"
            key_real   = f"{base_metric}_real"

            if key_global not in all_metric_keys or key_real not in all_metric_keys:
                continue

            group_data_global = results_dict[key_global]
            group_data_real   = results_dict[key_real]
            all_group_names   = list(group_data_global.keys())
            
            if not all_group_names: continue

            # --- Pagination Logic ---
            for i_chunk, start_index in enumerate(range(0, len(all_group_names), max_groups_per_plot)):
                
                group_names_chunk = all_group_names[start_index : start_index + max_groups_per_plot]
                if not group_names_chunk: continue

                # FIGURE configuration
                display_name = metric_name_map.get(base_metric, base_metric.replace("_", " ").title())
                title_suffix = " (Global vs. Real)" 
                width = max(6, 1.5 * len(group_names_chunk)) 
                fig, ax = plt.subplots(figsize=(width, 5))
                
                handle_g = Line2D([0], [0], color='gray', marker='o', linestyle='None', markersize=8, label='Test set')
                handle_r = Line2D([0], [0], color='gray', marker='x', linestyle='None', markersize=8, label='Real case')
                legend_handles = [handle_g, handle_r]
                
                for i_local, group_name in enumerate(group_names_chunk):
                    
                    data_global = [d for d in group_data_global[group_name] if d is not None]
                    data_real   = [d for d in group_data_real[group_name] if d is not None]
                    
                    if not data_global and not data_real:
                        continue

                    color = plt.cm.tab10(i_local % 10) 
                    
                    # --- Draw GLOBAL (Circles 'o') ---
                    if data_global:
                        ax.scatter(np.random.normal(i_local, 0.04, size=len(data_global)), data_global, 
                                   alpha=0.8, color=color, edgecolor='k', 
                                   linewidth=0.8, s=80, marker='o', zorder=3)
                        mean_val_g = np.nanmean(data_global)
                        ax.plot([i_local - 0.4, i_local + 0.4], [mean_val_g, mean_val_g], 
                                color=color, linestyle='-', linewidth=2.5, zorder=2) 

                    # --- Draw REAL (Crosses 'x') ---
                    if data_real:
                        ax.scatter(np.random.normal(i_local, 0.04, size=len(data_real)), data_real, 
                                   alpha=0.7, color=color, 
                                   linewidth=1.5, s=100, marker='x', zorder=3)
                        mean_val_r = np.nanmean(data_real)
                        ax.plot([i_local - 0.4, i_local + 0.4], [mean_val_r, mean_val_r], 
                                color=color, linestyle='--', linewidth=2.5, zorder=2)

                # Style
                # ax.set_ylabel(display_name + title_suffix, fontsize=14)
                ax.set_ylabel("MAE (cm)", fontsize=18)
                ax.set_xticks(range(len(group_names_chunk)))
                ax.set_xticklabels(group_names_chunk, rotation=10, fontsize=18)

                ax.tick_params(axis='both', labelsize=18)
                ax.grid(True, linestyle='--', alpha=0.6, axis='y')
                # ax.legend(handles=legend_handles, fontsize=18, loc='lower center', bbox_to_anchor=(0.38, 0.0))
                ax.legend(handles=legend_handles, fontsize=18, loc='best')

                suffix = f"_part_{i_chunk + 1}" if len(all_group_names) > max_groups_per_plot else ""
                filename = f"{name_of_images}_{base_metric}_Global_Real{suffix}.png"
                full_path = os.path.join(save_path, filename)

                plt.tight_layout()
                plt.savefig(full_path, dpi=300)
                plt.close(fig)


    print(f"\n✅ Comparison plots saved in: {os.path.abspath(save_path)}")

def plot_model_metrics(model_metrics: list[str], labels: list[str], save_path: str, plot_averages: bool):
    """
    Generates two plots (MAE and CSI vs. Time) from multiple metrics files.

    Args:
        model_metrics (List[str]): List of paths to the metrics files (.txt).
        labels (List[str]): List of labels for the legend (must match model_metrics).
        save_path (str): Directory where the plots will be saved (it will be created if it does not exist).
    """

    if len(model_metrics) != len(labels):
        raise ValueError("The lists 'model_metrics' and 'labels' must have the same length.")

    # 1. Create the save directory if it does not exist
    try:
        os.makedirs(save_path, exist_ok=True)
    except Exception as e:
        print(f"Error creating the save directory: {e}")
        return

    # 2. Initialize the figures for MAE and CSI
    fig_mae, ax_mae = plt.subplots(figsize=(10, 6))
    fig_csi, ax_csi = plt.subplots(figsize=(10, 6))

    # Base colors for the lines (they repeat if there are more than 10 models)
    required_colors = ['#1f77b4', '#d62728', '#2ca02c', 'orange', 'cyan', 'purple', 'brown', 'pink', 'gray', 'cyan']

    # 3. Process each metrics file
    for idx, (file_path, label) in enumerate(zip(model_metrics, labels)):

        try:
            # Read the file, skipping lines that start with '#'
            # We use `comments='#'` to ignore the headers
            # We use `usecols` to select the columns (0:Time, 1:MAE, 2:CSI)
            data = np.loadtxt(file_path, comments='#', usecols=(0, 1, 2))

            # 4. Data Extraction and Transformation

            # Column 0: Time step (T) -> Time in hours (T / 2)
            time_steps = data[:, 0]
            time_h = time_steps / 2.0
            
            # Column 1: MAE -> MAE in cm (MAE * 100)
            mae_cm = data[:, 1] * 100.0
            
            # Column 2: CSI -> CSI in percentage (CSI * 100)
            csi_percent = data[:, 2] * 100.0

            # 5. Draw into the plots and the mean values of each metric
            current_color = required_colors[idx % len(required_colors)]
            # MAE plot and its mean
            ax_mae.plot(time_h, mae_cm, label=label, color=current_color, linewidth=2)     
            if plot_averages:
                ax_mae.axhline(y=np.nanmean(mae_cm), color='red', linestyle='--', linewidth=2, alpha=0.7, label=f"Mean value: {np.nanmean(mae_cm):.2f} cm")
            # CSI plot
            ax_csi.plot(time_h, csi_percent, label=label, color=current_color, linewidth=2)
            if plot_averages:
                ax_csi.axhline(y=np.nanmean(csi_percent), color='red', linestyle='--', linewidth=2, alpha=0.7, label=f"Mean value: {np.nanmean(csi_percent):.2f} %")
                ax_csi.axhline(y=np.nanmean(csi_percent[15:]), color='red', linestyle=':', linewidth=2, alpha=0.7, label=f"Mean from hour 8: {np.nanmean(csi_percent[15:]):.2f} %")

            print(f"Processed successfully: {label} ({os.path.basename(file_path)})")

        except FileNotFoundError:
            print(f"[ERROR] File not found: {file_path}. Skipping.")
        except IndexError:
            print(f"[ERROR] Insufficient data or wrong format in: {file_path}. At least 3 columns were expected.")
        except Exception as e:
            print(f"[ERROR] Unexpected error while processing {file_path}: {e}")


    # 6. MAE Plot Configuration and Saving
    # ax_mae.set_title('Mean Absolute Error (MAE) vs. Time')
    ax_mae.set_xlabel('Time (h)', fontsize=14)
    ax_mae.set_ylabel('MAE (cm)', fontsize=14)
    ax_mae.tick_params(axis='y', labelsize=14)
    ax_mae.tick_params(axis='x', labelsize=14)
    ax_mae.legend(loc='best', frameon=True, shadow=True, fancybox=True, fontsize=14)
    ax_mae.grid(True, linestyle='--', alpha=0.7)
    
    # Save the MAE figure
    mae_output_file = os.path.join(save_path, 'MAE_vs_Time.png')
    fig_mae.savefig(mae_output_file, bbox_inches='tight')
    print(f"MAE plot saved in: {mae_output_file}")
    plt.close(fig_mae) # Closes the figure to free memory

    # 7. CSI Plot Configuration and Saving
    # ax_csi.set_title('Critical Success Index (CSI) vs. Time')
    ax_csi.set_xlabel('Time (h)', fontsize=14)
    ax_csi.set_ylabel('CSI (%)', fontsize=14)
    # yticks every 10 points and font size 14
    ax_csi.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax_csi.tick_params(axis='y', labelsize=14)
    ax_csi.tick_params(axis='x', labelsize=14)
    ax_csi.legend(loc='best', frameon=True, shadow=True, fancybox=True, fontsize=14)
    ax_csi.grid(True, linestyle='--', alpha=0.7)
    # Set the Y axis limits for CSI (0% to 100%)
    # ax_csi.set_ylim(0, 100)

    # Save the CSI figure
    csi_output_file = os.path.join(save_path, 'CSI_vs_Time.png')
    fig_csi.savefig(csi_output_file, bbox_inches='tight')
    print(f"CSI plot saved in: {csi_output_file}")
    plt.close(fig_csi) # Closes the figure to free memory