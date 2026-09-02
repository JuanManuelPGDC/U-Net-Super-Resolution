"""Visualization, plotting, and metric utilities for the main workflow."""

import torch
import numpy as np
import re
import glob
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import pearsonr
from .models import ResizeWithBicubic, ResizeWithClassicalSubGrid

def save_tensor_as_ascii_grids(tensor, xllcorner, yllcorner, cell_size, filename, file_extension, NODATA_value=-9999):
    """Save a 4D tensor as one or more ASCII grid files."""
    tensor_np = tensor.cpu().numpy() if isinstance(tensor, torch.Tensor) else tensor
    batch_size, nrows, ncols, channels = tensor_np.shape
    assert channels == 1, 'Only one channel is supported for saving in ASCII grid format.'
    for i in range(batch_size):
        data = tensor_np[i, :, :, 0]
        full_name = f'{filename}_{i}.{file_extension}'
        with open(full_name, 'w') as f:
            f.write(f'ncols         {ncols}\n')
            f.write(f'nrows         {nrows}\n')
            f.write(f'xllcorner     {xllcorner}\n')
            f.write(f'yllcorner     {yllcorner}\n')
            f.write(f'cellsize      {cell_size}\n')
            f.write(f'NODATA_value  {NODATA_value}\n')
            for row in data:
                f.write(' '.join((str(x) if not np.isnan(x) else str(NODATA_value) for x in row)) + '\n')


def save_file_as_ascii_grids(initial_filepath, xllcorner, yllcorner, cell_size, filename, file_extension, NODATA_value=-9999):
    """Load array data from a text file and export it as ASCII grid files."""
    data = np.loadtxt(initial_filepath, dtype=np.float32)
    if data.ndim == 2:
        data = data[np.newaxis, :, :, np.newaxis]
    elif data.ndim == 3:
        data = data[:, :, :, np.newaxis]
    elif data.ndim == 4:
        pass
    else:
        raise ValueError('Text file does not have a compatible format (2D, 3D, or 4D).')
    batch_size, nrows, ncols, channels = data.shape
    assert channels == 1, 'Only one channel is supported for saving in ASCII grid format.'
    for i in range(batch_size):
        grid = data[i, :, :, 0]
        full_name = f'{filename}_{i}.{file_extension}'
        with open(full_name, 'w') as f:
            f.write(f'ncols         {ncols}\n')
            f.write(f'nrows         {nrows}\n')
            f.write(f'xllcorner     {xllcorner}\n')
            f.write(f'yllcorner     {yllcorner}\n')
            f.write(f'cellsize      {cell_size}\n')
            f.write(f'NODATA_value  {NODATA_value}\n')
            for row in grid:
                f.write(' '.join((str(x) if not np.isnan(x) else str(NODATA_value) for x in row)) + '\n')


def stitch_tensor(tensor_flat, n_samples, n_subs, n_cols):
    """Stitch flattened image patches into complete maps."""
    if n_cols is None:
        raise ValueError('n_cols is required')
    n_rows = n_subs // n_cols
    stitched_list = []
    for i in range(n_samples):
        patches = tensor_flat[i * n_subs:(i + 1) * n_subs]
        rows_images = []
        for r in range(n_rows):
            row_patches = patches[r * n_cols:(r + 1) * n_cols]
            if len(row_patches) > 0:
                row_img = torch.cat(list(row_patches), dim=1)
                rows_images.append(row_img)
        if rows_images:
            full_img = torch.cat(rows_images, dim=0)
            stitched_list.append(full_img)
    if not stitched_list:
        raise ValueError('No stitched images could be created because the list is empty.')
    return torch.stack(stitched_list, dim=0)


def natural_key(s):
    """Return a key for natural filename sorting."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split('(\\d+)', os.path.basename(s))]


def load_and_stitch_and_plot_tensors_from_files(folders_to_search_list, file_pattern_list, n_samples, n_subs, n_cols, title_list, cmap_list, save_path='./stitched_predictions_plots'):
    """Load patch files, stitch them into full maps, and save comparison plots."""
    stitched_tensors_per_variable = []
    if len(folders_to_search_list) != n_subs:
        print(f' Warning: Found {len(folders_to_search_list)} folders but n_subs={n_subs}. Make sure they match spatially.')
    for pattern in file_pattern_list:
        print(f'Searching files for pattern: {pattern}...')
        files_matrix = [[None for _ in range(n_subs)] for _ in range(n_samples)]
        for chunk_idx, folder in enumerate(folders_to_search_list):
            if chunk_idx >= n_subs:
                break
            found_in_folder = glob.glob(os.path.join(folder, pattern))
            found_in_folder.sort(key=natural_key)
            found_in_folder = found_in_folder[:n_samples]
            if len(found_in_folder) < n_samples:
                print(f" Critical error: In folder '{folder}' found only {len(found_in_folder)} files for '{pattern}', expected {n_samples}.")
                return
            for sample_idx, f_path in enumerate(found_in_folder):
                files_matrix[sample_idx][chunk_idx] = f_path
        files_to_load = []
        for s in range(n_samples):
            for c in range(n_subs):
                file_path = files_matrix[s][c]
                if file_path is None:
                    print(f' Error: Missing file for sample {s}, Chunk {c}')
                    return
                files_to_load.append(file_path)
        print(f'  -> Loading {len(files_to_load)} files ordered...')
        data_list = []
        for f in files_to_load:
            try:
                if f.endswith('.txt'):
                    arr = np.loadtxt(f, dtype=np.float32)
                else:
                    arr = torch.load(f, map_location='cpu')
                    if isinstance(arr, torch.Tensor):
                        arr = arr.numpy()
                if arr.ndim == 2:
                    arr = arr[..., np.newaxis]
                data_list.append(arr)
            except Exception as e:
                print(f'Error reading {f}: {e}')
                return
        tensor_flat = torch.tensor(np.stack(data_list, axis=0))
        try:
            stitched_img = stitch_tensor(tensor_flat, n_samples, n_subs, n_cols)
            stitched_tensors_per_variable.append(stitched_img)
        except Exception as e:
            print(f'Error stitching pattern {pattern}: {e}')
            return
    if not stitched_tensors_per_variable:
        print('No tensors available for plotting.')
        return
    n_vars = len(stitched_tensors_per_variable)
    fig, axes = plt.subplots(n_samples, n_vars, figsize=(5 * n_vars, 5 * n_samples))
    if n_samples == 1 and n_vars == 1:
        axes = np.array([[axes]])
    elif n_samples == 1:
        axes = axes.reshape(1, -1)
    elif n_vars == 1:
        axes = axes.reshape(-1, 1)
    for i in range(n_samples):
        for j in range(n_vars):
            ax = axes[i, j]
            img = stitched_tensors_per_variable[j][i, :, :, 0].cpu().numpy()
            cmap = cmap_list[j] if j < len(cmap_list) else 'viridis'
            title = title_list[j] if j < len(title_list) else f'Var {j}'
            vmin, vmax = (None, None)
            if 'Binary' in title or 'Bin' in title:
                vmin, vmax = (-1, 1)
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f'{title}\nSample {i + 1}')
            ax.axis('off')
            if j == n_vars - 1:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f' Saved successfully to: {save_path}')


def visualize_predictions(model, X_test, y_test, z_fine_test, save_path, total_pixels_to_crop_on_each_dim, cell_size_ratio, log1p_exp1m_transform=False, normalization_parameters=None, n_samples=5, cmap='terrain', seed=42, device='cpu', clip_value_min=None, clip_value_max=None, error_threshold=0.01, grouping_parameter_for_subgrid_rows=1, grouping_parameter_for_subgrid_cols=1, specific_indices=None, PATCH_BASED_MAPPING=False, NUMBER_OF_SUBDOMAINS=None, NUMBER_OF_COLUMNS_IN_SUBDOMAINS=None):
    """Visualize model predictions against reference and interpolation baselines."""
    cmap_reds = plt.cm.viridis.copy()
    cmap_reds.set_bad(color='white')
    np.random.seed(seed)
    model.eval()
    model.to(device)
    X_coarse, X_topo = X_test
    N_total_entries = X_coarse.shape[0]
    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
        if N_total_entries % NUMBER_OF_SUBDOMAINS != 0:
            raise ValueError(f'Total entries ({N_total_entries}) is not divisible by the number of subdomains ({NUMBER_OF_SUBDOMAINS})')
        N_time_steps = N_total_entries // NUMBER_OF_SUBDOMAINS
        max_index = N_time_steps
        print(f'Patch-based mode: {N_total_entries} patches represent {N_time_steps} full maps.')
    else:
        max_index = N_total_entries
    if specific_indices is not None:
        indices = np.array(specific_indices)
        if np.any(indices >= max_index) or np.any(indices < 0):
            raise ValueError(f'Indices out of range [0, {max_index - 1}]')
        n_samples = len(indices)
        print(f'Visualizing {n_samples} specific samples: {indices}')
    else:
        n_samples = min(n_samples, max_index)
        indices = np.random.choice(max_index, n_samples, replace=False)
        print(f'Visualizing {n_samples} random samples: {indices}')
    expanded_indices = []
    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
        for idx in indices:
            start = idx * NUMBER_OF_SUBDOMAINS
            end = start + NUMBER_OF_SUBDOMAINS
            expanded_indices.extend(range(start, end))
    else:
        expanded_indices = indices
    Xc_sub = X_coarse[expanded_indices].to(device)
    Xt_sub = X_topo[expanded_indices].to(device)
    y_sub = y_test[expanded_indices].to(device)
    z_fine_sub = z_fine_test[expanded_indices].to(device)
    with torch.no_grad():
        pred = model(Xc_sub, Xt_sub)
    if normalization_parameters is not None:
        Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max, z_min, z_max = normalization_parameters
        Xc_min, Xc_max = (Xc_min.to(device), Xc_max.to(device))
        Xt_min, Xt_max = (Xt_min.to(device), Xt_max.to(device))
        y_min, y_max = (y_min.to(device), y_max.to(device))
        z_min, z_max = (z_min.to(device), z_max.to(device))
        Xc_sub = Xc_sub * (Xc_max - Xc_min + 1e-08) + Xc_min
        Xt_sub = Xt_sub * (Xt_max - Xt_min + 1e-08) + Xt_min
        pred = pred * (y_max - y_min + 1e-08) + y_min
        y_sub = y_sub * (y_max - y_min + 1e-08) + y_min
        z_fine_sub = z_fine_sub * (z_max - z_min + 1e-08) + z_min
    if log1p_exp1m_transform:
        pred = torch.expm1(pred)
        y_sub = torch.expm1(y_sub)
        Xc_sub = torch.expm1(Xc_sub)
    H_pred, W_pred = pred.shape[1:3]
    H_true_y, W_true_y = y_sub.shape[1:3]
    H_true_z, W_true_z = z_fine_sub.shape[1:3]
    crop_h_y = (H_true_y - H_pred) // 2
    crop_w_y = (W_true_y - W_pred) // 2
    crop_h_z = (H_true_z - H_pred) // 2
    crop_w_z = (W_true_z - W_pred) // 2
    y_sub_cropped = y_sub[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]
    z_fine_sub_cropped = z_fine_sub[:, crop_h_z:H_true_z - crop_h_z, crop_w_z:W_true_z - crop_w_z, :]
    crop_coarse = total_pixels_to_crop_on_each_dim // cell_size_ratio // 2
    Xc_sub_cropped = Xc_sub[:, crop_coarse:-crop_coarse, crop_coarse:-crop_coarse, :]
    crop_topo = total_pixels_to_crop_on_each_dim // 2
    Xt_sub_cropped = Xt_sub[:, crop_topo:-crop_topo, crop_topo:-crop_topo, :]
    target_h_resize, target_w_resize = (y_sub_cropped.shape[1], y_sub_cropped.shape[2])
    resize_layer_bicubic = ResizeWithBicubic(target_h_resize, target_w_resize).to(device)
    with torch.no_grad():
        bicubic = resize_layer_bicubic(Xc_sub_cropped[:, :, :, :1])
    target_h_resize, target_w_resize = (y_sub.shape[1], y_sub.shape[2])
    resize_layer_subgrid = ResizeWithClassicalSubGrid(target_h_resize, target_w_resize).to(device)
    with torch.no_grad():
        classical_subgrid = resize_layer_subgrid(coarse_depth=Xc_sub[:, :, :, :1], fine_dem=Xt_sub[:, :, :, :1], group_size_rows=grouping_parameter_for_subgrid_rows, group_size_cols=grouping_parameter_for_subgrid_cols)
    classical_subgrid = classical_subgrid[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]
    n_samples = len(indices) if specific_indices is not None else n_samples
    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
        pred = stitch_tensor(pred, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        y_sub_cropped = stitch_tensor(y_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        z_fine_sub_cropped = stitch_tensor(z_fine_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        bicubic = stitch_tensor(bicubic, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        classical_subgrid = stitch_tensor(classical_subgrid, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        Xc_sub_cropped = stitch_tensor(Xc_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
        Xt_sub_cropped = stitch_tensor(Xt_sub_cropped, n_samples, NUMBER_OF_SUBDOMAINS, NUMBER_OF_COLUMNS_IN_SUBDOMAINS)
    if clip_value_min is not None:
        pred = torch.clamp(pred, min=clip_value_min)
        bicubic = torch.clamp(bicubic, min=clip_value_min)
        classical_subgrid = torch.clamp(classical_subgrid, min=clip_value_min)
    if clip_value_max is not None:
        pred = torch.clamp(pred, max=clip_value_max)
        bicubic = torch.clamp(bicubic, max=clip_value_max)
        classical_subgrid = torch.clamp(classical_subgrid, max=clip_value_max)
    pred_np = pred.cpu().numpy()
    bicubic_np = bicubic.cpu().numpy()
    classical_subgrid_np = classical_subgrid.cpu().numpy()
    coarse_cropped_np = Xc_sub_cropped.cpu().numpy()
    topo_cropped_np = Xt_sub_cropped.cpu().numpy()
    y_np = y_sub_cropped.cpu().numpy()
    rel_error_unet = np.mean(np.abs((y_np - pred_np) / (y_np + 0.001))) * 100
    rel_error_bicubic = np.mean(np.abs((y_np - bicubic_np) / (y_np + 0.001))) * 100
    rel_error_classical_subgrid = np.mean(np.abs((y_np - classical_subgrid_np) / (y_np + 0.001))) * 100
    print(f'MEAN RELATIVE ERROR (denormalized MAE) OVER ALL PIXELS (DRY AND WET) FOR {n_samples} samples:')
    print(f'UNet:         : {rel_error_unet:.2f}%')
    print(f'Bicubic:     : {rel_error_bicubic:.2f}%')
    print(f'Classical Subgrid: {rel_error_classical_subgrid:.2f}%\n')
    mask = np.abs(y_np) > error_threshold
    rel_error_unet = np.mean(np.abs((y_np - pred_np)[mask] / (y_np[mask] + 0.001))) * 100
    rel_error_bicubic = np.mean(np.abs((y_np - bicubic_np)[mask] / (y_np[mask] + 0.001))) * 100
    rel_error_classical_subgrid = np.mean(np.abs((y_np - classical_subgrid_np)[mask] / (y_np[mask] + 0.001))) * 100
    print(f'MEAN RELATIVE ERROR (denormalized MAE) ONLY OVER TRUE WET PIXELS FOR {n_samples} samples:')
    print(f'UNet:         : {rel_error_unet:.2f}%')
    print(f'Bicubic:     : {rel_error_bicubic:.2f}%')
    print(f'Classical Subgrid: {rel_error_classical_subgrid:.2f}%')
    err_abs_signed = y_np - pred_np
    gt_binary = (np.abs(y_np) > error_threshold).astype(int)
    pred_binary = (np.abs(pred_np) > error_threshold).astype(int)
    diff_binary = pred_binary - gt_binary
    output_dir = os.path.dirname(save_path)
    if output_dir and (not os.path.exists(output_dir)):
        os.makedirs(output_dir)
        print(f'Created directory: {output_dir}')
    fig, axes = plt.subplots(n_samples, 8, figsize=(25, 3 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    for i in range(n_samples):
        gt_img = y_np[i, :, :, 0]
        gt_masked = np.where(np.abs(gt_img) > error_threshold, gt_img, np.nan)
        bicubic_img = bicubic_np[i, :, :, 0]
        bicubic_masked = np.where(np.abs(bicubic_img) > error_threshold, bicubic_img, np.nan)
        classical_subgrid_img = classical_subgrid_np[i, :, :, 0]
        classical_subgrid_masked = np.where(np.abs(classical_subgrid_img) > error_threshold, classical_subgrid_img, np.nan)
        pred_np_im = pred_np[i, :, :, 0]
        pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im, np.nan)
        images_to_scale = [gt_masked, bicubic_masked, classical_subgrid_masked, pred_np_masked]
        try:
            vmin = np.nanmin([np.nanmin(img) for img in images_to_scale])
            vmax = np.nanmax([np.nanmax(img) for img in images_to_scale])
        except ValueError:
            vmin = 0
            vmax = 1
        coarse_img = coarse_cropped_np[i, :, :, 0]
        coarse_masked = np.where(np.abs(coarse_img) > error_threshold, coarse_img, np.nan)
        axes[i, 0].imshow(coarse_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f'Coarse Input Cropped {indices[i]}')
        axes[i, 1].imshow(topo_cropped_np[i, :, :, 0], cmap=cmap)
        axes[i, 1].set_title('Topographic Input Cropped')
        axes[i, 2].imshow(gt_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 2].set_title('Ground Truth')
        axes[i, 3].imshow(bicubic_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 3].set_title('Bicubic Resize')
        axes[i, 4].imshow(classical_subgrid_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 4].set_title('Classical Subgrid Resize')
        axes[i, 5].imshow(pred_np_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 5].set_title('UNet Prediction')
        diff_binary_img = diff_binary[i, :, :, 0]
        cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red'])
        im_unet_binary = axes[i, 6].imshow(diff_binary_img, cmap=cmap_binary, vmin=-1, vmax=1)
        axes[i, 6].set_title(f'Bin Err: Blue=FN, Red=FP')
        err_unet = err_abs_signed[i, :, :, 0]
        err_unet_masked = np.where(np.abs(err_unet) > error_threshold, err_unet, np.nan)
        im_unet = axes[i, 7].imshow(err_unet_masked, cmap=cmap_reds)
        axes[i, 7].set_title(f'UNet Abs Err (>{error_threshold})')
        for j in range(8):
            axes[i, j].axis('off')
    for i in range(n_samples):
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(topo_cropped_np[i, :, :, 0], cmap='YlOrRd')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel('DEM', rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f'_DEM_{i + 1}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f'Saved individual DEM map to: {output_path}')
        txt_output_path = os.path.splitext(save_path)[0] + f'_DEM_{i + 1}.txt'
        np.savetxt(txt_output_path, topo_cropped_np[i, :, :, 0], fmt='%.6f')
        print(f'Saved individual DEM array to: {txt_output_path}')
        fig, ax = plt.subplots(figsize=(4, 4))
        err_img = err_abs_signed[i, :, :, 0]
        err_img_masked = np.where(np.abs(err_img) > error_threshold, err_img, np.nan)
        im = ax.imshow(err_img_masked, cmap=cmap_reds)
        ax.set_title(f'GT err abs signed (>{error_threshold}) - S. {indices[i]}')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel('Error Abs', rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f'_abs_err_{i + 1}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f'Saved individual signed abs error map to: {output_path}')
        txt_output_path = os.path.splitext(save_path)[0] + f'_abs_err_{i + 1}.txt'
        np.savetxt(txt_output_path, err_img_masked, fmt='%.6f')
        print(f'Saved individual signed abs error array to: {txt_output_path}')
        fig, ax = plt.subplots(figsize=(4, 4))
        GT_img = y_np[i, :, :, 0]
        GT_img_masked = np.where(np.abs(GT_img) > error_threshold, GT_img, np.nan)
        im = ax.imshow(GT_img_masked, cmap='winter')
        ax.set_title(f'GT - S. {indices[i]}')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel('GT', rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f'_GT_{i + 1}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f'Saved GT map to: {output_path}')
        txt_output_path = os.path.splitext(save_path)[0] + f'_GT_{i + 1}.txt'
        np.savetxt(txt_output_path, GT_img_masked, fmt='%.6f')
        print(f'Saved individual GT array to: {txt_output_path}')
        fig, ax = plt.subplots(figsize=(4, 4))
        diff_binary_img = diff_binary[i, :, :, 0]
        cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red'])
        im = ax.imshow(diff_binary_img, cmap=cmap_binary, vmin=-1, vmax=1)
        ax.set_title(f'Bin Err: Blue=FN, Red=FP - S. {indices[i]}')
        ax.axis('off')
        output_path = os.path.splitext(save_path)[0] + f'_bin_err_{i + 1}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f'Saved Bin Err map to: {output_path}')
        txt_output_path = os.path.splitext(save_path)[0] + f'_bin_err_{i + 1}.txt'
        np.savetxt(txt_output_path, diff_binary_img, fmt='%.6f')
        print(f'Saved individual Bin Err array to: {txt_output_path}')
        fig, ax = plt.subplots(figsize=(4, 4))
        X_coarse_img = coarse_cropped_np[i, :, :, 0]
        X_Coarse_img_masked = np.where(np.abs(X_coarse_img) > error_threshold, X_coarse_img, np.nan)
        im = ax.imshow(X_Coarse_img_masked, cmap='winter')
        ax.set_title(f'X_Coarse_cropped - S. {indices[i]}')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel('X_Coarse_cropped', rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f'_coarse_cropped_{i + 1}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f'Saved X_Coarse_cropped map to: {output_path}')
        txt_output_path = os.path.splitext(save_path)[0] + f'_coarse_cropped_{i + 1}.txt'
        np.savetxt(txt_output_path, X_Coarse_img_masked, fmt='%.6f')
        print(f'Saved individual X_Coarse_cropped array to: {txt_output_path}')
        fig, ax = plt.subplots(figsize=(4, 4))
        pred_np_im = pred_np[i, :, :, 0]
        pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im, np.nan)
        im = ax.imshow(pred_np_masked, cmap='winter')
        ax.set_title(f'UNet Prediction - S. {indices[i]}')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel('Prediction', rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f'_pred_{i + 1}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f'Saved UNet prediction map to: {output_path}')
        txt_output_path = os.path.splitext(save_path)[0] + f'_pred_{i + 1}.txt'
        np.savetxt(txt_output_path, pred_np_masked, fmt='%.6f')
        print(f'Saved individual UNet prediction array to: {txt_output_path}')
    return pred_np


def scatter_plot_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', savepath='scatter_plot_sim_vs_pred.png'):
    """Create a density scatter plot comparing simulated and predicted values."""
    sim_points = np.array(sim_points).flatten()
    pred_points = np.array(pred_points).flatten()
    sim_points = np.nan_to_num(sim_points, nan=0.0)
    pred_points = np.nan_to_num(pred_points, nan=0.0)
    if len(sim_points) == 0:
        print('WARNING: Input arrays are empty.')
        return
    min_val = min(sim_points.min(), pred_points.min())
    max_val = max(sim_points.max(), pred_points.max())
    plt.figure(figsize=(8, 8))
    hb = plt.hexbin(pred_points, sim_points, gridsize=200, cmap='viridis', mincnt=1, bins='log')
    plt.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--')
    plt.xlabel(f'Predicted {variable} ({units})', fontsize=18)
    plt.ylabel(f'Simulated {variable} ({units})', fontsize=18)
    plt.grid(False)
    x_min = round(pred_points.min(), 1)
    x_max = round(pred_points.max(), 1)
    y_min = round(sim_points.min(), 1)
    y_max = round(sim_points.max(), 1)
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
    x_ticks_full = np.unique(np.append(x_ticks, [x_min, x_max]))
    y_ticks_full = np.unique(np.append(y_ticks, [y_min, y_max]))
    plt.xticks(x_ticks_full, fontsize=18)
    plt.yticks(y_ticks_full, fontsize=18)
    rho, _ = pearsonr(sim_points, pred_points)
    rmse = np.sqrt(np.mean((sim_points - pred_points) ** 2))
    plt.text(x_min + 0.05 * (x_max - x_min), y_max - 0.05 * (y_max - y_min), f'$\\rho$ = {rho:.3f}\nRMSE = {rmse:.3f}', fontsize=18, verticalalignment='top', horizontalalignment='left')
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    ax = plt.gca()
    cb_ax = inset_axes(ax, width='4%', height='20%', loc='lower right', borderpad=4)
    cbar = plt.colorbar(hb, cax=cb_ax)
    cbar.ax.set_title('Density', fontsize=12, fontweight='bold', pad=10)
    cbar.ax.text(-0.9, 0, 'Low', va='bottom', ha='right', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.text(-0.9, 1, 'High', va='top', ha='right', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.tick_params(labelsize=8)
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300, bbox_inches='tight')
    print(f'Plot saved to: {savepath}')
    plt.close()


def histogram_errors_plot_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', savepath='histogram_errors_plot_sim_vs_pred.png'):
    """Create linear and logarithmic histograms of prediction errors."""
    sim_points = np.ravel(sim_points)
    pred_points = np.ravel(pred_points)
    sim_points = np.nan_to_num(sim_points, nan=0.0)
    pred_points = np.nan_to_num(pred_points, nan=0.0)
    if len(sim_points) == 0:
        print('WARNING: No valid points are available for plotting.')
        return
    errors = sim_points - pred_points
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    rmse = np.sqrt(np.mean(np.square(errors)))
    max_abs_err = np.max(np.abs(errors))
    if max_abs_err == 0:
        max_abs_err = 1.0
    bins_edges = np.linspace(-max_abs_err, max_abs_err, 52)
    textstr = '\n'.join((f'RMSE = {rmse:.3f}', f'Mean = {mean_error:.3f}', f'Std  = {std_error:.3f}', f'N    = {len(errors)}'))
    base_name, ext = os.path.splitext(savepath)
    configs = [(False, savepath), (True, f'{base_name}_logscale{ext}')]
    for is_log, current_savepath in configs:
        plt.figure(figsize=(10, 6))
        plt.hist(errors, bins=bins_edges, color='skyblue', edgecolor='black', alpha=0.7, zorder=3, log=is_log)
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error', zorder=4)
        plt.axvline(x=mean_error, color='green', linestyle=':', linewidth=2, label='Mean Error', zorder=4)
        scale_label = ' (Log Scale)' if is_log else ''
        plt.xlabel(f'Error ({variable} in {units}) [Sim - Pred]', fontsize=14)
        plt.ylabel(f'Frequency{scale_label}', fontsize=14)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        if is_log:
            plt.grid(True, which='both', ls='-', alpha=0.2, zorder=0)
        else:
            plt.grid(axis='y', alpha=0.5, linestyle='--', zorder=0)
        plt.legend(fontsize=12)
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax = plt.gca()
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=14, verticalalignment='top', horizontalalignment='right', bbox=props)
        os.makedirs(os.path.dirname(current_savepath), exist_ok=True)
        plt.savefig(current_savepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'Plot saved: {current_savepath}')


def confusion_matrix_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', limits=[0.0, 0.1, 0.5, 1.0], savepath='confusion_matrix_sim_vs_pred.png'):
    """Create a binned confusion matrix between simulated and predicted values."""
    extended_limits = limits + [max(sim_points.max(), pred_points.max()) + 1]
    bins = len(extended_limits) - 1
    conf_matrix, x_edges, y_edges = np.histogram2d(sim_points, pred_points, bins=[extended_limits, extended_limits])
    conf_matrix_freq = conf_matrix / conf_matrix.sum()
    plt.figure(figsize=(8, 8))
    colors = ['white', '#deebf7', '#9ecae1', '#3182bd', '#08519c']
    n_bins = 256
    cmap = mcolors.LinearSegmentedColormap.from_list('custom_blues', colors, N=n_bins)
    norm = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=conf_matrix_freq.max())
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


def plot_wet_area_vs_time(wet_areas_sim: np.ndarray, wet_areas_pred: np.ndarray, wet_areas_int: np.ndarray, times: np.ndarray, variable='Depth', units='m', limits=[0.1, 0.5, 1.0], savepath='wet_area_vs_time.png'):
    """Plot flooded area evolution over time for multiple depth ranges."""
    n_ranges = len(limits)
    datasets = [wet_areas_sim, wet_areas_pred, wet_areas_int]
    dataset_names = ['Sim', 'Pred', 'Int']
    for i, dataset in enumerate(datasets):
        if dataset.shape[0] != n_ranges:
            raise ValueError(f'{dataset_names[i]} must have {n_ranges} rows (ranges), but has {dataset.shape[0]}')
        if len(times) != dataset.shape[1]:
            raise ValueError(f'times must have {dataset.shape[1]} entries for {dataset_names[i]}, but has {len(times)}')
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#77E5E9', '#391BE0', '#030207', '#A51392', '#460246']
    colors = colors[:n_ranges]
    depth_labels = []
    for i in range(n_ranges):
        if i == n_ranges - 1:
            depth_labels.append(f'> {limits[-1]} {units}')
        else:
            depth_labels.append(f'{limits[i]} - {limits[i + 1]} {units}')
    methodologies = [('Sim.', wet_areas_sim, '-', 2.0), ('Pred.', wet_areas_pred, '--', 2.0), ('Int.', wet_areas_int, ':', 2.0)]
    for method_name, data, line_style, line_width in methodologies:
        for i in range(n_ranges):
            ax.plot(times, data[i], color=colors[i], linestyle=line_style, linewidth=line_width, alpha=0.9)
    legend_elements = []
    legend_elements.append(Rectangle((0, 0), 1, 1, fc='none', ec='none', alpha=0, label=f'{variable} ({units})'))
    for i in range(n_ranges):
        legend_elements.append(Line2D([0], [0], color=colors[i], linestyle='-', linewidth=3, label=depth_labels[i]))
    legend_elements.append(Rectangle((5, 0), 1, 1, fc='none', ec='none', alpha=0, label=f''))
    for method_name, _, line_style, line_width in methodologies:
        legend_elements.append(Line2D([0], [0], color='black', linestyle=line_style, linewidth=line_width, label=method_name))
    ax.legend(handles=legend_elements, loc='upper left', frameon=True, fancybox=True, shadow=True, ncol=2, bbox_to_anchor=(0.02, 0.98), fontsize=14)
    ax.set_xlabel('Time (h)', fontsize=14)
    ax.set_ylabel('Area (km2)', fontsize=14)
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
    print(f'Comparative plot saved to: {savepath}')


def compute_wet_area(image, cellsize, limits=[0.1, 0.5, 1.0]):
    """Compute wet area in square kilometers for selected value ranges."""
    if image.ndim != 2:
        raise ValueError('The image must be a 2D array')
    if cellsize <= 0:
        raise ValueError('cellsize must be a positive value')
    n_ranges = len(limits)
    areas = np.zeros(n_ranges)
    cell_area_km2 = cellsize * cellsize / 1000000
    for i in range(n_ranges):
        if i == n_ranges - 1:
            mask = image >= limits[i]
        else:
            mask = (image >= limits[i]) & (image < limits[i + 1])
        num_cells = np.sum(mask)
        areas[i] = num_cells * cell_area_km2
    return areas


def reduce_metrics(metrics_tuple, n_batches=1, has_loss=True):
    """Convert a tuple of metric sums into a dictionary of averaged metrics.

    The tuple layout matches the return values of evaluate_model: the model
    tuple starts with the loss sum (has_loss=True), while the subgrid and
    bicubic tuples do not (has_loss=False).
    """
    it = iter(metrics_tuple)
    loss_sum = next(it) if has_loss else 0.0
    (sum_sq, sum_abs, count_total, sum_sq_masked, sum_abs_masked, count_masked,
     vol_err_sum, vol_count, TP, FP, FN) = it
    return {
        "loss": loss_sum / max(1, n_batches) if has_loss else None,
        "mse": sum_sq / max(1, count_total),
        "mae": sum_abs / max(1, count_total),
        "masked_mse": sum_sq_masked / max(1, count_masked),
        "masked_mae": sum_abs_masked / max(1, count_masked),
        "vol_err": vol_err_sum / max(1, vol_count) * 100,
        "far": FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0,
        "hit": TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0,
        "csi": TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0,
    }


def print_metrics_table(title, model_m, subgrid_m, bicubic_m, threshold):
    """Print a comparison table of averaged metrics for the UNet, subgrid and bicubic methods."""
    print("\n" + "=" * 65)
    print(" " * 22 + title)
    print("=" * 65)
    print(f"{'Metric':<20} | {'UNet Model':^12} | {'Subgrid':^12} | {'Bicubic':^12}")
    print("-" * 65)
    print(f"{'Loss (Model Only)':<20} | {model_m['loss']:^12.6f} | {'N/A':^12} | {'N/A':^12}")
    print(f"{'MSE':<20} | {model_m['mse']:^12.6f} | {subgrid_m['mse']:^12.6f} | {bicubic_m['mse']:^12.6f}")
    print(f"{'MAE':<20} | {model_m['mae']:^12.6f} | {subgrid_m['mae']:^12.6f} | {bicubic_m['mae']:^12.6f}")
    print(f"{'Masked MSE':<20} | {model_m['masked_mse']:^12.6f} | {subgrid_m['masked_mse']:^12.6f} | {bicubic_m['masked_mse']:^12.6f}")
    print(f"{'Masked MAE':<20} | {model_m['masked_mae']:^12.6f} | {subgrid_m['masked_mae']:^12.6f} | {bicubic_m['masked_mae']:^12.6f}")
    print(f"{'Volume Rel Err (%)':<20} | {model_m['vol_err']:^12.2f} | {subgrid_m['vol_err']:^12.2f} | {bicubic_m['vol_err']:^12.2f}")
    print("-" * 65)
    print(f"Metrics for threshold {threshold} (HIT, FAR and CSI pooled over all pixels and samples):")
    print(f"{'HIT (%)':<20} | {model_m['hit']:^12.2f} | {subgrid_m['hit']:^12.2f} | {bicubic_m['hit']:^12.2f}")
    print(f"{'FAR (%)':<20} | {model_m['far']:^12.2f} | {subgrid_m['far']:^12.2f} | {bicubic_m['far']:^12.2f}")
    print(f"{'CSI (%)':<20} | {model_m['csi']:^12.2f} | {subgrid_m['csi']:^12.2f} | {bicubic_m['csi']:^12.2f}")
    print("=" * 65 + "\n")
