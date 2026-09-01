"""PyTorch models, losses, training, and evaluation utilities for U-Net flood downscaling."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.distributed as dist
import numpy as np
import random
import matplotlib.pyplot as plt
import math
import os
import pickle
import time

# Batch size used for evaluation loaders. It only affects speed/memory, not
# metric values, but the returned batch count depends on it.
EVALUATION_BATCH_SIZE = 8

# Custom neural-network layers
class ResizeWithBicubic(nn.Module):
    """Upsamples NHWC tensors to a target size using bicubic interpolation."""
    def __init__(self, target_height, target_width):
        """Stores the target output dimensions."""
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width

    def forward(self, inputs):
        """Resizes an NHWC tensor and clamps negative values to zero."""
        inputs = inputs.permute(0, 3, 1, 2) # Convert NHWC tensors to NCHW for PyTorch interpolation.
        out = F.interpolate(inputs, size=(self.target_height, self.target_width), mode='bicubic', align_corners=False)
        # Bicubic interpolation may produce small negative depths from non-negative inputs.
        out = torch.clamp(out, min=0.0)
        out = out.permute(0, 2, 3, 1) # Return to NHWC layout.
        return out

class ResizeWithClassicalSubGrid(nn.Module):
    """Analytical subgrid downscaling layer based on level filling."""
    def __init__(self, target_height, target_width):
        """Stores the target fine-grid dimensions."""
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width

    def _forward_single(self, coarse_depth, fine_dem):
        """Applies single-cell subgrid filling with padding when needed."""
        B_fine, H_f_target, W_f_target, C_fine = fine_dem.shape
        B_coarse, H_c, W_c, C_coarse = coarse_depth.shape
        assert C_fine == 1 and C_coarse == 1
        assert B_coarse == B_fine
        scale_h = math.ceil(H_f_target / H_c)
        scale_w = math.ceil(W_f_target / W_c)
        H_f_needed = H_c * scale_h
        W_f_needed = W_c * scale_w
        pad_h = H_f_needed - H_f_target
        pad_w = W_f_needed - W_f_target
        if pad_h > 0 or pad_w > 0:
            # F.pad uses (left, right, top, bottom) order.
            fine_dem_padded = F.pad(fine_dem.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode='replicate').permute(0, 2, 3, 1)
        else:
            fine_dem_padded = fine_dem

        N_sq = float(scale_h * scale_w)

        coarse_depth_nchw = coarse_depth.permute(0, 3, 1, 2)
        fine_dem_nchw = fine_dem_padded.permute(0, 3, 1, 2)

        coarse_depth_flat = coarse_depth_nchw.squeeze(1)
        V_target_flat = coarse_depth_flat * N_sq

        fine_dem_unfolded = fine_dem_nchw.unfold(2, scale_h, scale_h).unfold(3, scale_w, scale_w)
        z_blocks = fine_dem_unfolded.permute(0, 2, 3, 1, 4, 5).reshape(B_coarse, H_c, W_c, -1)

        # Solve the level-filling problem.
        sorted_z, _ = torch.sort(z_blocks, dim=-1)
        z_diffs = sorted_z[..., 1:] - sorted_z[..., :-1]
        multipliers = torch.arange(1, N_sq, device=z_blocks.device, dtype=z_blocks.dtype)
        incremental_volumes = z_diffs * multipliers
        cumulative_volumes = torch.cumsum(incremental_volumes, dim=-1)
        cumulative_volumes = torch.cat([torch.zeros_like(V_target_flat.unsqueeze(-1)), cumulative_volumes], dim=-1)
        k = torch.sum(V_target_flat.unsqueeze(-1) > cumulative_volumes, dim=-1).clamp(min=1)
        k_idx = (k - 1).unsqueeze(-1)
        base_wse = torch.gather(sorted_z, -1, k_idx).squeeze(-1)
        volume_at_base = torch.gather(cumulative_volumes, -1, k_idx).squeeze(-1)
        remaining_volume = V_target_flat - volume_at_base
        additional_height = remaining_volume / k.float()
        final_wse = base_wse + additional_height

        # Convert water-surface elevation back to depth.
        final_depths_blocks = torch.clamp(final_wse.unsqueeze(-1) - z_blocks, min=0)
        final_depths_unfolded = final_depths_blocks.view(B_coarse, H_c, W_c, scale_h, scale_w)
        out_nchw = final_depths_unfolded.permute(0, 1, 3, 2, 4).contiguous().view(B_fine, 1, H_f_needed, W_f_needed)
        out = out_nchw.permute(0, 2, 3, 1)
        if pad_h > 0 or pad_w > 0: # Crop to the requested target size.
            out = out[:, :H_f_target, :W_f_target, :]

        return out

    def forward(self, coarse_depth, fine_dem, group_size_rows, group_size_cols):
        """Applies grouped or single-cell subgrid filling to the input depth field."""
        H_c, W_c = coarse_depth.shape[1], coarse_depth.shape[2]
        H_f, W_f = fine_dem.shape[1], fine_dem.shape[2]

        # multiples of coarse dimensions. The single-cell method handles padding.
        if (H_f % H_c != 0) or (W_f % W_c != 0) or (group_size_rows == 1 and group_size_cols == 1):
            return self._forward_single(coarse_depth, fine_dem)

        # Define the largest grouped region.
        B, H_f, W_f, _ = fine_dem.shape
        _, H_c, W_c, _ = coarse_depth.shape
        scale_h = H_f // H_c
        scale_w = W_f // W_c

        # Compute the largest region that can be processed with grouped coarse cells.
        H_c_main = (H_c // group_size_rows) * group_size_rows
        W_c_main = (W_c // group_size_cols) * group_size_cols
        H_f_main = H_c_main * scale_h
        W_f_main = W_c_main * scale_w

        final_output = torch.zeros_like(fine_dem)

        # Process the grouped main block.
        if H_c_main > 0 and W_c_main > 0:
            coarse_main = coarse_depth[:, :H_c_main, :W_c_main, :]
            fine_main = fine_dem[:, :H_f_main, :W_f_main, :]

            coarse_main_nchw = coarse_main.permute(0, 3, 1, 2)
            fine_main_nchw = fine_main.permute(0, 3, 1, 2)

            # Average coarse depths over rectangular grouped blocks.
            avg_coarse_depth = F.avg_pool2d(
                coarse_main_nchw,
                kernel_size=(group_size_rows, group_size_cols),
                stride=(group_size_rows, group_size_cols)
            )

            H_g, W_g = avg_coarse_depth.shape[2], avg_coarse_depth.shape[3]
            group_scale_h = group_size_rows * scale_h
            group_scale_w = group_size_cols * scale_w
            N_sq_grouped = float(group_scale_h * group_scale_w)

            V_target_flat = avg_coarse_depth.squeeze(1) * N_sq_grouped

            # Extract fine DEM values for each grouped block.
            fine_dem_unfolded = fine_main_nchw.unfold(2, group_scale_h, group_scale_h).unfold(3, group_scale_w, group_scale_w)
            z_blocks = fine_dem_unfolded.permute(0, 2, 3, 1, 4, 5).reshape(B, H_g, W_g, -1)

            # Apply the level-filling solver to grouped blocks.
            sorted_z, _ = torch.sort(z_blocks, dim=-1)
            z_diffs = sorted_z[..., 1:] - sorted_z[..., :-1]
            multipliers = torch.arange(1, N_sq_grouped, device=z_blocks.device, dtype=z_blocks.dtype)
            incremental_volumes = z_diffs * multipliers
            cumulative_volumes = torch.cumsum(incremental_volumes, dim=-1)
            cumulative_volumes = torch.cat([torch.zeros_like(V_target_flat.unsqueeze(-1)), cumulative_volumes], dim=-1)
            k = torch.sum(V_target_flat.unsqueeze(-1) > cumulative_volumes, dim=-1).clamp(min=1)
            k_idx = (k - 1).unsqueeze(-1)
            base_wse = torch.gather(sorted_z, -1, k_idx).squeeze(-1)
            volume_at_base = torch.gather(cumulative_volumes, -1, k_idx).squeeze(-1)
            remaining_volume = V_target_flat - volume_at_base
            additional_height = remaining_volume / k.float()
            final_wse = base_wse + additional_height

            # Reshape grouped-block depths back to the fine grid.
            final_depths_blocks = torch.clamp(final_wse.unsqueeze(-1) - z_blocks, min=0)
            final_depths_unfolded = final_depths_blocks.view(B, H_g, W_g, group_scale_h, group_scale_w)
            out_nchw = final_depths_unfolded.permute(0, 1, 3, 2, 4).contiguous().view(B, 1, H_f_main, W_f_main)

            final_output[:, :H_f_main, :W_f_main, :] = out_nchw.permute(0, 2, 3, 1)

        # Process remaining edge regions.
        rem_H = H_c - H_c_main
        rem_W = W_c - W_c_main

        # Right-side remaining columns.
        if rem_W > 0:
            coarse_rem_W = coarse_depth[:, :H_c_main, W_c_main:, :]
            fine_rem_W = fine_dem[:, :H_f_main, W_f_main:, :]
            if coarse_rem_W.numel() > 0:
                rem_output_W = self.forward(coarse_rem_W, fine_rem_W, group_size_rows, rem_W)
                final_output[:, :H_f_main, W_f_main:, :] = rem_output_W

        # Bottom remaining rows.
        if rem_H > 0:
            coarse_rem_H = coarse_depth[:, H_c_main:, :W_c_main, :]
            fine_rem_H = fine_dem[:, H_f_main:, :W_f_main, :]
            if coarse_rem_H.numel() > 0:
                rem_output_H = self.forward(coarse_rem_H, fine_rem_H, rem_H, group_size_cols)
                final_output[:, H_f_main:, :W_f_main, :] = rem_output_H

        # Bottom-right remaining corner.
        if rem_H > 0 and rem_W > 0:
            coarse_rem_corner = coarse_depth[:, H_c_main:, W_c_main:, :]
            fine_rem_corner = fine_dem[:, H_f_main:, W_f_main:, :]
            if coarse_rem_corner.numel() > 0:
                rem_output_corner = self.forward(coarse_rem_corner, fine_rem_corner, rem_H, rem_W)
                final_output[:, H_f_main:, W_f_main:, :] = rem_output_corner

        return final_output

class CropAndConcat(nn.Module):
    """Center-crops the encoder tensor and concatenates it with the decoder tensor."""
    def __init__(self):
        """Initializes the crop-and-concatenate layer."""
        super().__init__()

    def forward(self, x1, x2):
        """Center-crops the encoder tensor and concatenates it with the decoder tensor."""
        # x1: encoder tensor; x2: decoder tensor.
        x2_shape = x2.shape
        x1_shape = x1.shape

        height_diff = x1_shape[2] - x2_shape[2] # H1 - H2
        width_diff = x1_shape[3] - x2_shape[3]  # W1 - W2

        # Split the crop evenly across both sides.
        crop_top = height_diff // 2
        crop_left = width_diff // 2

        # Center-crop the encoder tensor if needed.
        if height_diff > 0 or width_diff > 0:
            x1_cropped = x1[:, :, crop_top:crop_top + x2_shape[2],
                                 crop_left:crop_left + x2_shape[3]]
        else:
            x1_cropped = x1 # No cropping is needed.

        # Concatenate along the channel dimension.
        return torch.cat([x1_cropped, x2], dim=1)

def init_weights_relu(m):
    """Applies He initialization for ReLU-based layers."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def init_weights_final_relu(m):
    """Initializes the final ReLU output layer."""
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 1.0)  # Shift outputs into ReLU's active region.

def init_weights_leaky_relu(m, negative_slope=0.01):
    """Applies He initialization for LeakyReLU-based layers."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu', a=negative_slope)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class ResUnit(nn.Module):
    """Residual unit with He initialization and ReLU activations."""
    def __init__(self, C_in, C_out, name_prefix='res_unit'):
        """Builds the residual convolutional block."""
        super().__init__()
        self.name_prefix = name_prefix

        self.shortcut_conv = nn.Conv2d(C_in, C_out, kernel_size=1, stride=1, padding=0)

        self.bn1 = nn.BatchNorm2d(C_in)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(C_in, C_out, kernel_size=3, stride=1, padding=0)

        self.bn2 = nn.BatchNorm2d(C_out)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(C_out, C_out, kernel_size=3, stride=1, padding=0)

        # Initialize convolutional layers.
        self.apply(init_weights_relu)

    def forward(self, x):
        """Runs the residual block forward pass."""
        x_input = x # Residual branch.

        shortcut = self.shortcut_conv(x_input)

        # Match the shortcut size to the main path.
        target_h = x_input.shape[2] - 4
        target_w = x_input.shape[3] - 4

        sh_h_diff = shortcut.shape[2] - target_h
        sh_w_diff = shortcut.shape[3] - target_w

        sh_crop_top = sh_h_diff // 2
        sh_crop_bottom = sh_h_diff - sh_crop_top
        sh_crop_left = sh_w_diff // 2
        sh_crop_right = sh_w_diff - sh_crop_left

        shortcut_cropped = shortcut[:, :, sh_crop_top : shortcut.shape[2] - sh_crop_bottom,
                                        sh_crop_left : shortcut.shape[3] - sh_crop_right]

        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv1(x)

        x = self.bn2(x)
        x = self.relu2(x)
        x = self.conv2(x)

        x = x + shortcut_cropped
        return x

# U-Net model with three resolution levels
class UNetWithTopographicFeatures3(nn.Module):
    """Three-level U-Net using bicubic upsampling of the coarse hydraulic input."""
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None):
        """Builds the three-level U-Net architecture."""
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features

        # Input channels after combining depth and topographic features.
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3')

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2')

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1')

        # Initialize convolutional layers.
        self.apply(init_weights_relu)

        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1, stride=1, padding=0)

        if 'leaky' in last_activation_function.lower():
            alpha = alpha_for_leaky_relu
            self.final_conv.apply(lambda m: init_weights_leaky_relu(m, negative_slope=alpha))
            self.output_activation = nn.LeakyReLU(negative_slope=alpha)
        elif 'relu' in last_activation_function.lower():
            self.final_conv.apply(init_weights_final_relu)
            self.output_activation = nn.ReLU()
        elif 'none' in last_activation_function.lower() or last_activation_function is None:
            self.output_activation = nn.Identity()
        elif 'sigmoid' in last_activation_function.lower():
            self.output_activation = nn.Sigmoid()
        elif 'tanh' in last_activation_function.lower():
            self.output_activation = nn.Tanh()
        elif 'softplus' in last_activation_function.lower():
            self.output_activation = nn.Softplus()
        else:
            raise ValueError(f"Unsupported activation function: {last_activation_function}")

    def forward(self, coarse_input, fine_topographical_input):
        """Predicts fine-grid depth from coarse depth and topographic features."""

        # Upsample the coarse input to the fine-grid size.

        fine_grid_height = fine_topographical_input.shape[1]
        fine_grid_width = fine_topographical_input.shape[2]
        bicubic_resizer = ResizeWithBicubic(fine_grid_height, fine_grid_width).to(coarse_input.device)
        coarse_input_interpolated_nhwc = bicubic_resizer(coarse_input)

        coarse_input_interpolated_nchw = coarse_input_interpolated_nhwc.permute(0, 3, 1, 2)
        fine_topographical_input_nchw = fine_topographical_input.permute(0, 3, 1, 2)

        # Combine hydraulic and topographic inputs.
        input_concatenated = torch.cat([coarse_input_interpolated_nchw, fine_topographical_input_nchw], dim=1)

        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)
        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)
        enc_res3 = self.enc_res3(pool2)
        pool3 = self.pool3(enc_res3)

        bottleneck = self.bottleneck(pool3)

        up3 = self.up3(bottleneck)
        merge3 = self.crop_concat3(enc_res3, up3)
        dec_res3 = self.dec_res3(merge3)
        up2 = self.up2(dec_res3)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)
        up1 = self.up1(dec_res2)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        output = self.final_conv(dec_res1)
        output = self.output_activation(output)

        # Return predictions in NHWC layout.

        output = output.permute(0, 2, 3, 1)
        return output

# U-Net model with three resolution levels and subgrid initialization
class UNetWithTopographicFeatures3_SG(nn.Module):
    """Three-level U-Net using classical subgrid initialization of the coarse input."""
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None, group_size_rows=1, group_size_cols=1):
        """Builds the three-level U-Net with subgrid initialization."""
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features
        self.group_size_rows = group_size_rows
        self.group_size_cols = group_size_cols

        # Input channels after combining depth and topographic features.
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3')

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2')

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1')

        # Initialize convolutional layers.
        self.apply(init_weights_relu)

        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1, stride=1, padding=0)

        if 'leaky' in last_activation_function.lower():
            alpha = alpha_for_leaky_relu
            self.final_conv.apply(lambda m: init_weights_leaky_relu(m, negative_slope=alpha))
            self.output_activation = nn.LeakyReLU(negative_slope=alpha)
        elif 'relu' in last_activation_function.lower():
            self.final_conv.apply(init_weights_final_relu)
            self.output_activation = nn.ReLU()
        elif 'none' in last_activation_function.lower() or last_activation_function is None:
            self.output_activation = nn.Identity()
        elif 'sigmoid' in last_activation_function.lower():
            self.output_activation = nn.Sigmoid()
        elif 'tanh' in last_activation_function.lower():
            self.output_activation = nn.Tanh()
        elif 'softplus' in last_activation_function.lower():
            self.output_activation = nn.Softplus()
        else:
            raise ValueError(f"Unsupported activation function for last layer of the UNet: {last_activation_function}")

    def forward(self, coarse_input, fine_topographical_inputs):
        """Predicts fine-grid depth using subgrid-initialized hydraulic input."""

        # Initialize the fine-grid depth using the classical subgrid method.
        fine_grid_height = fine_topographical_inputs.shape[1]
        fine_grid_width = fine_topographical_inputs.shape[2]
        subgrid_resizer = ResizeWithClassicalSubGrid(fine_grid_height, fine_grid_width).to(coarse_input.device)
        coarse_input_interpolated_nhwc = subgrid_resizer(coarse_input, fine_topographical_inputs[:,:,:,:1], group_size_rows=self.group_size_rows, group_size_cols=self.group_size_cols)  # Only the first topographic channel is used as DEM.

        coarse_input_interpolated_nchw = coarse_input_interpolated_nhwc.permute(0, 3, 1, 2)
        fine_topographical_inputs_nchw = fine_topographical_inputs.permute(0, 3, 1, 2)

        # Combine hydraulic and topographic inputs.
        input_concatenated = torch.cat([coarse_input_interpolated_nchw, fine_topographical_inputs_nchw], dim=1)

        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)
        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)
        enc_res3 = self.enc_res3(pool2)
        pool3 = self.pool3(enc_res3)

        bottleneck = self.bottleneck(pool3)

        up3 = self.up3(bottleneck)
        merge3 = self.crop_concat3(enc_res3, up3)
        dec_res3 = self.dec_res3(merge3)
        up2 = self.up2(dec_res3)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)
        up1 = self.up1(dec_res2)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        output = self.final_conv(dec_res1)
        output = self.output_activation(output)

        # Return predictions in NHWC layout.

        output = output.permute(0, 2, 3, 1)
        return output

# U-Net model with two resolution levels
class UNetWithTopographicFeatures2(nn.Module):
    """Two-level U-Net using bicubic upsampling of the coarse hydraulic input."""
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None):
        """Builds the two-level U-Net architecture."""
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features

        # Input channels after combining depth and topographic features.

        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.bottleneck = ResUnit(128, 256, 'bottleneck_res')

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2')

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1')

        # Initialize convolutional layers.
        self.apply(init_weights_relu)

        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1, stride=1, padding=0)

        if 'leaky' in last_activation_function.lower():
            alpha = alpha_for_leaky_relu
            self.final_conv.apply(lambda m: init_weights_leaky_relu(m, negative_slope=alpha))
            self.output_activation = nn.LeakyReLU(negative_slope=alpha)
        elif 'relu' in last_activation_function.lower():
            self.final_conv.apply(init_weights_final_relu)
            self.output_activation = nn.ReLU()
        elif 'sigmoid' in last_activation_function.lower():
            self.output_activation = nn.Sigmoid()
        elif 'tanh' in last_activation_function.lower():
            self.output_activation = nn.Tanh()
        else:
            raise ValueError(f"Unsupported activation function: {last_activation_function}")

    def forward(self, coarse_input, fine_topographical_input):
        """Predicts fine-grid depth with the two-level U-Net."""
        # Convert inputs from NHWC to NCHW.
        coarse_input = coarse_input.permute(0, 3, 1, 2)
        fine_topographical_input = fine_topographical_input.permute(0, 3, 1, 2)

        fine_grid_height = fine_topographical_input.shape[2]
        fine_grid_width = fine_topographical_input.shape[3]
        coarse_input_interpolated = F.interpolate(coarse_input,
                                                  size=(fine_grid_height, fine_grid_width),
                                                  mode='bicubic', align_corners=False)

        # Combine hydraulic and topographic inputs.
        input_concatenated = torch.cat([coarse_input_interpolated, fine_topographical_input], dim=1)

        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)

        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)

        bottleneck = self.bottleneck(pool2)

        up2 = self.up2(bottleneck)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)

        up1 = self.up1(dec_res2)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        output = self.final_conv(dec_res1)
        output = self.output_activation(output)

        # Return predictions in NHWC layout.

        output = output.permute(0, 2, 3, 1)

        return output

class MAEMassConservationAndWetDryLoss(nn.Module):
    """Combines MAE, mass-conservation, and wet/dry penalties."""
    def __init__(self, alpha_mass=1.0, alpha_dry=1.0, threshold=1e-3, eps=1e-3, normalize_mass=True):
        """Stores weights and thresholds for the combined loss."""
        super(MAEMassConservationAndWetDryLoss, self).__init__()
        self.alpha_mass = alpha_mass
        self.alpha_dry = alpha_dry
        self.threshold = threshold
        self.eps = eps
        self.normalize_mass = normalize_mass

    def forward(self, y_pred, y_true):
        """Computes the combined wet/dry and mass-conservation loss."""
        wet_mask = (y_true >= self.threshold).float()
        dry_mask = (y_true < self.threshold).float()
        N_wet = torch.sum(wet_mask)
        N_dry = torch.sum(dry_mask)
        abs_err = torch.abs(y_true - y_pred)
        wet_loss = torch.sum(abs_err * wet_mask) / max(1, N_wet)
        dry_loss = torch.sum(abs_err * dry_mask) / max(1, N_dry)
        wet_dry_loss = wet_loss + self.alpha_dry * dry_loss

        mass_diff = torch.sum(y_pred) - torch.sum(y_true)
        if self.normalize_mass:
            mass_loss = torch.abs(mass_diff) / y_true.numel()
        else:
            mass_loss = torch.abs(mass_diff)

        total_loss = wet_dry_loss + self.alpha_mass * mass_loss
        return total_loss

class SoftCSILoss(nn.Module):
    """Soft critical-success-index loss for differentiable wet-area matching."""
    def __init__(self, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """Stores parameters for the differentiable SoftCSI loss."""
        super(SoftCSILoss, self).__init__()
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        """Computes the differentiable SoftCSI loss."""
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes do not match: pred={y_pred.shape}, true={y_true.shape}")

        # Flatten
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        # Convert to flood probability using a smoothed sigmoid
        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        return 1.0 - soft_csi

class MAESoftCSILoss(nn.Module):
    """Combines MAE with a SoftCSI wet-area loss term."""
    def __init__(self, alpha_softcsi=1.0, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """Stores parameters for the MAE plus SoftCSI loss."""
        super(MAESoftCSILoss, self).__init__()
        self.alpha_softcsi = alpha_softcsi
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        """Computes the MAE plus SoftCSI loss."""
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes do not match when computing the loss: pred={y_pred.shape}, true={y_true.shape}")

        mae_loss = torch.mean(torch.abs(y_pred - y_true))

        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        softcsi_loss = 1.0 - soft_csi

        total_loss = mae_loss + self.alpha_softcsi * softcsi_loss
        return total_loss

class MSESoftCSILoss(nn.Module):
    """Combines MSE with a SoftCSI wet-area loss term."""
    def __init__(self, alpha_softcsi=1.0, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """Stores parameters for the MSE plus SoftCSI loss."""
        super(MSESoftCSILoss, self).__init__()
        self.alpha_softcsi = alpha_softcsi
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        """Computes the MSE plus SoftCSI loss."""
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes do not match for calculation of Loss: pred={y_pred.shape}, true={y_true.shape}")

        mse_loss = F.mse_loss(y_pred, y_true, reduction='mean')

        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        softcsi_loss = 1.0 - soft_csi

        total_loss = mse_loss + self.alpha_softcsi * softcsi_loss
        return total_loss

class MAEMSELoss(nn.Module):
    """Combines MAE and MSE losses."""
    def __init__(self, omega_mse=1.0):
        """Stores the MSE weighting factor."""
        super(MAEMSELoss, self).__init__()
        self.omega_mse = omega_mse

    def forward(self, y_pred, y_true):
        """Computes the weighted MAE-MSE loss."""
        mae_loss = F.l1_loss(y_pred, y_true, reduction='mean')
        mse_loss = F.mse_loss(y_pred, y_true, reduction='mean')
        total_loss = mae_loss + self.omega_mse * mse_loss
        return total_loss

def set_seed(seed):
    """Sets random seeds and deterministic options for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

def seed_worker(worker_id):
    """Seeds DataLoader worker processes reproducibly."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def train_unet(
    model, optimizer, criterion,
    X_train, y_train, X_val, y_val,
    z_fine_train, z_fine_val,
    total_pixels_to_crop_on_each_dim,
    error_threshold=0.001,
    clip_value_min=None, clip_value_max=None,
    log1p_exp1m_transform=False,
    epochs=50, batch_size=32, early_stopping_patience=10,
    model_save_path='best_unet_model_pytorch.pth',
    device='cpu',
    y_min=None, y_max=None,
    MASK_FINE_MAP_TO_THRESHOLD=False,
    world_size=1, rank=0, SEED=42
):
    """
    Trains the U-Net model with learning rate scheduling and early stopping.
    """
    # Keep datasets on CPU and move each batch to the selected device during training.
    X_train_coarse_tensor = X_train[0].cpu()
    X_train_topo_tensor = X_train[1].cpu()
    y_train_tensor = y_train.cpu()
    z_fine_train_tensor = z_fine_train.cpu()
    X_val_coarse_tensor = X_val[0].cpu()
    X_val_topo_tensor = X_val[1].cpu()
    y_val_tensor = y_val.cpu()
    z_fine_val_tensor = z_fine_val.cpu()

    if MASK_FINE_MAP_TO_THRESHOLD:
        assert y_min is not None and y_max is not None, "y_min and y_max are required to apply the threshold in normalized space."
        norm_threshold = (error_threshold - y_min) / (y_max - y_min + 1e-8)  # Convert the physical threshold to normalized space.
        y_train_tensor = torch.where(y_train_tensor < norm_threshold, torch.tensor(0.0, dtype=y_train_tensor.dtype), y_train_tensor)

    g = torch.Generator()
    g.manual_seed(SEED)

    train_dataset = torch.utils.data.TensorDataset(X_train_coarse_tensor, X_train_topo_tensor, y_train_tensor, z_fine_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g, persistent_workers=True, prefetch_factor=2)

    val_dataset = torch.utils.data.TensorDataset(X_val_coarse_tensor, X_val_topo_tensor, y_val_tensor, z_fine_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g, persistent_workers=True, prefetch_factor=2)

    # Track synchronized training and validation metrics.
    best_val_loss = torch.tensor(float('inf')).to(device)
    patience_counter = torch.tensor(0).to(device)
    history = {
        'loss_sync': [], 'val_loss_sync': [],
        'val_denorm_mae_sync': [],
        'lr': []
    }

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.75, patience=5, min_lr=1e-10)

    start_time = time.time()
    if rank == 0:
        print("Starting training...")
        print(f"Training data (rank {rank}): {len(train_dataset)} samples")
        print(f"Validation data (rank {rank}): {len(val_dataset)} samples")
        print(f"Batch size: {batch_size}")
        print(f"Max epochs: {epochs}")
        print(f"Initial learning rate: {optimizer.param_groups[0]['lr']:.9f}")
        print(f"Using device (rank {rank}): {device}")
        print("-" * 50)

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0

        for batch_idx, (coarse_batch, topo_batch, fine_batch, z_fine_batch) in enumerate(train_loader):
            coarse_batch = coarse_batch.to(device, non_blocking=True)
            topo_batch = topo_batch.to(device, non_blocking=True)
            fine_batch = fine_batch.to(device, non_blocking=True)
            z_fine_batch = z_fine_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(coarse_batch, topo_batch)

            # Center-crop targets to match the model output dimensions.
            H_pred, W_pred = outputs.shape[1:3]
            H_true_y, W_true_y = fine_batch.shape[1:3]
            H_true_z, W_true_z = z_fine_batch.shape[1:3]
            crop_h_y = (H_true_y - H_pred) // 2
            crop_w_y = (W_true_y - W_pred) // 2
            crop_h_z = (H_true_z - H_pred) // 2
            crop_w_z = (W_true_z - W_pred) // 2
            fine_batch = fine_batch[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]
            z_fine_batch = z_fine_batch[:, crop_h_z:H_true_z - crop_h_z, crop_w_z:W_true_z - crop_w_z, :]

            # Compute the training loss in normalized space.
            loss = criterion(outputs, fine_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        model.eval()

        val_running_loss = 0.0
        val_running_denorm_mae = 0.0

        with torch.no_grad():
            for batch_idx, (coarse_batch_val, topo_batch_val, fine_batch_val, z_fine_batch_val) in enumerate(val_loader):
                coarse_batch_val = coarse_batch_val.to(device, non_blocking=True)
                topo_batch_val = topo_batch_val.to(device, non_blocking=True)
                fine_batch_val = fine_batch_val.to(device, non_blocking=True)
                z_fine_batch_val = z_fine_batch_val.to(device, non_blocking=True)

                val_outputs = model(coarse_batch_val, topo_batch_val)

                # Center-crop validation targets to match the model output dimensions.
                H_pred, W_pred = val_outputs.shape[1:3]
                H_true_y, W_true_y = fine_batch_val.shape[1:3]
                H_true_z, W_true_z = z_fine_batch_val.shape[1:3]
                crop_h_y = (H_true_y - H_pred) // 2
                crop_w_y = (W_true_y - W_pred) // 2
                crop_h_z = (H_true_z - H_pred) // 2
                crop_w_z = (W_true_z - W_pred) // 2
                fine_batch_val = fine_batch_val[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]
                z_fine_batch_val = z_fine_batch_val[:, crop_h_z:H_true_z - crop_h_z, crop_w_z:W_true_z - crop_w_z, :]

                val_loss = criterion(val_outputs, fine_batch_val)

                # Convert validation outputs back to physical scale when needed.
                val_outputs_denorm = val_outputs
                fine_batch_val_denorm = fine_batch_val
                if y_min is not None and y_max is not None:
                    val_outputs_denorm = val_outputs * (y_max - y_min + 1e-8) + y_min
                    fine_batch_val_denorm = fine_batch_val * (y_max - y_min + 1e-8) + y_min
                if log1p_exp1m_transform:
                    val_outputs_denorm = torch.expm1(val_outputs_denorm)
                    fine_batch_val_denorm = torch.expm1(fine_batch_val_denorm)
                if clip_value_min is not None:
                    val_outputs_denorm = torch.clamp(val_outputs_denorm, min=clip_value_min)
                if clip_value_max is not None:
                    val_outputs_denorm = torch.clamp(val_outputs_denorm, max=clip_value_max)

                val_denorm_mae = F.l1_loss(val_outputs_denorm, fine_batch_val_denorm).item()

                val_running_loss += val_loss.item()
                val_running_denorm_mae += val_denorm_mae

        avg_val_loss = val_running_loss / len(val_loader)
        avg_val_denorm_mae = val_running_denorm_mae / len(val_loader)

        # Synchronize metrics across ranks.

        avg_train_loss_tensor = torch.tensor(avg_train_loss).to(device)
        dist.all_reduce(avg_train_loss_tensor, op=dist.ReduceOp.SUM)
        avg_train_loss_sync = avg_train_loss_tensor.item() / world_size

        avg_val_loss_tensor = torch.tensor(avg_val_loss).to(device)
        dist.all_reduce(avg_val_loss_tensor, op=dist.ReduceOp.SUM)
        avg_val_loss_sync = avg_val_loss_tensor.item() / world_size

        avg_val_denorm_mae_tensor = torch.tensor(avg_val_denorm_mae).to(device)
        dist.all_reduce(avg_val_denorm_mae_tensor, op=dist.ReduceOp.SUM)
        avg_val_denorm_mae_sync = avg_val_denorm_mae_tensor.item() / world_size

        # Step the scheduler using the synchronized validation loss.
        scheduler.step(avg_val_loss_sync)

        # Synchronized early stopping.
        if avg_val_loss_sync < best_val_loss.item():
            best_val_loss = torch.tensor(avg_val_loss_sync).to(device)
            patience_counter = torch.tensor(0).to(device)

            if rank == 0:
                torch.save(model.module.state_dict(), model_save_path)
                print(f"Epoch {epoch+1}/{epochs}: val_loss improved to {best_val_loss.item():.9f}, saving model.")
        else:
            patience_counter += 1
            if patience_counter.item() >= early_stopping_patience:
                if rank == 0:
                    print(f"Early stopping triggered at epoch {epoch+1}/{epochs}")
                break

        # Synchronized logging and history persistence.
        if rank == 0:
            print(f'Epoch {epoch+1}/{epochs}, Sync Val Loss: {avg_val_loss_sync:.9f}, '
                  f'Best Val Loss: {best_val_loss.item():.9f}, '
                  f'Sync Val Denorm MAE: {avg_val_denorm_mae_sync:.9f}, '
                  f'Patience: {patience_counter.item()}/{early_stopping_patience}, '
                  f'lr: {optimizer.param_groups[0]["lr"]:.9f}')

        history['loss_sync'].append(avg_train_loss_sync)
        history['val_loss_sync'].append(avg_val_loss_sync)
        history['val_denorm_mae_sync'].append(avg_val_denorm_mae_sync)

        history['lr'].append(optimizer.param_groups[0]['lr'])

        dist.barrier()

    if rank == 0:
        print(f"Training completed (rank {rank})")
        end_time = time.time()
        elapsed = end_time - start_time
        print("-" * 50)
        print(f"Training started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
        print(f"Training ended at:   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        print(f"Total training time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    return history

def plot_training_history(history, save_path='results/training_history'):
    """Saves training-history plots and the corresponding history dictionary."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('PyTorch U-Net Training History', fontsize=16)

    # Loss history.
    axes[0, 0].plot(history['loss_sync'], label='Training Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss_sync'], label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].axis('off')

    # Validation MAE history.
    axes[1, 0].plot(history['val_denorm_mae_sync'], label='Validation MAE', linewidth=2)
    axes[1, 0].set_title('Mean Absolute Error')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MAE')
    axes[1, 0].set_yscale('log')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Learning-rate history.
    axes[1, 1].plot(history['lr'], linewidth=2, color='red')
    axes[1, 1].set_title('Learning Rate')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    fig_path = save_path + '_history_plot.png'
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved training plot to: {fig_path}")

    history_path = save_path + '_history.pkl'
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"Saved training history to: {history_path}")

    best_epoch = int(np.argmin(history['val_loss_sync']) + 1)
    best_val_loss = min(history['val_loss_sync'])
    print(f"\nBest epoch: {best_epoch} (val_loss_sync: {best_val_loss:.9f})")

def evaluate_model(model, criterion, X_test, y_test, z_fine_test,
                           log1p_exp1m_transform=False,
                           normalization_parameters=None,
                           error_threshold=0.001,
                           device='cpu',
                           clip_value_min=None, clip_value_max=None,
                           grouping_parameter_for_subgrid_rows=1,
                           grouping_parameter_for_subgrid_cols=1,
                           save_txt_with_metrics=False,
                           save_predictions=False,
                           predictions_save_path=None,
                           PATCH_BASED_MAPPING=False,
                           NUMBER_OF_SUBDOMAINS=None):
    """
    Evaluates the model and reference methods, returning sums and counters for distributed reduction.
    The fourth return value is the number of batches processed by this rank, needed to
    average the summed loss across ranks.
    z_fine_test is unused.
    save_predictions does not actually save predictions in this function.
    """
    model.eval()
    rank = dist.get_rank() if dist.is_initialized() else 0

    # Prepare test tensors and data loader.
    X_test_coarse_tensor, X_test_topo_tensor = X_test[0].to(device), X_test[1].to(device)
    y_test_tensor = y_test.to(device)

    test_dataset = torch.utils.data.TensorDataset(X_test_coarse_tensor, X_test_topo_tensor, y_test_tensor)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=EVALUATION_BATCH_SIZE, shuffle=False)

    # Initialize metric accumulators.
    num_batches = 0
    loss_sum_model, sum_sq_err_model, sum_abs_err_model, count_total_model = 0.0, 0.0, 0.0, 0
    sum_sq_err_masked_model, sum_abs_err_masked_model, count_masked_model = 0.0, 0.0, 0
    vol_rel_error_sum_model, valid_vol_count_model = 0.0, 0
    TP_model, FP_model, FN_model = 0, 0, 0

    sum_sq_err_subgrid, sum_abs_err_subgrid = 0.0, 0.0
    sum_sq_err_masked_subgrid, sum_abs_err_masked_subgrid, count_masked_subgrid = 0.0, 0.0, 0
    vol_rel_error_sum_subgrid, valid_vol_count_subgrid = 0.0, 0
    TP_subgrid, FP_subgrid, FN_subgrid = 0, 0, 0

    sum_sq_err_bicubic, sum_abs_err_bicubic = 0.0, 0.0
    sum_sq_err_masked_bicubic, sum_abs_err_masked_bicubic, count_masked_bicubic = 0.0, 0.0, 0
    vol_rel_error_sum_bicubic, valid_vol_count_bicubic = 0.0, 0
    TP_bicubic, FP_bicubic, FN_bicubic = 0, 0, 0

    if save_predictions and predictions_save_path is not None:
        rank_save_path = os.path.join(predictions_save_path, f"test_set_results/rank_{rank}")
        os.makedirs(rank_save_path, exist_ok=True)

    # Optional per-image metrics file.
    metrics_file = None
    if save_txt_with_metrics and predictions_save_path is not None and rank == 0:
        txt_path = predictions_save_path + "_detailed_metrics_per_image.txt"
        os.makedirs(os.path.dirname(txt_path), exist_ok=True)
        metrics_file = open(txt_path, "w")
        # Header.
        if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
            metrics_file.write(f"# Note: The test set was divided into {NUMBER_OF_SUBDOMAINS} subdomains for patch-based processing.\n")
        metrics_file.write(f"# {'Time step':<10} {'MAE':<15} {'CSI':<15} {'TP':<10} {'TN':<10} {'FP':<10} {'FN':<10}\n")

    subgrid_solver, bicubic_resizer = None, None
    global_sample_index = 0
    mae_accum = 0.0
    tp_accum, tn_accum, fp_accum, fn_accum = 0, 0, 0, 0
    samples_in_group = 0

    with torch.no_grad():
        for batch_idx, (coarse_batch, topo_batch_orig, fine_batch_orig) in enumerate(test_loader):
            num_batches += 1
            outputs = model(coarse_batch, topo_batch_orig)
            fine_batch = fine_batch_orig.clone()

            coarse_batch_processed = coarse_batch.clone()
            topo_batch_processed = topo_batch_orig.clone()

            if normalization_parameters is not None:
                Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max, z_min, z_max = normalization_parameters
                Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max = Xc_min.to(device), Xc_max.to(device), Xt_min.to(device), Xt_max.to(device), y_min.to(device), y_max.to(device)

                outputs = outputs * (y_max - y_min + 1e-8) + y_min
                fine_batch = fine_batch * (y_max - y_min + 1e-8) + y_min
                coarse_batch_processed = coarse_batch_processed * (Xc_max - Xc_min + 1e-8) + Xc_min
                topo_batch_processed = topo_batch_processed * (Xt_max - Xt_min + 1e-8) + Xt_min

            if log1p_exp1m_transform:
                outputs = torch.expm1(outputs)
                fine_batch = torch.expm1(fine_batch)
                coarse_batch_processed = torch.expm1(coarse_batch_processed)

            H_true, W_true = fine_batch.shape[1:3]
            if subgrid_solver is None:
                subgrid_solver = ResizeWithClassicalSubGrid(H_true, W_true).to(device)
                bicubic_resizer = ResizeWithBicubic(H_true, W_true).to(device)

            subgrid_outputs = subgrid_solver(coarse_batch_processed, topo_batch_processed[:,:,:,:1], group_size_rows=grouping_parameter_for_subgrid_rows, group_size_cols=grouping_parameter_for_subgrid_cols)
            bicubic_outputs = bicubic_resizer(coarse_batch_processed)

            if clip_value_min is not None: outputs = torch.clamp(outputs, min=clip_value_min)
            if clip_value_max is not None: outputs = torch.clamp(outputs, max=clip_value_max)

            H_pred, W_pred = outputs.shape[1:3]
            crop_h = (H_true - H_pred) // 2
            crop_w = (W_true - W_pred) // 2

            h_true = fine_batch[:, crop_h:H_true - crop_h, crop_w:W_true - crop_w, :]
            h_pred_model = outputs
            h_pred_subgrid = subgrid_outputs[:, crop_h:H_true - crop_h, crop_w:W_true - crop_w, :]
            h_pred_bicubic = bicubic_outputs[:, crop_h:H_true - crop_h, crop_w:W_true - crop_w, :]

            loss_sum_model += criterion(h_pred_model, h_true).item()
            num_pixels = h_true.numel()
            count_total_model += num_pixels
            sum_sq_err_model += ((h_pred_model - h_true) ** 2).sum().item()
            sum_abs_err_model += torch.abs(h_pred_model - h_true).sum().item()
            sum_sq_err_subgrid += ((h_pred_subgrid - h_true) ** 2).sum().item()
            sum_abs_err_subgrid += torch.abs(h_pred_subgrid - h_true).sum().item()
            sum_sq_err_bicubic += ((h_pred_bicubic - h_true) ** 2).sum().item()
            sum_abs_err_bicubic += torch.abs(h_pred_bicubic - h_true).sum().item()

            if metrics_file is not None:
                batch_size_curr = h_true.shape[0]

                for i in range(batch_size_curr):
                    img_true = h_true[i]
                    img_pred = h_pred_model[i]

                    mae_i = torch.mean(torch.abs(img_pred - img_true)).item()

                    bin_true = (img_true >= error_threshold).int()
                    bin_pred = (img_pred >= error_threshold).int()

                    tp_i = ((bin_true == 1) & (bin_pred == 1)).sum().item()
                    tn_i = ((bin_true == 0) & (bin_pred == 0)).sum().item()
                    fp_i = ((bin_true == 0) & (bin_pred == 1)).sum().item()
                    fn_i = ((bin_true == 1) & (bin_pred == 0)).sum().item()

                    # Patch-based grouping logic.
                    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
                        # Initialize group accumulators when starting a new group.
                        if 'mae_accum' not in locals():
                            mae_accum = 0.0
                            tp_accum, tn_accum, fp_accum, fn_accum = 0, 0, 0, 0
                            samples_in_group = 0

                        # Accumulate per-patch metrics.
                        mae_accum += mae_i
                        tp_accum += tp_i
                        tn_accum += tn_i
                        fp_accum += fp_i
                        fn_accum += fn_i
                        samples_in_group += 1

                        # Check whether a full patch group has been processed.

                        if (global_sample_index + 1) % NUMBER_OF_SUBDOMAINS == 0:
                            # Compute group-level metrics.
                            mae_group = mae_accum / samples_in_group

                            denom_group = tp_accum + fp_accum + fn_accum
                            csi_group = (tp_accum / denom_group) if denom_group > 0 else 1.0
                            if denom_group == 0 and tn_accum > 0: csi_group = 1.0

                            # Write one row for the full grouped time step.

                            group_idx = (global_sample_index + 1) // NUMBER_OF_SUBDOMAINS
                            metrics_file.write(f"{group_idx:<10} {mae_group:<15.6f} {csi_group:<15.4f} {tp_accum:<10} {tn_accum:<10} {fp_accum:<10} {fn_accum:<10}\n")

                            # Reset group accumulators.
                            del mae_accum

                    # Standard per-image logic.
                    else:
                        denominator = tp_i + fp_i + fn_i
                        csi_i = (tp_i / denominator) if denominator > 0 else 1.0
                        if denominator == 0 and tn_i > 0: csi_i = 1.0

                        metrics_file.write(f"{(global_sample_index+1):<10} {mae_i:<15.6f} {csi_i:<15.4f} {tp_i:<10} {tn_i:<10} {fp_i:<10} {fn_i:<10}\n")

                    global_sample_index += 1

            mask = (h_true > error_threshold)
            if mask.sum() > 0:
                masked_pixel_count = mask.sum().item()
                count_masked_model += masked_pixel_count
                sum_sq_err_masked_model += ((h_pred_model - h_true)[mask] ** 2).sum().item()
                sum_abs_err_masked_model += torch.abs((h_pred_model - h_true)[mask]).sum().item()
                count_masked_subgrid += masked_pixel_count
                sum_sq_err_masked_subgrid += ((h_pred_subgrid - h_true)[mask] ** 2).sum().item()
                sum_abs_err_masked_subgrid += torch.abs((h_pred_subgrid - h_true)[mask]).sum().item()
                count_masked_bicubic += masked_pixel_count
                sum_sq_err_masked_bicubic += ((h_pred_bicubic - h_true)[mask] ** 2).sum().item()
                sum_abs_err_masked_bicubic += torch.abs((h_pred_bicubic - h_true)[mask]).sum().item()

            vol_true = torch.sum(h_true, dim=[1, 2, 3])
            vol_mask = vol_true > 0
            y_true_binary = (h_true >= error_threshold).int()

            vol_pred_model = torch.sum(h_pred_model, dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_model += (torch.abs(vol_true[vol_mask] - vol_pred_model[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_model += vol_mask.sum().item()
            y_pred_binary_model = (h_pred_model >= error_threshold).int()
            TP_model += int(((y_true_binary == 1) & (y_pred_binary_model == 1)).sum().item())
            FP_model += int(((y_true_binary == 0) & (y_pred_binary_model == 1)).sum().item())
            FN_model += int(((y_true_binary == 1) & (y_pred_binary_model == 0)).sum().item())

            vol_pred_subgrid = torch.sum(h_pred_subgrid, dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_subgrid += (torch.abs(vol_true[vol_mask] - vol_pred_subgrid[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_subgrid += vol_mask.sum().item()
            y_pred_binary_subgrid = (h_pred_subgrid >= error_threshold).int()
            TP_subgrid += int(((y_true_binary == 1) & (y_pred_binary_subgrid == 1)).sum().item())
            FP_subgrid += int(((y_true_binary == 0) & (y_pred_binary_subgrid == 1)).sum().item())
            FN_subgrid += int(((y_true_binary == 1) & (y_pred_binary_subgrid == 0)).sum().item())

            vol_pred_bicubic = torch.sum(h_pred_bicubic, dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_bicubic += (torch.abs(vol_true[vol_mask] - vol_pred_bicubic[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_bicubic += vol_mask.sum().item()
            y_pred_binary_bicubic = (h_pred_bicubic >= error_threshold).int()
            TP_bicubic += int(((y_true_binary == 1) & (y_pred_binary_bicubic == 1)).sum().item())
            FP_bicubic += int(((y_true_binary == 0) & (y_pred_binary_bicubic == 1)).sum().item())
            FN_bicubic += int(((y_true_binary == 1) & (y_pred_binary_bicubic == 0)).sum().item())

    if metrics_file is not None:
        metrics_file.close()
        print(f"Detailed per-image metrics saved to: {txt_path}")

    model_metrics = (loss_sum_model, sum_sq_err_model, sum_abs_err_model, float(count_total_model),
                     sum_sq_err_masked_model, sum_abs_err_masked_model, float(count_masked_model),
                     vol_rel_error_sum_model, float(valid_vol_count_model),
                     float(TP_model), float(FP_model), float(FN_model))

    subgrid_metrics = (sum_sq_err_subgrid, sum_abs_err_subgrid, float(count_total_model),
                       sum_sq_err_masked_subgrid, sum_abs_err_masked_subgrid, float(count_masked_subgrid),
                       vol_rel_error_sum_subgrid, float(valid_vol_count_subgrid),
                       float(TP_subgrid), float(FP_subgrid), float(FN_subgrid))

    bicubic_metrics = (sum_sq_err_bicubic, sum_abs_err_bicubic, float(count_total_model),
                       sum_sq_err_masked_bicubic, sum_abs_err_masked_bicubic, float(count_masked_bicubic),
                       vol_rel_error_sum_bicubic, float(valid_vol_count_bicubic),
                       float(TP_bicubic), float(FP_bicubic), float(FN_bicubic))

    return model_metrics, subgrid_metrics, bicubic_metrics, num_batches
