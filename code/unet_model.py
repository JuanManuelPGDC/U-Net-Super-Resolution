import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import numpy as np
import random
import matplotlib.pyplot as plt
import math
import os
import pickle
import time
import gc

try:
    import torch.distributed._functional_collectives as funcol
except ImportError:
    funcol = None

from data_preparation import load_coarse_simulation_data, load_fine_simulation_data, load_fine_topographic_features, load_z_fine_data

# --- Custom Layers ---
class CompiledSyncBatchNorm(nn.BatchNorm2d):
    """
    SyncBatchNorm fully traceable by TorchDynamo / TorchInductor (fullgraph=True, 0 graph breaks).
    Replaces torch.nn.modules._functions.SyncBatchNorm when USE_TORCH_COMPILE=True to remove
    the 14 graph breaks caused by aten.nonzero (count_all[mask]) and the 29 graph partitions in ResUnit.
    Uses functional collectives (all_gather_tensor) and Chan's exact parallel formula (FP32),
    while keeping exactly the same state_dict keys as BatchNorm2d / SyncBatchNorm.
    """
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, process_group=None, device=None, dtype=None):
        super().__init__(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats, device=device, dtype=dtype
        )
        self.process_group = process_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps
            )
        need_sync = dist.is_available() and dist.is_initialized()
        pg = self.process_group if self.process_group is not None else (dist.group.WORLD if need_sync else None)
        ws = dist.get_world_size(pg) if (need_sync and pg is not None) else 1
        if ws <= 1 or funcol is None:
            mom = 0.1 if self.momentum is None else self.momentum
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias, True, mom, self.eps
            )

        n_loc = x.shape[0] * x.shape[2] * x.shape[3]
        n_glob = float(n_loc * ws)
        mean_loc = x.mean(dim=(0, 2, 3))
        var_loc = (x - mean_loc[None, :, None, None]).square().mean(dim=(0, 2, 3))
        stats_local = torch.stack([mean_loc, var_loc], dim=0)  # (2, C)
        stats_all = funcol.all_gather_tensor(stats_local, gather_dim=0, group=pg).view(ws, 2, -1)
        means_all = stats_all[:, 0, :]
        vars_all = stats_all[:, 1, :]
        mean = means_all.mean(dim=0)
        var_biased = vars_all.mean(dim=0) + (means_all - mean[None, :]).square().mean(dim=0)

        if self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                mom = 0.1 if self.momentum is None else self.momentum
                var_unbiased = var_biased.detach() * (n_glob / max(1.0, n_glob - 1.0))
                self.running_mean.lerp_(mean.detach(), mom)
                self.running_var.lerp_(var_unbiased, mom)

        invstd = torch.rsqrt(var_biased + self.eps)
        y = (x - mean[None, :, None, None]) * invstd[None, :, None, None]
        if self.affine:
            y = y * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return y

    @classmethod
    def convert_compiled_sync_batchnorm(cls, module: nn.Module, process_group=None) -> nn.Module:
        module_output = module
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module_output = cls(
                module.num_features,
                eps=module.eps,
                momentum=module.momentum,
                affine=module.affine,
                track_running_stats=module.track_running_stats,
                process_group=process_group,
                device=module.weight.device if module.affine else None,
                dtype=module.weight.dtype if module.affine else None,
            )
            if module.affine:
                with torch.no_grad():
                    module_output.weight.copy_(module.weight)
                    module_output.bias.copy_(module.bias)
            if module.track_running_stats:
                module_output.running_mean.copy_(module.running_mean)
                module_output.running_var.copy_(module.running_var)
                module_output.num_batches_tracked.copy_(module.num_batches_tracked)
            module_output.training = module.training
        for name, child in module.named_children():
            module_output.add_module(name, cls.convert_compiled_sync_batchnorm(child, process_group))
        return module_output

class ResizeWithBicubic(nn.Module):
    def __init__(self, target_height, target_width):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width

    def forward(self, inputs):
        inputs = inputs.permute(0, 3, 1, 2) # Convert to N C H W so PyTorch can understand it
        out = F.interpolate(inputs, size=(self.target_height, self.target_width), mode='bicubic', align_corners=False)
        out = torch.clamp(out, min=0.0) #! We make sure there are no negative values (needed because bicubic can produce negatives even when there are none in the input)
        out = out.permute(0, 2, 3, 1) # Convert back to N H W C to stay consistent with our format
        return out

class ResizeWithClassicalSubGrid(nn.Module):
    """
    Performs hydrological downscaling using the analytic "level-by-level filling" method.
    It can operate on rectangular blocks of M_rows x M_cols coarse cells.
    """
    def __init__(self, target_height, target_width):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width

    def _forward_single(self, coarse_depth, fine_dem):
        """
        Applies the subgrid algorithm to individual cells (1x1).
        New: H_f and W_f no longer need to be exact multiples of H_c and W_c.
        """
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
            # F.pad order: (left, right, top, bottom)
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

        # Filling solver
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

        # Compute Output
        final_depths_blocks = torch.clamp(final_wse.unsqueeze(-1) - z_blocks, min=0)
        final_depths_unfolded = final_depths_blocks.view(B_coarse, H_c, W_c, scale_h, scale_w)
        out_nchw = final_depths_unfolded.permute(0, 1, 3, 2, 4).contiguous().view(B_fine, 1, H_f_needed, W_f_needed)
        out = out_nchw.permute(0, 2, 3, 1)
        if pad_h > 0 or pad_w > 0: # Crop to the target size
            out = out[:, :H_f_target, :W_f_target, :]
        
        return out

    def forward(self, coarse_depth, fine_dem, group_size_rows, group_size_cols):
        """
        Applies the subgrid algorithm by grouping group_size_rows x group_size_cols coarse cells.
        #! IF H_f AND W_f ARE NOT EXACT MULTIPLES OF H_c AND W_c, WE FORCE SINGLE MODE (TOO MUCH INDEX JUGGLING OTHERWISE)
        #TODO: MODIFY THE CODE SO THAT FORWARD WORKS WITH M>1
        """
        H_c, W_c = coarse_depth.shape[1], coarse_depth.shape[2]
        H_f, W_f = fine_dem.shape[1], fine_dem.shape[2]
        
        # If the division is not exact (or the user requests M=1), we fall back to the _forward_single method, which is ready for padding
        if (H_f % H_c != 0) or (W_f % W_c != 0) or (group_size_rows == 1 and group_size_cols == 1):
            return self._forward_single(coarse_depth, fine_dem)

        # --- 1. Configuration and Domain Separation ---
        B, H_f, W_f, _ = fine_dem.shape
        _, H_c, W_c, _ = coarse_depth.shape
        scale_h = H_f // H_c
        scale_w = W_f // W_c
        
        # Compute the dimensions of the main block
        H_c_main = (H_c // group_size_rows) * group_size_rows
        W_c_main = (W_c // group_size_cols) * group_size_cols
        H_f_main = H_c_main * scale_h
        W_f_main = W_c_main * scale_w
        
        final_output = torch.zeros_like(fine_dem)
        
        # --- 2. Process the Grouped Main Block ---
        if H_c_main > 0 and W_c_main > 0:
            coarse_main = coarse_depth[:, :H_c_main, :W_c_main, :]
            fine_main = fine_dem[:, :H_f_main, :W_f_main, :]
            
            coarse_main_nchw = coarse_main.permute(0, 3, 1, 2)
            fine_main_nchw = fine_main.permute(0, 3, 1, 2)

            # A. AGGREGATE INPUTS - average over rectangular blocks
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
            
            # Unfold the fine DEM into rectangular super-blocks
            fine_dem_unfolded = fine_main_nchw.unfold(2, group_scale_h, group_scale_h).unfold(3, group_scale_w, group_scale_w)
            z_blocks = fine_dem_unfolded.permute(0, 2, 3, 1, 4, 5).reshape(B, H_g, W_g, -1)

            # B. APPLY THE FILLING SOLVER TO THE GROUPED BLOCKS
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

            # C. COMPUTE AND RESHAPE THE OUTPUT
            final_depths_blocks = torch.clamp(final_wse.unsqueeze(-1) - z_blocks, min=0)
            final_depths_unfolded = final_depths_blocks.view(B, H_g, W_g, group_scale_h, group_scale_w)
            out_nchw = final_depths_unfolded.permute(0, 1, 3, 2, 4).contiguous().view(B, 1, H_f_main, W_f_main)
            
            final_output[:, :H_f_main, :W_f_main, :] = out_nchw.permute(0, 2, 3, 1)

        # --- 3. Process the Remainders (if any) ---
        rem_H = H_c - H_c_main
        rem_W = W_c - W_c_main

        # Remainders along the W axis (right columns)
        if rem_W > 0:
            coarse_rem_W = coarse_depth[:, :H_c_main, W_c_main:, :]
            fine_rem_W = fine_dem[:, :H_f_main, W_f_main:, :]
            if coarse_rem_W.numel() > 0:
                # For remainders along W, use group_size_rows x 1 (keep row grouping)
                # rem_output_W = self.forward(coarse_rem_W, fine_rem_W, group_size_rows, 1) #! another line of thinking
                rem_output_W = self.forward(coarse_rem_W, fine_rem_W, group_size_rows, rem_W) # corrected, closer to preserving the block-size logic
                final_output[:, :H_f_main, W_f_main:, :] = rem_output_W

        # Remainders along the H axis (bottom rows)
        if rem_H > 0:
            coarse_rem_H = coarse_depth[:, H_c_main:, :W_c_main, :]  # Only take up to W_c_main to avoid overlap
            fine_rem_H = fine_dem[:, H_f_main:, :W_f_main, :]
            if coarse_rem_H.numel() > 0:
                # For remainders along H, use 1 x group_size_cols (keep column grouping)
                # rem_output_H = self.forward(coarse_rem_H, fine_rem_H, 1, group_size_cols) #! another line of thinking
                rem_output_H = self.forward(coarse_rem_H, fine_rem_H, rem_H, group_size_cols) # corrected, closer to preserving the block-size logic
                final_output[:, H_f_main:, :W_f_main, :] = rem_output_H

        # Bottom-right corner (remainders on both axes)
        if rem_H > 0 and rem_W > 0:
            coarse_rem_corner = coarse_depth[:, H_c_main:, W_c_main:, :]
            fine_rem_corner = fine_dem[:, H_f_main:, W_f_main:, :]
            if coarse_rem_corner.numel() > 0:
                # For the corner, use the single method (1x1)
                # rem_output_corner = self._forward_single(coarse_rem_corner, fine_rem_corner) #! another line of thinking
                rem_output_corner = self.forward(coarse_rem_corner, fine_rem_corner, rem_H, rem_W) # corrected, closer to preserving the block-size logic
                final_output[:, H_f_main:, W_f_main:, :] = rem_output_corner
                
        return final_output

class CropAndConcat(nn.Module):
    """
    Custom layer to crop x1 to match x2 size and concatenate
    """
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        # Get sizes
        # x1: (N, C, H1, W1), x2: (N, C', H2, W2)
        x2_shape = x2.shape
        x1_shape = x1.shape

        # Calculate cropping
        height_diff = x1_shape[2] - x2_shape[2] # H1 - H2
        width_diff = x1_shape[3] - x2_shape[3]  # W1 - W2

        # Crop x1
        # PyTorch uses integer division for cropping indices
        crop_top = height_diff // 2
        crop_bottom = height_diff - crop_top # to handle odd differences
        crop_left = width_diff // 2
        crop_right = width_diff - crop_left

        # Slicing in PyTorch: tensor[N, C, H_start:H_end, W_start:W_end]
        # x1_cropped = x1[:, :, crop_top:x1_shape[2] - crop_bottom,
        #                      crop_left:x1_shape[3] - crop_right]

        # Use F.center_crop or manual slicing to achieve the center crop
        if height_diff > 0 or width_diff > 0:
            x1_cropped = x1[:, :, crop_top:crop_top + x2_shape[2],
                                 crop_left:crop_left + x2_shape[3]]
        else:
            x1_cropped = x1 # No cropping needed if x1 is smaller or equal

        # Concatenate along the channel dimension (axis=1 in PyTorch)
        return torch.cat([x1_cropped, x2], dim=1)

# --- He Initialization Helper ---
# def init_weights(m):
#     if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
#         # He Normal initialization
#         nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
#         if m.bias is not None:
#             nn.init.constant_(m.bias, 0)
#     elif isinstance(m, nn.BatchNorm2d):
#         nn.init.constant_(m.weight, 1)
#         nn.init.constant_(m.bias, 0)
        
def init_weights_relu(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def init_weights_final_relu(m):  
    if isinstance(m, nn.Conv2d):  
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')  
        if m.bias is not None:  
            nn.init.constant_(m.bias, 1.0)  # push outputs into ReLU's active region

def init_weights_leaky_relu(m, negative_slope=0.01):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu', a=negative_slope)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

#--- Trying positively initialized weights --- Juanma
def positive_weights_init(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        # Positive He: similar to kaiming_uniform but with only positive values
        fan_in = m.weight.data.size(1) * m.weight.data[0][0].numel()
        bound = math.sqrt(6.0 / fan_in)
        m.weight.data.uniform_(0, bound)  # Positive values only
        if m.bias is not None:
            m.bias.data.fill_(0.01)  # Small positive bias

# --- Residual Unit ---
class ResUnit(nn.Module):
    """
    Residual Unit with He initialization and ReLU activation.
    """
    def __init__(self, C_in, C_out, name_prefix='res_unit'):
        super().__init__()
        self.name_prefix = name_prefix

        self.shortcut_conv = nn.Conv2d(C_in, C_out, kernel_size=1, stride=1, padding=0)

        # First conv block
        self.bn1 = nn.BatchNorm2d(C_in) # BN before ReLU as per He initialization recommendation
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(C_in, C_out, kernel_size=3, stride=1, padding=0) # 'valid' padding in Keras is 0 in PyTorch

        # Second conv block
        self.bn2 = nn.BatchNorm2d(C_out)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(C_out, C_out, kernel_size=3, stride=1, padding=0)

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)

    def forward(self, x):
        x_input = x # Save the input for the residual connection

        shortcut = self.shortcut_conv(x_input)
        
        # Determine crop dimensions dynamically for the shortcut to match main path output
        target_h = x_input.shape[2] - 4
        target_w = x_input.shape[3] - 4
        
        # Calculate cropping for the shortcut path
        sh_h_diff = shortcut.shape[2] - target_h
        sh_w_diff = shortcut.shape[3] - target_w
        
        sh_crop_top = sh_h_diff // 2
        sh_crop_bottom = sh_h_diff - sh_crop_top
        sh_crop_left = sh_w_diff // 2
        sh_crop_right = sh_w_diff - sh_crop_left
        
        # Apply cropping to the shortcut
        shortcut_cropped = shortcut[:, :, sh_crop_top : shortcut.shape[2] - sh_crop_bottom,
                                        sh_crop_left : shortcut.shape[3] - sh_crop_right]

        # First conv block
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv1(x) # Output shape: (N, C_out, H-2, W-2)

        # Second conv block
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.conv2(x) # Output shape: (N, C_out, H-4, W-4)
                
        x = x + shortcut_cropped # Element-wise addition
        return x

# --- U-Net Model 3 levels deep: does not perform computations for null coarse inputs, directly sets them to 0. But it is less robust and slower---
class UNetWithTopographicFeatures3_PREDICCIONES_NULAS(nn.Module):
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None):
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features

        # Determine input channels for the first encoder block
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        # Encoder Path
        # Level 1
        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 2
        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 3
        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Bottleneck
        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Decoder Path
        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3') # Channels: up3 output + enc_res3 output

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2') # Channels: up2 output + enc_res2 output

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1') # Channels: up1 output + enc_res1 output

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)
        
        # Final layers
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
            
        # self.output_activation = nn.SiLU()
        # self.output_activation = nn.GELU()
        # self.apply(init_weights_relu) # descomment if RELU
        # self.output_activation = nn.ReLU(inplace=True) # descomment if RELU

        

    def forward(self, coarse_input, fine_topographical_input):
        # coarse_input: (N, Hc, Wc, Cc) -> PyTorch needs (N, Cc, Hc, Wc)
        coarse_input = coarse_input.permute(0, 3, 1, 2)
        fine_topographical_input = fine_topographical_input.permute(0, 3, 1, 2) # (N, C_topo, Hf, Wf)

        # target_height and target_width are derived from fine_topographical_input
        N_images = coarse_input.shape[0]
        fine_grid_height = fine_topographical_input.shape[2]
        fine_grid_width = fine_topographical_input.shape[3]
        C_out = self.output_channels

        # Detect which ones are completely zero
        zero_mask = (coarse_input.abs().sum(dim=(1, 2, 3)) == 0)
        nonzero_idx = (~zero_mask).nonzero(as_tuple=True)[0]

        output = None

        if len(nonzero_idx) > 0: #! We only spend time computing the output when the input is non-zero
            coarse_nonzero = coarse_input[nonzero_idx]
            topo_nonzero = fine_topographical_input[nonzero_idx]

            coarse_input_interpolated = F.interpolate(coarse_nonzero,
                                                    size=(fine_grid_height, fine_grid_width),
                                                    mode='bicubic', align_corners=False)

            # Concatenate main input and topographic features
            input_concatenated = torch.cat([coarse_input_interpolated, topo_nonzero], dim=1)

            # ENCODER PATH
            enc_res1 = self.enc_res1(input_concatenated)
            pool1 = self.pool1(enc_res1)

            enc_res2 = self.enc_res2(pool1)
            pool2 = self.pool2(enc_res2)

            enc_res3 = self.enc_res3(pool2)
            pool3 = self.pool3(enc_res3)

            # Bottleneck
            bottleneck = self.bottleneck(pool3)

            # DECODER PATH
            up3 = self.up3(bottleneck)
            merge3 = self.crop_concat3(enc_res3, up3)
            dec_res3 = self.dec_res3(merge3)

            up2 = self.up2(dec_res3)
            merge2 = self.crop_concat2(enc_res2, up2)
            dec_res2 = self.dec_res2(merge2)

            up1 = self.up1(dec_res2)
            merge1 = self.crop_concat1(enc_res1, up1)
            dec_res1 = self.dec_res1(merge1)

            # Final layers
            output_nonzero = self.final_conv(dec_res1)
            output_nonzero = self.output_activation(output_nonzero)
            output_nonzero = output_nonzero.permute(0, 2, 3, 1)  # (N, H, W, C) for output consistency

            H_out, W_out = output_nonzero.shape[1], output_nonzero.shape[2]
            output = torch.zeros((N_images, H_out, W_out, C_out), 
                         device=coarse_input.device, dtype=coarse_input.dtype) # we initially fill it with zeros with the correct dimensions

            # Finally insert the non-zero outputs back into the full output tensor
            output[nonzero_idx] = output_nonzero
        
        else: #! in the (unlikely) case that the entire batch consists of zero images (the only thing that could cause problems)
            pixels_cropped = 88 # hardcoded (3 level UNet)
            output = torch.zeros((N_images, fine_grid_height - pixels_cropped, fine_grid_width - pixels_cropped, C_out), device=coarse_input.device, dtype=coarse_input.dtype)

        return output

# --- U-Net Model 3 levels deep ---
class UNetWithTopographicFeatures3(nn.Module):
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None):
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features

        # Determine input channels for the first encoder block
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        # Encoder Path
        # Level 1
        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 2
        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 3
        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Bottleneck
        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Decoder Path
        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3') # Channels: up3 output + enc_res3 output

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2') # Channels: up2 output + enc_res2 output

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1') # Channels: up1 output + enc_res1 output

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)
        
        # Final layers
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
            
        # self.output_activation = nn.SiLU()
        # self.output_activation = nn.GELU()
        # self.apply(init_weights_relu) # descomment if RELU
        # self.output_activation = nn.ReLU(inplace=True) # descomment if RELU

        

    def forward(self, coarse_input, fine_topographical_input=None, preinterpolated=False):
        # PyTorch needs (N, Cc, Hc, Wc)
        if fine_topographical_input is None:
            # Fast-path P3: input already precomputed, concatenated and transposed to contiguous NCHW (N, Cc + Ctopo, Hf, Wf)
            input_concatenated = coarse_input
        else:
            # Bicubic interpolation (ResizeWithBicubic) always in FP32 (or precomputed before the epoch loop)
            if preinterpolated:
                coarse_input_interpolated_nhwc = coarse_input
            else:
                with torch.amp.autocast('cuda', enabled=False):
                    fine_grid_height = fine_topographical_input.shape[1]
                    fine_grid_width = fine_topographical_input.shape[2]
                    cache_key = (fine_grid_height, fine_grid_width, coarse_input.device)
                    resizer_cache = self.__dict__.setdefault('_resizer_cache', {})
                    if cache_key not in resizer_cache:
                        resizer_cache[cache_key] = ResizeWithBicubic(fine_grid_height, fine_grid_width).to(coarse_input.device)
                    bicubic_resizer = resizer_cache[cache_key]
                    coarse_input_interpolated_nhwc = bicubic_resizer(coarse_input.float())

            coarse_input_interpolated_nchw = coarse_input_interpolated_nhwc.permute(0, 3, 1, 2)
            fine_topographical_input_nchw = fine_topographical_input.permute(0, 3, 1, 2)

            # Concatenate main input and topographic features
            input_concatenated = torch.cat([coarse_input_interpolated_nchw, fine_topographical_input_nchw], dim=1)

        # ENCODER PATH
        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)
        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)
        enc_res3 = self.enc_res3(pool2)
        pool3 = self.pool3(enc_res3)

        # Bottleneck
        bottleneck = self.bottleneck(pool3)

        # DECODER PATH
        up3 = self.up3(bottleneck)
        merge3 = self.crop_concat3(enc_res3, up3)
        dec_res3 = self.dec_res3(merge3)
        up2 = self.up2(dec_res3)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)
        up1 = self.up1(dec_res2)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        # Final layers: always in FP32 to preserve millimeter precision (1 mm = 1e-3) even when AMP is enabled
        with torch.amp.autocast('cuda', enabled=False):
            output = self.final_conv(dec_res1.float())
            output = self.output_activation(output)

        # Permute back to (N, H, W, C) if needed for consistency with original output
        # Or keep as (N, C, H, W) for further PyTorch processing
        output = output.permute(0, 2, 3, 1)  # Convert to (N, H, W, C) for output consistency
        return output


class UNetWithTopographicFeatures3_SG(nn.Module):
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None, group_size_rows=1, group_size_cols=1):
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features
        self.group_size_rows = group_size_rows
        self.group_size_cols = group_size_cols

        # Determine input channels for the first encoder block
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        # Encoder Path
        # Level 1
        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 2
        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 3
        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Bottleneck
        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Decoder Path
        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3') # Channels: up3 output + enc_res3 output

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2') # Channels: up2 output + enc_res2 output

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1') # Channels: up1 output + enc_res1 output

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)
        
        # Final layers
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
            
        # self.output_activation = nn.SiLU()
        # self.output_activation = nn.GELU()
        # self.apply(init_weights_relu) # descomment if RELU
        # self.output_activation = nn.ReLU(inplace=True) # descomment if RELU

        

    def forward(self, coarse_input, fine_topographical_inputs=None, preinterpolated=False):
        # PyTorch needs (N, Cc, Hc, Wc)
        if fine_topographical_inputs is None:
            # Fast-path P3: input already precomputed, concatenated and transposed to contiguous NCHW (N, Cc + Ctopo, Hf, Wf)
            input_concatenated = coarse_input
        else:
            # SubGrid algorithm (ResizeWithClassicalSubGrid) always in FP32 (or precomputed once at the beginning)
            if preinterpolated:
                coarse_input_interpolated_nhwc = coarse_input
            else:
                with torch.amp.autocast('cuda', enabled=False):
                    fine_grid_height = fine_topographical_inputs.shape[1]
                    fine_grid_width = fine_topographical_inputs.shape[2]
                    cache_key = (fine_grid_height, fine_grid_width, coarse_input.device)
                    resizer_cache = self.__dict__.setdefault('_resizer_cache', {})
                    if cache_key not in resizer_cache:
                        resizer_cache[cache_key] = ResizeWithClassicalSubGrid(fine_grid_height, fine_grid_width).to(coarse_input.device)
                    subgrid_resizer = resizer_cache[cache_key]
                    coarse_input_interpolated_nhwc = subgrid_resizer(
                        coarse_input.float(),
                        fine_topographical_inputs[:, :, :, :1].float(),
                        group_size_rows=self.group_size_rows,
                        group_size_cols=self.group_size_cols
                    )  # Only DEM (first) channel is needed for subgrid

            coarse_input_interpolated_nchw = coarse_input_interpolated_nhwc.permute(0, 3, 1, 2)
            fine_topographical_inputs_nchw = fine_topographical_inputs.permute(0, 3, 1, 2)

            # Concatenate main input and topographic features
            input_concatenated = torch.cat([coarse_input_interpolated_nchw, fine_topographical_inputs_nchw], dim=1)

        # ENCODER PATH
        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)
        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)
        enc_res3 = self.enc_res3(pool2)
        pool3 = self.pool3(enc_res3)

        # Bottleneck
        bottleneck = self.bottleneck(pool3)

        # DECODER PATH
        up3 = self.up3(bottleneck)
        merge3 = self.crop_concat3(enc_res3, up3)
        dec_res3 = self.dec_res3(merge3)
        up2 = self.up2(dec_res3)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)
        up1 = self.up1(dec_res2)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        # Final layers: always in FP32 to preserve millimeter precision (1 mm = 1e-3) even when AMP is enabled
        with torch.amp.autocast('cuda', enabled=False):
            output = self.final_conv(dec_res1.float())
            output = self.output_activation(output)

        # Permute back to (N, H, W, C) if needed for consistency with original output
        # Or keep as (N, C, H, W) for further PyTorch processing
        output = output.permute(0, 2, 3, 1)  # Convert to (N, H, W, C) for output consistency
        return output



# --- U-Net Model 2 levels deep ---
class UNetWithTopographicFeatures2(nn.Module):
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None):
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features

        # Determine input channels for the first encoder block
        # coarse_input (interpolated) + fine_topographical_input
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        # Encoder Path
        # Level 1
        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 2
        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 3
        # self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        # self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Bottleneck
        self.bottleneck = ResUnit(128, 256, 'bottleneck_res')

        # Decoder Path
        # Level 3 decoder
        # self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        # self.crop_concat3 = CropAndConcat()
        # self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3') # Channels: up3 output + enc_res3 output

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2') # Channels: up2 output + enc_res2 output

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1') # Channels: up1 output + enc_res1 output

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)
        
        # Final layers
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
            
        # self.output_activation = nn.SiLU()
        # self.output_activation = nn.GELU()
        # self.apply(init_weights_relu) # descomment if RELU
        # self.output_activation = nn.ReLU(inplace=True) # descomment if RELU

        

    def forward(self, coarse_input, fine_topographical_input):
        # coarse_input: (N, Hc, Wc, Cc) -> PyTorch needs (N, Cc, Hc, Wc)
        coarse_input = coarse_input.permute(0, 3, 1, 2)
        fine_topographical_input = fine_topographical_input.permute(0, 3, 1, 2) # (N, C_topo, Hf, Wf)

        # target_height and target_width are derived from fine_topographical_input
        fine_grid_height = fine_topographical_input.shape[2]
        fine_grid_width = fine_topographical_input.shape[3]
        coarse_input_interpolated = F.interpolate(coarse_input,
                                                  size=(fine_grid_height, fine_grid_width),
                                                  mode='bicubic', align_corners=False)

        # Concatenate main input and topographic features
        input_concatenated = torch.cat([coarse_input_interpolated, fine_topographical_input], dim=1)

        # ENCODER PATH
        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)

        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)

        # enc_res3 = self.enc_res3(pool2)
        # pool3 = self.pool3(enc_res3)

        # Bottleneck
        bottleneck = self.bottleneck(pool2)

        # DECODER PATH
        # up3 = self.up3(bottleneck)
        # merge3 = self.crop_concat3(enc_res3, up3)
        # dec_res3 = self.dec_res3(merge3)

        up2 = self.up2(bottleneck)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)

        up1 = self.up1(dec_res2)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        # Final layers
        output = self.final_conv(dec_res1)
        output = self.output_activation(output)

        # Permute back to (N, H, W, C) if needed for consistency with original output
        # Or keep as (N, C, H, W) for further PyTorch processing
        output = output.permute(0, 2, 3, 1) # Convert to (N, H, W, C) for output consistency

        return output

# --- Training and Evaluation Functions ---

def custom_non_negative_mse_loss(y_true, y_pred):
    # Standard Mean Squared Error (MSE)
    mse = F.mse_loss(y_pred, y_true, reduction='mean')
    
    # Penalty for negative predictions
    # torch.clamp(y_pred, max=0.0) will result in y_pred if y_pred < 0, else 0
    # Then, we take the absolute value or square it to get a positive penalty.
    # Using torch.relu(-y_pred) creates a tensor where negative values become positive, and positive/zero values become zero.
    negative_penalty_component = torch.relu(-y_pred)
    
    # You can experiment with different forms of penalty (e.g., just negative_penalty_component**2 for a quadratic penalty)
    negative_penalty = torch.mean(negative_penalty_component)
    
    # Combine MSE with the negative penalty
    penalty_weight = 20000000.0 # Adjust this weight
    
    total_loss = mse + penalty_weight * negative_penalty
    
    return total_loss

def weighted_mse_loss(y_true, y_pred, threshold=0.001, weight_high=100.0, weight_low=1.0):    
    weights = torch.where(y_true > threshold,
                          torch.tensor(weight_high, device=y_true.device, dtype=y_true.dtype),
                          torch.tensor(weight_low, device=y_true.device, dtype=y_true.dtype))
    
    loss = torch.mean(weights * (y_pred - y_true) ** 2)
    return loss


def weighted_mse_loss2(y_true, y_pred, threshold=0.001, weight_high=100.0, weight_low=1.0):
    eps = 1e-6  # To avoid divisions by zero
    weights = torch.where(
        y_true > threshold,
        weight_high / (y_true + eps),  # More weight when y_true is small, but always above a threshold
        torch.tensor(weight_low, device=y_true.device, dtype=y_true.dtype)
    )
    
    loss = torch.mean(weights * (y_pred - y_true) ** 2)
    return loss

def mse_pesado(y_pred, y_true, gamma=3.0, alpha=0.05): # PAY ATTENTION TO THE ORDER IN WHICH y_true, y_pred ARE PASSED BECAUSE IT MATTERS HERE!!!
    weights_tensor = 1 + gamma * y_true ** alpha  # y = 1  + gamma*x^alpha 
    loss = torch.mean(weights_tensor * (y_pred - y_true) ** 2)
    return loss

def weighted_mse_loss2_wse(y_true, y_pred, z_true, threshold=0.001, weight_high=100.0, weight_low=1.0):
    eps = 1e-6
    
    # Make sure the predicted h values are not negative: h = max(0, WSE-z)
    h_true = torch.clamp(y_true - z_true, min=0.0)
    h_pred = torch.clamp(y_pred - z_true, min=0.0)

    weights = torch.where(
        h_true > threshold,
        weight_high / (h_true + eps),
        torch.tensor(weight_low, device=h_true.device, dtype=h_true.dtype)
    )
    
    loss = torch.mean(weights * (h_pred - h_true) ** 2)
    return loss

def weighted_mse_loss3(y_true, y_pred, threshold=0.001, weight_high=100.0, weight_low=1.0):
    weights = torch.where(
        y_true > threshold,
        weight_high * y_true,
        torch.tensor(weight_low, device=y_true.device, dtype=y_true.dtype)
    )
    
    loss = torch.mean(weights * (y_pred - y_true) ** 2)
    return loss

def conservation_volume_loss(X_coarse_cropped, y_pred): # TODO: check that what I try to impose here actually holds in the simulations, just in case it does not hold and I am the one forcing it...
    """
    Impose volume conservation: the mean of the predicted fine heights must approximate the coarse height.

    Args:
        X_coarse_cropped (Tensor): Input coarse grid, shape (N, H_coarse, W_coarse, C)
        y_pred (Tensor): Prediction on the fine grid, shape (N, H_fine, W_fine, C)

    Returns:
        Scalar tensor with the volume conservation loss
    """
    N, H_fine, W_fine, C = y_pred.shape 
    _, H_coarse, W_coarse, _ = X_coarse_cropped.shape

    # Compute downscale factor
    downscale_h = H_fine // H_coarse
    downscale_w = W_fine // W_coarse

    if downscale_h != downscale_w:
        raise ValueError(f"The downscaling factor is not the same in H and W: {downscale_h} vs {downscale_w}")
    downscale_factor = downscale_h

    # Transpose to NCHW for pooling (otherwise it will not work in PyTorch)
    y_pred_nchw = y_pred.permute(0, 3, 1, 2)  # (N, C, H, W)

    # Average fine blocks → coarse
    y_pred_coarse_nchw = F.avg_pool2d(y_pred_nchw, kernel_size=downscale_factor, stride=downscale_factor)

    # Back to NHWC
    y_pred_coarse = y_pred_coarse_nchw.permute(0, 2, 3, 1)  # (N, H_coarse, W_coarse, C)

    # Compute MSE
    loss = F.mse_loss(y_pred_coarse, X_coarse_cropped)
    return loss

def loss_mse2_conservation(y_true, y_pred, X_coarse_cropped, lambda_vol=200.0):
    loss1 = weighted_mse_loss2(y_true, y_pred)
    loss2 = conservation_volume_loss(X_coarse_cropped, y_pred)
    return loss1 + lambda_vol * loss2

def loss_mse3_conservation(y_true, y_pred, X_coarse_cropped, lambda_vol=100.0):
    loss1 = weighted_mse_loss3(y_true, y_pred)
    loss2 = conservation_volume_loss(X_coarse_cropped, y_pred)
    return loss1 + lambda_vol * loss2

def lossWithRelative(y_true, y_pred, X_coarse_cropped, lambda_mse=1.0, lambda_rel=5.0, lambda_vol=10.0):
    eps = 1e-6
    abs_error = torch.abs(y_pred - y_true)
    rel_error = torch.abs(y_pred - y_true) / (y_true + eps)
    loss1 = torch.mean(abs_error**2)
    loss2 = torch.mean(rel_error**2)
    loss3 = conservation_volume_loss(X_coarse_cropped, y_pred)
    return lambda_mse*loss1 + lambda_rel*loss2 + lambda_vol*loss3

class MAEWithMassConservation(nn.Module):
    def __init__(self, alpha=1.0, normalize=True):
        super(MAEWithMassConservation, self).__init__()
        self.alpha = alpha
        self.normalize = normalize

    def forward(self, y_pred, y_true):
        mae_loss = F.l1_loss(y_pred, y_true, reduction='mean')
        mass_diff = torch.sum(y_pred) - torch.sum(y_true)
        if self.normalize:
            mass_conservation_loss = torch.abs(mass_diff) / y_true.numel()
        else:
            mass_conservation_loss = torch.abs(mass_diff)

        total_loss = mae_loss + self.alpha * mass_conservation_loss
        return total_loss

class MAEWetDryLoss(nn.Module):
    def __init__(self, alpha=1.0, threshold=1e-3, eps=1e-3):
        """
        alpha: weight for the 'dry' part
        threshold: value above which a cell is considered 'wet'
        eps: small value to avoid divisions by zero
        """
        super(MAEWetDryLoss, self).__init__()
        self.alpha = alpha
        self.threshold = threshold
        self.eps = eps

    def forward(self, y_pred, y_true):
        wet_mask = (y_true >= self.threshold).float()
        dry_mask = (y_true < self.threshold).float()

        N_wet = torch.sum(wet_mask) + self.eps
        N_dry = torch.sum(dry_mask) + self.eps

        abs_err = torch.abs(y_true - y_pred)

        wet_loss = torch.sum(abs_err * wet_mask) / N_wet
        dry_loss = torch.sum(abs_err * dry_mask) / N_dry

        total_loss = wet_loss + self.alpha * dry_loss
        return total_loss

class MAEMassConservationAndWetDryLoss(nn.Module):
    def __init__(self, alpha_mass=1.0, alpha_dry=1.0, threshold=1e-3, eps=1e-3, normalize_mass=True):
        """
        alpha_mass: weight for the mass conservation term
        alpha_dry: relative weight for the 'dry' part
        threshold: value above which a cell is considered 'wet'
        eps: small value to avoid divisions by zero
        normalize_mass: if True, divides the mass loss by the number of elements
        """
        super(MAEMassConservationAndWetDryLoss, self).__init__()
        self.alpha_mass = alpha_mass
        self.alpha_dry = alpha_dry
        self.threshold = threshold
        self.eps = eps
        self.normalize_mass = normalize_mass

    def forward(self, y_pred, y_true):
        # --- Wet vs Dry ---
        wet_mask = (y_true >= self.threshold).float()
        dry_mask = (y_true < self.threshold).float()
        N_wet = torch.sum(wet_mask)
        N_dry = torch.sum(dry_mask)
        abs_err = torch.abs(y_true - y_pred)
        wet_loss = torch.sum(abs_err * wet_mask) / torch.clamp(N_wet, min=1.0)
        dry_loss = torch.sum(abs_err * dry_mask) / torch.clamp(N_dry, min=1.0)
        wet_dry_loss = wet_loss + self.alpha_dry * dry_loss

        # --- Mass conservation ---
        mass_diff = torch.sum(y_pred) - torch.sum(y_true)
        if self.normalize_mass:
            mass_loss = torch.abs(mass_diff) / y_true.numel()
        else:
            mass_loss = torch.abs(mass_diff)

        # --- Total ---
        total_loss = wet_dry_loss + self.alpha_mass * mass_loss
        return total_loss


class SoftCSILoss(nn.Module):
    def __init__(self, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """
        SoftCSI (Soft IoU) Loss with a smoothed threshold.

        Args:
            threshold: depth threshold for considering 'wet'
            eps: small value to avoid divisions by zero
            smooth_factor: controls how abrupt the transition around the threshold is
        """
        super(SoftCSILoss, self).__init__()
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes do not match: pred={y_pred.shape}, true={y_true.shape}")

        # Flatten
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        # Convert to a "probability of being flooded" using a smoothed sigmoid
        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        # Soft IoU
        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        return 1.0 - soft_csi

class MAESoftCSILoss(nn.Module):
    def __init__(self, alpha_softcsi=1.0, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """
        Combined loss: MAE + alpha_softcsi * (1 - SoftCSI)

        Args:
            alpha_softcsi: weight of the SoftCSI term
            threshold: depth threshold for considering 'wet'
            eps: small value to avoid divisions by zero
            smooth_factor: controls how abrupt the transition around the threshold is
        """
        super(MAESoftCSILoss, self).__init__()
        self.alpha_softcsi = alpha_softcsi
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes do not match when computing the loss: pred={y_pred.shape}, true={y_true.shape}")

        # --- MAE ---
        mae_loss = torch.mean(torch.abs(y_pred - y_true))

        # --- SoftCSI ---
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        softcsi_loss = 1.0 - soft_csi

        # --- Total ---
        total_loss = mae_loss + self.alpha_softcsi * softcsi_loss
        return total_loss

class MSESoftCSILoss(nn.Module):
    def __init__(self, alpha_softcsi=1.0, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """
        Combined loss: MSE + alpha_softcsi * (1 - SoftCSI)

        Args:
            alpha_softcsi: weight of the SoftCSI term
            threshold: depth threshold for considering 'wet'
            eps: small value to avoid divisions by zero
            smooth_factor: controls how abrupt the transition around the threshold is
        """
        super(MSESoftCSILoss, self).__init__()
        self.alpha_softcsi = alpha_softcsi
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes do not match when computing the loss: pred={y_pred.shape}, true={y_true.shape}")

        # --- MSE ---
        mse_loss = F.mse_loss(y_pred, y_true, reduction='mean')

        # --- SoftCSI ---
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        softcsi_loss = 1.0 - soft_csi

        # --- Total ---
        total_loss = mse_loss + self.alpha_softcsi * softcsi_loss
        return total_loss
    
class MAEMSELoss(nn.Module):
    def __init__(self, omega_mse=1.0):
        super(MAEMSELoss, self).__init__()
        self.omega_mse = omega_mse

    def forward(self, y_pred, y_true):
        mae_loss = F.l1_loss(y_pred, y_true, reduction='mean')
        mse_loss = F.mse_loss(y_pred, y_true, reduction='mean')
        total_loss = mae_loss + self.omega_mse * mse_loss
        return total_loss

class WetMAEWithSoftCSILoss(nn.Module):
    def __init__(self, alpha_softcsi=1.0, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        super(WetMAEWithSoftCSILoss, self).__init__()
        self.alpha_softcsi = alpha_softcsi
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        # --- Wet MAE ---
        wet_mask = (y_true >= self.threshold).float()
        N_wet = torch.sum(wet_mask) + self.eps
        abs_err = torch.abs(y_true - y_pred)
        wet_loss = torch.sum(abs_err * wet_mask) / N_wet

        # --- SoftCSI ---
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)
        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)
        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection
        soft_csi = intersection / (union + self.eps)
        softcsi_loss = 1.0 - soft_csi

        total_loss = wet_loss + self.alpha_softcsi * softcsi_loss
        return total_loss

def set_seed(seed):
    """Cheap: sets the Python, NumPy and PyTorch seeds. No performance cost."""
    random.seed(seed)                 # Python
    np.random.seed(seed)              # NumPy
    torch.manual_seed(seed)           # PyTorch CPU
    torch.cuda.manual_seed(seed)      # PyTorch GPU
    torch.cuda.manual_seed_all(seed)  # PyTorch multi-GPU

def enable_deterministic_cudnn():
    """Expensive: deterministic cuDNN/cuBLAS kernels. Only for bit-for-bit reproducibility."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)


def precompute_first_layer_tensor(raw_model, X_coarse, X_topo, device, batch_size=32):
    """
    Precomputes once in FP32 the deterministic first-layer interpolation
    (ResizeWithClassicalSubGrid or ResizeWithBicubic) to avoid repeating torch.sort/cumsum
    thousands of times during the epoch loop. Result is bit-for-bit identical in FP32.
    """
    n_samples = X_coarse.shape[0]
    if n_samples == 0:
        return X_coarse
    fine_h, fine_w = X_topo.shape[1], X_topo.shape[2]
    coarse_c = X_coarse.shape[3]
    out_device = X_coarse.device
    out_tensor = torch.empty((n_samples, fine_h, fine_w, coarse_c), dtype=torch.float32, device=out_device)

    is_sg = hasattr(raw_model, 'group_size_rows')
    resizer = (
        ResizeWithClassicalSubGrid(fine_h, fine_w).to(device)
        if is_sg else ResizeWithBicubic(fine_h, fine_w).to(device)
    )

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            cb = X_coarse[start:end].to(device, dtype=torch.float32, non_blocking=True)
            if is_sg:
                tb_dem = X_topo[start:end, :, :, :1].to(device, dtype=torch.float32, non_blocking=True)
                interp_b = resizer(
                    cb, tb_dem,
                    group_size_rows=raw_model.group_size_rows,
                    group_size_cols=raw_model.group_size_cols
                )
            else:
                interp_b = resizer(cb)
            out_tensor[start:end] = interp_b.to(out_device, non_blocking=True)
    return out_tensor


def precompute_and_pack_nchw_tensor(raw_model, X_coarse, X_topo, device, batch_size=128):
    """
    Precomputes once in FP32 the deterministic first layer (SubGrid or Bicubic) and packs
    [X_interp, X_topo] directly into contiguous NCHW format (N, C_coarse + C_topo, H_fine, W_fine).
    Result is 100% bit-for-bit identical (0 ULP) compared to doing index_select + permute + cat at each step,
    removing 2 extra permutes, 1 cat and 1 index_select in each of the 4,410 batches per epoch.
    """
    n_samples = X_coarse.shape[0]
    fine_h, fine_w = X_topo.shape[1], X_topo.shape[2]
    coarse_c = X_coarse.shape[3]
    topo_c = X_topo.shape[3]
    out_device = X_coarse.device
    packed = torch.empty((n_samples, coarse_c + topo_c, fine_h, fine_w), dtype=torch.float32, device=out_device)
    if n_samples == 0:
        return packed

    is_sg = hasattr(raw_model, 'group_size_rows')
    resizer = (
        ResizeWithClassicalSubGrid(fine_h, fine_w).to(device)
        if is_sg else ResizeWithBicubic(fine_h, fine_w).to(device)
    )

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            cb = X_coarse[start:end].to(device, dtype=torch.float32, non_blocking=True)
            tb = X_topo[start:end].to(device, dtype=torch.float32, non_blocking=True)
            if is_sg:
                interp_b = resizer(
                    cb, tb[:, :, :, :1],
                    group_size_rows=raw_model.group_size_rows,
                    group_size_cols=raw_model.group_size_cols
                )
            else:
                interp_b = resizer(cb)
            packed[start:end, :coarse_c] = interp_b.permute(0, 3, 1, 2).to(out_device, non_blocking=True)
            packed[start:end, coarse_c:] = tb.permute(0, 3, 1, 2).to(out_device, non_blocking=True)
    return packed


def train_unet_with_callbacks_pytorch(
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
    world_size=1, rank=0, SEED=42,
    use_distributed_sampler=False,
    shard_val_with_sampler=False,
    lr_patience=5,
    lr_factor=0.75,
    lr_warmup_epochs=0,
    warmup_start_lr=None,
    num_workers=2,
    drop_last_train=False,
    keep_data_on_gpu=True,
    preinterpolated_inputs=False,
    precision_mode='fp32',
    exec_model=None,
    graph_stream=None
):
    """
    Trains the U-Net model with learning rate scheduling and early stopping.
    Supports VRAM-resident batching (zero DataLoader overhead on GH200),
    precomputed + NCHW-packed first-layer SubGrid/Bicubic, pre-cropped contiguous targets,
    manual whole-step CUDA Graphs (train + val) compatible with DDP & SyncBatchNorm,
    async GPU loss accumulation, torch.compile and optional AMP ('fp32' | 'bf16' | 'fp16').
    """
    precision_mode = str(precision_mode).strip().lower()
    if precision_mode not in ('fp32', 'bf16', 'fp16'):
        raise ValueError(f"Unsupported precision_mode='{precision_mode}'. Choose 'fp32', 'bf16', or 'fp16'.")
    if precision_mode == 'bf16' and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        if rank == 0:
            print("⚠️  The GPU does not support native BF16; falling back to FP16.")
        precision_mode = 'fp16'

    use_amp = (precision_mode in ('bf16', 'fp16')) and str(device).startswith('cuda')
    amp_dtype = torch.bfloat16 if precision_mode == 'bf16' else (torch.float16 if precision_mode == 'fp16' else torch.float32)
    use_scaler = (precision_mode == 'fp16') and use_amp
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    raw_model = model.module if hasattr(model, 'module') else model
    fwd_model = exec_model if exec_model is not None else model
    eval_fwd_model = exec_model if exec_model is not None else raw_model
    use_gpu_resident = bool(keep_data_on_gpu) and str(device).startswith('cuda')
    packed_nchw = (X_train[1] is None)

    if use_gpu_resident:
        # Tensors stay directly in the GH200's HBM3 (no round trips to CPU/DataLoader)
        X_train_coarse_tensor = X_train[0].to(device, non_blocking=True)
        X_train_topo_tensor = None if packed_nchw else X_train[1].to(device, non_blocking=True)
        y_train_tensor = y_train.to(device, non_blocking=True)
        X_val_coarse_tensor = X_val[0].to(device, non_blocking=True)
        X_val_topo_tensor = None if packed_nchw else X_val[1].to(device, non_blocking=True)
        y_val_tensor = y_val.to(device, non_blocking=True)
    else:
        # Classic mode on CPU with DataLoader
        X_train_coarse_tensor = X_train[0].cpu()
        X_train_topo_tensor = None if packed_nchw else X_train[1].cpu()
        y_train_tensor = y_train.cpu()
        X_val_coarse_tensor = X_val[0].cpu()
        X_val_topo_tensor = None if packed_nchw else X_val[1].cpu()
        y_val_tensor = y_val.cpu()

    # Single contiguous pre-crop of y_train_tensor and y_val_tensor to the UNet output spatial size
    if X_train_coarse_tensor.shape[0] > 0:
        was_training = raw_model.training
        raw_model.eval()
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            sample_c = X_train_coarse_tensor[:1].to(device, dtype=torch.float32)
            sample_t = None if packed_nchw else X_train_topo_tensor[:1].to(device, dtype=torch.float32)
            sample_out = type(raw_model).forward(raw_model, sample_c, sample_t, preinterpolated_inputs)
            H_pred_init, W_pred_init = sample_out.shape[1:3]
            del sample_c, sample_t, sample_out
        if was_training:
            raw_model.train()
        if y_train_tensor.shape[1] != H_pred_init or y_train_tensor.shape[2] != W_pred_init:
            ch_y = (y_train_tensor.shape[1] - H_pred_init) // 2
            cw_y = (y_train_tensor.shape[2] - W_pred_init) // 2
            y_train_tensor = y_train_tensor[:, ch_y:y_train_tensor.shape[1] - ch_y, cw_y:y_train_tensor.shape[2] - cw_y, :].contiguous()
        if y_val_tensor.shape[1] != H_pred_init or y_val_tensor.shape[2] != W_pred_init:
            ch_v = (y_val_tensor.shape[1] - H_pred_init) // 2
            cw_v = (y_val_tensor.shape[2] - W_pred_init) // 2
            y_val_tensor = y_val_tensor[:, ch_v:y_val_tensor.shape[1] - ch_v, cw_v:y_val_tensor.shape[2] - cw_v, :].contiguous()

    if MASK_FINE_MAP_TO_THRESHOLD:
        assert y_min is not None and y_max is not None, "y_min and y_max are required to apply the threshold on normalized data."
        norm_threshold = (float(error_threshold) - float(y_min)) / (float(y_max) - float(y_min) + 1e-8)
        zero_val = torch.zeros((), dtype=y_train_tensor.dtype, device=y_train_tensor.device)
        y_train_tensor = torch.where(y_train_tensor < norm_threshold, zero_val, y_train_tensor)

    # In manual multi-GPU sharding, equalize the number of samples if len(train_loader) would otherwise differ between ranks (avoids deadlock in DDP backward)
    if (not use_distributed_sampler) and world_size > 1 and dist.is_initialized():
        n_local_t = torch.tensor([X_train_coarse_tensor.shape[0], X_train_coarse_tensor.shape[0]], dtype=torch.long, device=device)
        n_min_t = n_local_t[:1].clone()
        n_max_t = n_local_t[1:].clone()
        dist.all_reduce(n_min_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(n_max_t, op=dist.ReduceOp.MAX)
        n_min, n_max = int(n_min_t.item()), int(n_max_t.item())
        if math.ceil(n_min / batch_size) != math.ceil(n_max / batch_size):
            if rank == 0:
                print(f"⚠️  [DDP manual sharding] Trimming train shards to {n_min} samples/rank (previously up to {n_max}) to equalize the number of batches and avoid NCCL deadlock.")
            X_train_coarse_tensor = X_train_coarse_tensor[:n_min]
            if X_train_topo_tensor is not None:
                X_train_topo_tensor = X_train_topo_tensor[:n_min]
            y_train_tensor = y_train_tensor[:n_min]

    n_train_total = X_train_coarse_tensor.shape[0]
    n_val_total = X_val_coarse_tensor.shape[0]

    g = torch.Generator()
    g.manual_seed(SEED + rank if not use_distributed_sampler else SEED)

    if use_distributed_sampler and world_size > 1:
        train_sampler = DistributedSampler(
            range(n_train_total), num_replicas=world_size, rank=rank,
            shuffle=True, seed=SEED, drop_last=drop_last_train
        )
    else:
        train_sampler = None

    if shard_val_with_sampler and world_size > 1:
        val_sampler = DistributedSampler(
            range(n_val_total), num_replicas=world_size, rank=rank,
            shuffle=False, drop_last=False
        )
    else:
        val_sampler = None

    if use_gpu_resident:
        n_train_rank = len(train_sampler) if train_sampler is not None else (
            (n_train_total // batch_size) * batch_size if drop_last_train else n_train_total
        )
        num_train_batches = max(1, math.ceil(n_train_rank / batch_size))
        val_indices_gpu = (
            torch.tensor(list(val_sampler), dtype=torch.long, device=device)
            if val_sampler is not None else None
        )
        n_val_rank = int(val_indices_gpu.numel()) if val_indices_gpu is not None else n_val_total
        num_val_batches = max(1, math.ceil(n_val_rank / batch_size))
        train_loader = None
        val_loader = None
    else:
        loader_kwargs = dict(
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=g,
            persistent_workers=(num_workers > 0),
        )
        if num_workers > 0:
            loader_kwargs['prefetch_factor'] = 2

        if packed_nchw:
            train_dataset = torch.utils.data.TensorDataset(X_train_coarse_tensor, y_train_tensor)
            val_dataset = torch.utils.data.TensorDataset(X_val_coarse_tensor, y_val_tensor)
        else:
            train_dataset = torch.utils.data.TensorDataset(X_train_coarse_tensor, X_train_topo_tensor, y_train_tensor)
            val_dataset = torch.utils.data.TensorDataset(X_val_coarse_tensor, X_val_topo_tensor, y_val_tensor)

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=(train_sampler is None),
            sampler=train_sampler, drop_last=(drop_last_train if train_sampler is None else False),
            **loader_kwargs
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, sampler=val_sampler, **loader_kwargs)
        num_train_batches = len(train_loader)
        num_val_batches = len(val_loader)

    def _iter_train_batches(epoch_idx):
        if use_gpu_resident:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch_idx)
                perm_gpu = torch.tensor(list(train_sampler), dtype=torch.long, device=device)
            else:
                perm_cpu = torch.randperm(n_train_total, generator=g)
                if drop_last_train:
                    perm_cpu = perm_cpu[: (n_train_total // batch_size) * batch_size]
                perm_gpu = perm_cpu.to(device, non_blocking=True)
            for s in range(0, perm_gpu.numel(), batch_size):
                idx_b = perm_gpu[s:s + batch_size]
                yield (
                    X_train_coarse_tensor.index_select(0, idx_b),
                    None if packed_nchw else X_train_topo_tensor.index_select(0, idx_b),
                    y_train_tensor.index_select(0, idx_b),
                )
        else:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch_idx)
            if packed_nchw:
                for cb, fb in train_loader:
                    yield cb.to(device, non_blocking=True), None, fb.to(device, non_blocking=True)
            else:
                for cb, tb, fb in train_loader:
                    yield (
                        cb.to(device, non_blocking=True),
                        tb.to(device, non_blocking=True),
                        fb.to(device, non_blocking=True),
                    )

    def _iter_val_batches():
        if use_gpu_resident:
            if val_indices_gpu is not None:
                for s in range(0, val_indices_gpu.numel(), batch_size):
                    idx_b = val_indices_gpu[s:s + batch_size]
                    yield (
                        X_val_coarse_tensor.index_select(0, idx_b),
                        None if packed_nchw else X_val_topo_tensor.index_select(0, idx_b),
                        y_val_tensor.index_select(0, idx_b),
                    )
            else:
                # Zero-cost contiguous views directly in HBM3
                for s in range(0, n_val_total, batch_size):
                    e = min(s + batch_size, n_val_total)
                    yield (
                        X_val_coarse_tensor[s:e],
                        None if packed_nchw else X_val_topo_tensor[s:e],
                        y_val_tensor[s:e],
                    )
        else:
            if packed_nchw:
                for cb, fb in val_loader:
                    yield cb.to(device, non_blocking=True), None, fb.to(device, non_blocking=True)
            else:
                for cb, tb, fb in val_loader:
                    yield (
                        cb.to(device, non_blocking=True),
                        tb.to(device, non_blocking=True),
                        fb.to(device, non_blocking=True),
                    )

    def _crop_to_pred(outputs_t, fine_b):
        H_pred, W_pred = outputs_t.shape[1:3]
        H_true_y, W_true_y = fine_b.shape[1:3]
        if H_true_y != H_pred or W_true_y != W_pred:
            crop_h_y = (H_true_y - H_pred) // 2
            crop_w_y = (W_true_y - W_pred) // 2
            fine_b = fine_b[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]
        return fine_b

    def _accum_val_metrics(val_out, fine_b_val, v_loss_acc, v_mae_acc):
        fine_b_val = _crop_to_pred(val_out, fine_b_val)
        val_outputs_fp32 = val_out.float()
        fine_batch_val_fp32 = fine_b_val.float()
        val_loss = criterion(val_outputs_fp32, fine_batch_val_fp32)

        val_outputs_denorm = val_outputs_fp32
        fine_batch_val_denorm = fine_batch_val_fp32
        if y_scale is not None:
            val_outputs_denorm = val_outputs_fp32 * y_scale + y_min_f
            fine_batch_val_denorm = fine_batch_val_fp32 * y_scale + y_min_f
        if log1p_exp1m_transform:
            val_outputs_denorm = torch.expm1(val_outputs_denorm)
            fine_batch_val_denorm = torch.expm1(fine_batch_val_denorm)
        if clip_value_min is not None:
            val_outputs_denorm = torch.clamp(val_outputs_denorm, min=clip_value_min)
        if clip_value_max is not None:
            val_outputs_denorm = torch.clamp(val_outputs_denorm, max=clip_value_max)

        v_loss_acc.add_(val_loss.detach().to(torch.float64))
        v_mae_acc.add_(F.l1_loss(val_outputs_denorm, fine_batch_val_denorm).detach().to(torch.float64))

    # To monitor and track the evolution of the metrics (Python scalars: avoids extra synchronous .item() calls)
    best_val_loss = float('inf')
    patience_counter = 0
    ever_saved = False
    if rank == 0 and model_save_path:
        os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)

    history = {
        'loss_sync': [], 'val_loss_sync': [],
        'val_denorm_mae_sync': [],
        'lr': [],
        'epoch_time_s': []
    }

    target_lr = float(optimizer.param_groups[0]['lr'])
    start_lr = float(warmup_start_lr) if (warmup_start_lr is not None and float(warmup_start_lr) < target_lr) else target_lr
    if lr_warmup_epochs <= 0 or start_lr >= target_lr:
        lr_warmup_epochs = 0

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=lr_factor, patience=lr_patience, min_lr=1e-10)

    y_scale = (float(y_max) - float(y_min) + 1e-8) if (y_min is not None and y_max is not None) else None
    y_min_f = float(y_min) if y_min is not None else None

    # --- Optional setup of manual CUDA Graphs (train_graph + val_graph) ---
    num_full_train_batches = (n_train_rank // batch_size) if use_gpu_resident else 0
    rem_train = (n_train_rank % batch_size) if use_gpu_resident else 0
    num_full_val_batches = (n_val_rank // batch_size) if use_gpu_resident else 0
    rem_val = (n_val_rank % batch_size) if use_gpu_resident else 0

    local_can_cudagraph = (
        1 if (
            use_gpu_resident
            and (graph_stream is not None)
            and (not use_scaler)
            and (num_full_train_batches >= 12)
            and (num_full_val_batches >= 1)
        ) else 0
    )
    if dist.is_initialized() and world_size > 1 and str(device).startswith('cuda'):
        cg_flag_t = torch.tensor(local_can_cudagraph, dtype=torch.int32, device=device)
        dist.all_reduce(cg_flag_t, op=dist.ReduceOp.MIN)
        can_cudagraph = (int(cg_flag_t.item()) == 1)
    else:
        can_cudagraph = (local_can_cudagraph == 1)

    running_loss_t = torch.zeros((), dtype=torch.float64, device=device)
    val_running_loss_t = torch.zeros((), dtype=torch.float64, device=device)
    val_running_denorm_mae_t = torch.zeros((), dtype=torch.float64, device=device)

    train_graph = None
    val_graph = None
    if can_cudagraph:
        t_cg0 = time.time()
        init_perm = torch.arange(num_full_train_batches * batch_size, dtype=torch.long, device=device) % n_train_total
        perm_gpu_2d = init_perm.view(num_full_train_batches, batch_size).contiguous()
        train_step_ptr = torch.zeros((1,), dtype=torch.long, device=device)

        val_idx_all = (
            val_indices_gpu if val_indices_gpu is not None
            else torch.arange(n_val_total, dtype=torch.long, device=device)
        )
        val_idx_2d = val_idx_all[: num_full_val_batches * batch_size].view(num_full_val_batches, batch_size).contiguous()
        val_tail_idx = val_idx_all[num_full_val_batches * batch_size :] if rem_val > 0 else None
        val_step_ptr = torch.zeros((1,), dtype=torch.long, device=device)

        def _graphed_train_step():
            idx_b = perm_gpu_2d.index_select(0, train_step_ptr).view(-1)
            train_step_ptr.add_(1)
            cb = X_train_coarse_tensor.index_select(0, idx_b)
            tb = None if packed_nchw else X_train_topo_tensor.index_select(0, idx_b)
            fb = y_train_tensor.index_select(0, idx_b)
            optimizer.zero_grad(set_to_none=False)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                outputs = fwd_model(cb, tb, preinterpolated_inputs)
            fb = _crop_to_pred(outputs, fb)
            loss = criterion(outputs.float(), fb.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss_t.add_(loss.detach().to(torch.float64))

        def _graphed_val_step():
            idx_b = val_idx_2d.index_select(0, val_step_ptr).view(-1)
            val_step_ptr.add_(1)
            cb = X_val_coarse_tensor.index_select(0, idx_b)
            tb = None if packed_nchw else X_val_topo_tensor.index_select(0, idx_b)
            fb = y_val_tensor.index_select(0, idx_b)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                vo = eval_fwd_model(cb, tb, preinterpolated_inputs)
            _accum_val_metrics(vo, fb, val_running_loss_t, val_running_denorm_mae_t)

        # 1) Clone the exact initial state, run 12 warmup iterations on a side stream
        #    (mandatory in PyTorch DDP >= 11 to finish _rebuild_buckets and stabilize cuDNN/allocator)
        #    and restore everything in-place (without changing any data_ptr) before capturing the graph.
        init_sd = {k: v.clone() for k, v in raw_model.state_dict().items()}
        torch.cuda.synchronize(device)
        model.train()
        with torch.cuda.stream(graph_stream):
            for _ in range(12):
                train_step_ptr.zero_()
                _graphed_train_step()
            with torch.no_grad():
                for k, v in raw_model.state_dict().items():
                    v.copy_(init_sd[k])
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.zero_()
                    st = optimizer.state.get(p, None)
                    if st:
                        if 'step' in st and isinstance(st['step'], torch.Tensor):
                            st['step'].zero_()
                        if 'exp_avg' in st:
                            st['exp_avg'].zero_()
                        if 'exp_avg_sq' in st:
                            st['exp_avg_sq'].zero_()
                        if 'max_exp_avg_sq' in st:
                            st['max_exp_avg_sq'].zero_()
                running_loss_t.zero_()
                train_step_ptr.zero_()
        del init_sd
        torch.cuda.synchronize(device)

        # 2) Capture train_graph
        train_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(train_graph, stream=graph_stream, capture_error_mode="thread_local"):
            _graphed_train_step()
        torch.cuda.synchronize(device)

        # 3) Warm up 3 validation steps and capture val_graph sharing the same memory pool
        model.eval()
        with torch.no_grad(), torch.cuda.stream(graph_stream):
            for _ in range(3):
                val_step_ptr.zero_()
                _graphed_val_step()
            val_running_loss_t.zero_()
            val_running_denorm_mae_t.zero_()
            val_step_ptr.zero_()
        torch.cuda.synchronize(device)

        val_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(
            val_graph, pool=train_graph.pool(), stream=graph_stream, capture_error_mode="thread_local"
        ):
            _graphed_val_step()
        torch.cuda.synchronize(device)

        if rank == 0:
            print(f"⚡ Captured full-step CUDA Graphs (train={num_full_train_batches} steps, val={num_full_val_batches} steps) in {time.time() - t_cg0:.2f} s")

    start_time = time.time()
    if rank == 0:
        print("🚀 Starting training...")
        print(f"📊 Training dataset loaded on rank {rank}: {n_train_total} samples ({num_train_batches} steps/epoch, sampler={'DistributedSampler' if train_sampler is not None else 'local'})")
        print(f"📊 Validation dataset on rank {rank}: {n_val_total} samples ({num_val_batches} batches)")
        print(f"⚙️  Batch size per rank: {batch_size} | Effective batch size: {batch_size * world_size}")
        print(f"⚡ GPU-resident: {use_gpu_resident} | Packed NCHW: {packed_nchw} | Precomputed 1st layer: {preinterpolated_inputs} | CUDAGraphs: {can_cudagraph} | Precision: {precision_mode.upper()}")
        print(f"🔄 Max epochs: {epochs} | EarlyStopping patience: {early_stopping_patience} | ReduceLROnPlateau patience: {lr_patience} (factor={lr_factor})")
        if lr_warmup_epochs > 0:
            print(f"📉 Learning rate: warmup {start_lr:.9f} -> {target_lr:.9f} over {lr_warmup_epochs} epochs")
        else:
            print(f"📉 Initial learning rate: {target_lr:.9f}")
        print(f"Using device (rank {rank}): {device}")
        print("-" * 50)

    gc_was_enabled = gc.isenabled()
    if can_cudagraph and gc_was_enabled:
        gc.collect()
        gc.disable()

    try:
        for epoch in range(epochs):
            epoch_t0 = time.time()
            if lr_warmup_epochs > 0 and epoch < lr_warmup_epochs:
                warmup_lr = start_lr + (target_lr - start_lr) * float(epoch + 1) / float(lr_warmup_epochs)
                for pg in optimizer.param_groups:
                    if isinstance(pg['lr'], torch.Tensor):
                        pg['lr'].fill_(warmup_lr)
                    else:
                        pg['lr'] = warmup_lr

            if can_cudagraph:
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                    perm_cpu = torch.tensor(list(train_sampler), dtype=torch.long)
                else:
                    perm_cpu = torch.randperm(n_train_total, generator=g)
                    if drop_last_train:
                        perm_cpu = perm_cpu[: num_full_train_batches * batch_size]

                default_s = torch.cuda.current_stream(device)
                model.train()
                with torch.cuda.stream(graph_stream):
                    graph_stream.wait_stream(default_s)
                    perm_main_cpu = perm_cpu[: num_full_train_batches * batch_size].view(num_full_train_batches, batch_size)
                    perm_gpu_2d.copy_(perm_main_cpu, non_blocking=True)
                    running_loss_t.zero_()
                    train_step_ptr.zero_()
                    for _ in range(num_full_train_batches):
                        train_graph.replay()

                    if rem_train > 0:
                        tail_idx = perm_cpu[num_full_train_batches * batch_size :].to(device, non_blocking=True)
                        cb = X_train_coarse_tensor.index_select(0, tail_idx)
                        tb = None if packed_nchw else X_train_topo_tensor.index_select(0, tail_idx)
                        fb = y_train_tensor.index_select(0, tail_idx)
                        optimizer.zero_grad(set_to_none=False)
                        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                            outputs = fwd_model(cb, tb, preinterpolated_inputs)
                        fb = _crop_to_pred(outputs, fb)
                        loss = criterion(outputs.float(), fb.float())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        running_loss_t.add_(loss.detach().to(torch.float64))

                    model.eval()
                    with torch.no_grad():
                        val_running_loss_t.zero_()
                        val_running_denorm_mae_t.zero_()
                        val_step_ptr.zero_()
                        for _ in range(num_full_val_batches):
                            val_graph.replay()

                        if rem_val > 0 and val_tail_idx is not None:
                            cb = X_val_coarse_tensor.index_select(0, val_tail_idx)
                            tb = None if packed_nchw else X_val_topo_tensor.index_select(0, val_tail_idx)
                            fb = y_val_tensor.index_select(0, val_tail_idx)
                            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                                vo = eval_fwd_model(cb, tb, preinterpolated_inputs)
                            _accum_val_metrics(vo, fb, val_running_loss_t, val_running_denorm_mae_t)

                default_s.wait_stream(graph_stream)
            else:
                model.train() #! training
                running_loss_t.zero_()

                for coarse_batch, topo_batch, fine_batch in _iter_train_batches(epoch):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        outputs = fwd_model(coarse_batch, topo_batch, preinterpolated_inputs)

                    fine_batch = _crop_to_pred(outputs, fine_batch)

                    # Loss always in pure FP32 to protect the 1 mm threshold, the 1e-4 sigmoid and the volume sums
                    loss = criterion(outputs.float(), fine_batch.float())

                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #! we clip the gradient to avoid it from exploding
                        optimizer.step()

                    running_loss_t += loss.detach().to(torch.float64)

                model.eval() #! validation
                val_running_loss_t.zero_()
                val_running_denorm_mae_t.zero_()

                with torch.no_grad():
                    for coarse_batch_val, topo_batch_val, fine_batch_val in _iter_val_batches():
                        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                            val_outputs = eval_fwd_model(coarse_batch_val, topo_batch_val, preinterpolated_inputs)
                        _accum_val_metrics(val_outputs, fine_batch_val, val_running_loss_t, val_running_denorm_mae_t)

            #! === SYNCHRONIZE across all ranks in ONE collective call per epoch ===
            sync_metrics_t = torch.stack([
                running_loss_t / max(1, num_train_batches),
                val_running_loss_t / max(1, num_val_batches),
                val_running_denorm_mae_t / max(1, num_val_batches),
            ])
            if dist.is_initialized() and world_size > 1:
                dist.all_reduce(sync_metrics_t, op=dist.ReduceOp.SUM)
                sync_metrics_t /= world_size
            avg_train_loss_sync, avg_val_loss_sync, avg_val_denorm_mae_sync = sync_metrics_t.tolist()
            epoch_dt = time.time() - epoch_t0

            # We step the scheduler with avg_val_loss_sync so it is based on the model's global performance
            if epoch >= lr_warmup_epochs:
                scheduler.step(avg_val_loss_sync)

            cur_lr_f = float(optimizer.param_groups[0]['lr'])

            #! === Synchronized EARLY STOPPING ===
            if avg_val_loss_sync < best_val_loss:
                best_val_loss = avg_val_loss_sync
                patience_counter = 0
                ever_saved = True
                
                if rank == 0: # only rank 0 saves the model
                    torch.save(raw_model.state_dict(), model_save_path)
                    print(f"Epoch {epoch+1}/{epochs}: val_loss improved to {best_val_loss:.9f}, saving model. ({epoch_dt:.2f} s/epoch)")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if rank == 0:
                        print(f"⏹️ Early stopping triggered at epoch {epoch+1}/{epochs} ({epoch_dt:.2f} s/epoch)")
                    break
            
            #! === LOGGING and saving the synchronized HISTORY ===
            if rank == 0:
                print(f'Epoch {epoch+1}/{epochs}, Sync Val Loss: {avg_val_loss_sync:.9f}, '
                      f'Best Val Loss: {best_val_loss:.9f}, '
                      f'Sync Val Denorm MAE: {avg_val_denorm_mae_sync:.9f}, '
                      f'Patience: {patience_counter}/{early_stopping_patience}, '
                      f'lr: {cur_lr_f:.9f}, time: {epoch_dt:.2f}s')

            history['loss_sync'].append(avg_train_loss_sync)
            history['val_loss_sync'].append(avg_val_loss_sync)
            history['val_denorm_mae_sync'].append(avg_val_denorm_mae_sync)
            history['lr'].append(cur_lr_f)
            history['epoch_time_s'].append(epoch_dt)

            if can_cudagraph and gc_was_enabled and ((epoch + 1) % 50 == 0):
                gc.collect()
    finally:
        if can_cudagraph and gc_was_enabled:
            gc.enable()

    if not ever_saved and rank == 0 and model_save_path and not os.path.exists(model_save_path):
        print("⚠️  val_loss never improved (NaN/Inf?); saving current model state as fallback.")
        torch.save(raw_model.state_dict(), model_save_path)

    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        print(f"✅ Training completed (rank {rank})")
        end_time = time.time()
        elapsed = end_time - start_time
        print("-" * 50)
        print(f"⏱️  Training started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
        print(f"⏱️  Training ended at:   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        print(f"⏱️  Total training time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    return history

def plot_training_history(history, save_path='results/training_history'):
    """
    Visualizes and saves the training history and plots for PyTorch.

    Saves:
    - A PNG plot of the training curves.
    - A PKL file with the `history` dictionary.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('PyTorch U-Net Training History', fontsize=16)

    # Loss (denormalized)
    axes[0, 0].plot(history['loss_sync'], label='Training Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss_sync'], label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # MSE (denormalized)
    axes[0, 1].axis('off')
    # axes[0, 1].plot(history['denorm_mse_sync'], label='Training MSE', linewidth=2)
    # axes[0, 1].plot(history['val_denorm_mse_sync'], label='Validation MSE', linewidth=2)
    # axes[0, 1].set_title('Mean Squared Error')
    # axes[0, 1].set_xlabel('Epoch')
    # axes[0, 1].set_ylabel('MSE')
    # axes[0, 1].set_yscale('log')
    # axes[0, 1].legend()
    # axes[0, 1].grid(True, alpha=0.3)

    # MAE (denormalized)
    # axes[1, 0].plot(history['denorm_mae_sync'], label='Training MAE', linewidth=2)
    axes[1, 0].plot(history['val_denorm_mae_sync'], label='Validation MAE', linewidth=2)
    axes[1, 0].set_title('Mean Absolute Error')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MAE')
    axes[1, 0].set_yscale('log')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Learning Rate
    axes[1, 1].plot(history['lr'], linewidth=2, color='red')
    axes[1, 1].set_title('Learning Rate')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    fig_path = save_path + '_history_plot.png'
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved training plot to: {fig_path}")

    # Save training history as PKL
    history_path = save_path + '_history.pkl'
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"Saved training history to: {history_path}")

    best_epoch = int(np.argmin(history['val_loss_sync']) + 1)
    best_val_loss = min(history['val_loss_sync'])
    print(f"\nBest epoch: {best_epoch} (val_loss_sync: {best_val_loss:.9f})")

def evaluate_model(model, criterion, X_test, y_test, z_fine_test, # z_fine_test is not used
                           csi_thresholds=(0.001, 0.01, 0.05, 0.1),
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
    Evaluates the model and benchmarks. Returns SUMS and COUNTERS for a correct all_reduce.
    """
    model.eval()
    rank = dist.get_rank() if dist.is_initialized() else 0

    # --- Data Preparation and DataLoader ---
    X_test_coarse_tensor, X_test_topo_tensor = X_test[0].to(device), X_test[1].to(device)
    y_test_tensor = y_test.to(device)

    test_dataset = torch.utils.data.TensorDataset(X_test_coarse_tensor, X_test_topo_tensor, y_test_tensor)
    
    is_distributed = dist.is_initialized() and dist.get_world_size() > 1
    # test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False) if is_distributed else None
    # test_sampler = None #! we do not use it because we split the data in the main
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8, shuffle=False)

    # --- Accumulator Initialization ---
    loss_sum_model, sum_sq_err_model, sum_abs_err_model, count_total_model = 0.0, 0.0, 0.0, 0
    sum_sq_err_masked_model, sum_abs_err_masked_model, count_masked_model = 0.0, 0.0, 0
    vol_rel_error_sum_model, valid_vol_count_model = 0.0, 0
    sum_bias_model = 0.0  # signed sum of (h_pred - h_true) for the mean bias

    sum_sq_err_subgrid, sum_abs_err_subgrid = 0.0, 0.0
    sum_sq_err_masked_subgrid, sum_abs_err_masked_subgrid, count_masked_subgrid = 0.0, 0.0, 0
    vol_rel_error_sum_subgrid, valid_vol_count_subgrid = 0.0, 0
    sum_bias_subgrid = 0.0

    sum_sq_err_bicubic, sum_abs_err_bicubic = 0.0, 0.0
    sum_sq_err_masked_bicubic, sum_abs_err_masked_bicubic, count_masked_bicubic = 0.0, 0.0, 0
    vol_rel_error_sum_bicubic, valid_vol_count_bicubic = 0.0, 0
    sum_bias_bicubic = 0.0

    n_thr = len(csi_thresholds)
    # float64: pixel counts exceed 2^24 at full scale and float32 would lose accuracy
    TP_model      = torch.zeros(n_thr, dtype=torch.float64, device=device); FP_model      = torch.zeros(n_thr, dtype=torch.float64, device=device); FN_model      = torch.zeros(n_thr, dtype=torch.float64, device=device)
    TP_subgrid    = torch.zeros(n_thr, dtype=torch.float64, device=device); FP_subgrid    = torch.zeros(n_thr, dtype=torch.float64, device=device); FN_subgrid    = torch.zeros(n_thr, dtype=torch.float64, device=device)
    TP_bicubic    = torch.zeros(n_thr, dtype=torch.float64, device=device); FP_bicubic    = torch.zeros(n_thr, dtype=torch.float64, device=device); FN_bicubic    = torch.zeros(n_thr, dtype=torch.float64, device=device)

    if save_predictions and predictions_save_path is not None:
        rank_save_path = os.path.join(predictions_save_path, f"test_set_results/rank_{rank}")
        os.makedirs(rank_save_path, exist_ok=True)
    
    # TXT file for detailed per-image metrics
    metrics_file = None 
    if save_txt_with_metrics and predictions_save_path is not None and rank == 0:
        txt_path = predictions_save_path + "_detailed_metrics_per_image.txt"
        os.makedirs(os.path.dirname(txt_path), exist_ok=True) # make sure the directory exists
        metrics_file = open(txt_path, "w")
        # Header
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

            
            
            H_pred, W_pred = outputs.shape[1:3]
            crop_h = (H_true - H_pred) // 2
            crop_w = (W_true - W_pred) // 2
            
            h_true = fine_batch[:, crop_h:H_true - crop_h, crop_w:W_true - crop_w, :]
            h_pred_model = outputs
            h_pred_subgrid = subgrid_outputs[:, crop_h:H_true - crop_h, crop_w:W_true - crop_w, :]
            h_pred_bicubic = bicubic_outputs[:, crop_h:H_true - crop_h, crop_w:W_true - crop_w, :]

            #! (CLIP_VALUE_MIN=0) only applies to the UNet output (unet_model.py:1666-1667), not to Subgrid or Bicubic. Bicubic interpolation produces negative depths that distort their volume and CSI.
            if clip_value_min is not None:
                h_pred_model = torch.clamp(h_pred_model, min=clip_value_min)
                h_pred_subgrid = torch.clamp(h_pred_subgrid, min=clip_value_min)
                h_pred_bicubic = torch.clamp(h_pred_bicubic, min=clip_value_min)
            if clip_value_max is not None:
                h_pred_model = torch.clamp(h_pred_model, max=clip_value_max)
                h_pred_subgrid = torch.clamp(h_pred_subgrid, max=clip_value_max)
                h_pred_bicubic = torch.clamp(h_pred_bicubic, max=clip_value_max)

            loss_sum_model += criterion(h_pred_model, h_true).item()
            num_pixels = h_true.numel()
            count_total_model += num_pixels
            sum_sq_err_model += ((h_pred_model - h_true) ** 2).sum().item()
            sum_abs_err_model += torch.abs(h_pred_model - h_true).sum().item()
            sum_bias_model += (h_pred_model - h_true).sum().item()
            sum_sq_err_subgrid += ((h_pred_subgrid - h_true) ** 2).sum().item()
            sum_abs_err_subgrid += torch.abs(h_pred_subgrid - h_true).sum().item()
            sum_bias_subgrid += (h_pred_subgrid - h_true).sum().item()
            sum_sq_err_bicubic += ((h_pred_bicubic - h_true) ** 2).sum().item()
            sum_abs_err_bicubic += torch.abs(h_pred_bicubic - h_true).sum().item()
            sum_bias_bicubic += (h_pred_bicubic - h_true).sum().item()
            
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

                    # --- Grouping Logic (Patch-Based) ---
                    if PATCH_BASED_MAPPING and NUMBER_OF_SUBDOMAINS is not None:
                        # Initialize accumulators if this is the first element of the group
                        if 'mae_accum' not in locals():
                            mae_accum = 0.0
                            tp_accum, tn_accum, fp_accum, fn_accum = 0, 0, 0, 0
                            samples_in_group = 0

                        # Accumulate
                        mae_accum += mae_i
                        tp_accum += tp_i
                        tn_accum += tn_i
                        fp_accum += fp_i
                        fn_accum += fn_i
                        samples_in_group += 1

                        # Check whether we have completed a group (e.g. 42 images)
                        # We use global_sample_index + 1 because the index is 0-based
                        if (global_sample_index + 1) % NUMBER_OF_SUBDOMAINS == 0:
                            # Compute group means and metrics
                            mae_group = mae_accum / samples_in_group
                            
                            denom_group = tp_accum + fp_accum + fn_accum
                            csi_group = (tp_accum / denom_group) if denom_group > 0 else 1.0
                            if denom_group == 0 and tn_accum > 0: csi_group = 1.0

                            # Write the GROUP line (full Time Step)
                            # The displayed index will be the block (0, 1, 2...) not the image
                            group_idx = (global_sample_index + 1) // NUMBER_OF_SUBDOMAINS
                            metrics_file.write(f"{group_idx:<10} {mae_group:<15.6f} {csi_group:<15.4f} {tp_accum:<10} {tn_accum:<10} {fp_accum:<10} {fn_accum:<10}\n")
                            
                            # Reset accumulators (deleting the variable or zeroing them)
                            del mae_accum 
                    
                    # --- Standard Logic (Per Individual Image) ---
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

            vol_pred_model = torch.sum(h_pred_model, dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_model += (torch.abs(vol_true[vol_mask] - vol_pred_model[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_model += vol_mask.sum().item()

            vol_pred_subgrid = torch.sum(h_pred_subgrid, dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_subgrid += (torch.abs(vol_true[vol_mask] - vol_pred_subgrid[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_subgrid += vol_mask.sum().item()

            vol_pred_bicubic = torch.sum(h_pred_bicubic, dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_bicubic += (torch.abs(vol_true[vol_mask] - vol_pred_bicubic[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_bicubic += vol_mask.sum().item()

            for k, thr in enumerate(csi_thresholds):
                yt = (h_true >= thr)
                yp = (h_pred_model >= thr)
                TP_model[k] += (yt & yp).sum()
                FP_model[k] += ((~yt) & yp).sum()
                FN_model[k] += (yt & (~yp)).sum()
                yp = (h_pred_subgrid >= thr)
                TP_subgrid[k] += (yt & yp).sum()
                FP_subgrid[k] += ((~yt) & yp).sum()
                FN_subgrid[k] += (yt & (~yp)).sum()
                yp = (h_pred_bicubic >= thr)
                TP_bicubic[k] += (yt & yp).sum()
                FP_bicubic[k] += ((~yt) & yp).sum()
                FN_bicubic[k] += (yt & (~yp)).sum()

    if metrics_file is not None:
        metrics_file.close()
        print(f"Detailed per-image metrics saved to: {txt_path}")

    # Layout: [scalars | TP per threshold | FP per threshold | FN per threshold]
    # model: 10 scalars (loss, mse_sum, mae_sum, count, masked_mse_sum, masked_mae_sum, masked_count, vol_sum, vol_count, bias_sum)
    # subgrid/bicubic: 9 scalars (same without loss)
    base_model = torch.tensor([loss_sum_model, sum_sq_err_model, sum_abs_err_model, float(count_total_model),
                               sum_sq_err_masked_model, sum_abs_err_masked_model, float(count_masked_model),
                               vol_rel_error_sum_model, float(valid_vol_count_model), sum_bias_model],
                              dtype=torch.float64, device=device)
    model_metrics = torch.cat([base_model, TP_model, FP_model, FN_model])

    base_sub = torch.tensor([sum_sq_err_subgrid, sum_abs_err_subgrid, float(count_total_model),
                             sum_sq_err_masked_subgrid, sum_abs_err_masked_subgrid, float(count_masked_subgrid),
                             vol_rel_error_sum_subgrid, float(valid_vol_count_subgrid), sum_bias_subgrid],
                            dtype=torch.float64, device=device)
    subgrid_metrics = torch.cat([base_sub, TP_subgrid, FP_subgrid, FN_subgrid])

    base_bic = torch.tensor([sum_sq_err_bicubic, sum_abs_err_bicubic, float(count_total_model),
                             sum_sq_err_masked_bicubic, sum_abs_err_masked_bicubic, float(count_masked_bicubic),
                             vol_rel_error_sum_bicubic, float(valid_vol_count_bicubic), sum_bias_bicubic],
                            dtype=torch.float64, device=device)
    bicubic_metrics = torch.cat([base_bic, TP_bicubic, FP_bicubic, FN_bicubic])

    return model_metrics, subgrid_metrics, bicubic_metrics