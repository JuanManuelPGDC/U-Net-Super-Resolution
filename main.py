import torch
import torch.distributed as dist
import os
import argparse
import numpy as np
from mpi4py import MPI
from torch.utils.data import DataLoader, TensorDataset
from unet_model import (
    MAEMSELoss,
    MAEMassConservationAndWetDryLoss,
    MAESoftCSILoss,
    MSESoftCSILoss,
    ResizeWithBicubic,
    UNetWithTopographicFeatures3,
    UNetWithTopographicFeatures3_SG,
    evaluate_model,
    plot_training_history,
    set_seed,
    train_unet,
)
from data_preparation import (
    diagnose_all_data,
    load_and_split_all_data_paths,
    load_info_model,
    load_local_data,
    normalize_all_datasets_minmax,
    prepare_real_case_inputs,
    print_memory_usage,
)
from data_postprocessing import (
    compute_wet_area,
    confusion_matrix_sim_vs_pred,
    histogram_errors_plot_sim_vs_pred,
    plot_wet_area_vs_time,
    scatter_plot_sim_vs_pred,
    visualize_predictions,
)


def main(global_rank, local_rank, world_size, args, comm):
    try:
        config = load_info_model(args.config)

        # Config variables
        do_training = config.get('DO_TRAINING', False)
        PATCH_BASED_MAPPING = config.get('PATCH_BASED_MAPPING', False)
        NUMBER_OF_SUBDOMAINS = config.get('NUMBER_OF_SUBDOMAINS', None)
        NUMBER_OF_COLUMNS_IN_SUBDOMAINS = config.get('NUMBER_OF_COLUMNS_IN_SUBDOMAINS', None)
        TOPO_DATA_PATHS = config.get('TOPO_DATA_PATHS', None)
        Z_FINE_PATH = config.get('Z_FINE_PATH', None)
        H_COARSE_DATA_PATH = config.get('H_COARSE_DATA_PATH', None)
        H_FINE_DATA_PATH = config.get('H_FINE_DATA_PATH', None)
        WSE_COARSE_DATA_PATH = config.get('WSE_COARSE_DATA_PATH', None)
        WSE_FINE_DATA_PATH = config.get('WSE_FINE_DATA_PATH', None)
        H_COARSE_REAL_CASE_DATA_PATH = config.get('H_COARSE_REAL_CASE_DATA_PATH', None)
        H_FINE_REAL_CASE_DATA_PATH = config.get('H_FINE_REAL_CASE_DATA_PATH', None)
        FIRST_LAYER = config.get('FIRST_LAYER', 'SG')
        HOTSTART = config.get('HOTSTART', False)
        MODEL_SAVE_PATH = config.get('MODEL_SAVE_PATH', 'models/Model.pth')
        NORM_PARAMS_SAVE_PATH = config.get('NORM_PARAMS_SAVE_PATH', 'models/norm_params.pt')
        VISUALIZATION_SAVE_PATH = config.get('VISUALIZATION_SAVE_PATH', 'results/Model/Model')
        HISTORY_SAVE_PATH = config.get('HISTORY_SAVE_PATH', 'results/Model/Model')
        THRESHOLD = config.get('THRESHOLD', 0.001)
        TOTAL_PIXELS_TO_CROP_ON_EACH_DIM = config.get('TOTAL_PIXELS_TO_CROP_ON_EACH_DIM', None)
        CELLSIZE_RATIO = config.get('CELLSIZE_RATIO', None)
        GROUPING_PARAMETER_FOR_SUBGRID_ROWS = config.get('GROUPING_PARAMETER_FOR_SUBGRID_ROWS', 1)
        GROUPING_PARAMETER_FOR_SUBGRID_COLS = config.get('GROUPING_PARAMETER_FOR_SUBGRID_COLS', 1)
        SEED = config.get('SEED', 795236)
        CLIP_VALUE_MIN = config.get('CLIP_VALUE_MIN', None)
        CLIP_VALUE_MAX = config.get('CLIP_VALUE_MAX', None)
        LAST_ACTIVATION_FUNCTION = config.get('LAST_ACTIVATION_FUNCTION', 'nn.ReLU')
        ALPHA_FOR_LEAKY_RELU = config.get('ALPHA_FOR_LEAKY_RELU', 0.01)
        BATCH_SIZE = config.get('BATCH_SIZE', 64)
        EPOCHS = config.get('EPOCHS', 1000)
        INITIAL_LEARNING_RATE = config.get('INITIAL_LEARNING_RATE', 0.0001)
        EARLY_STOPPING_PATIENCE = config.get('EARLY_STOPPING_PATIENCE', 25)
        MASK_FINE_MAP_TO_THRESHOLD = config.get('MASK_FINE_MAP_TO_THRESHOLD', False)
        REPRODUCIBILITY = config.get('REPRODUCIBILITY', False)
        LOG1P_EXP1M_TRANSFORM = config.get('LOG1P_EXP1M_TRANSFORM', False)
        SAVE_PREDICTIONS = config.get('SAVE_PREDICTIONS', False)
        PREDICTIONS_OF_REAL_CASE = config.get('PREDICTIONS_OF_REAL_CASE', False)
        VISUALIZE_PREDICTIONS = config.get('VISUALIZE_PREDICTIONS', False)
        WHICH_LOSS = config.get('WHICH_LOSS', 'MAEMassConservationAndWetDryLoss')
        ALPHA_CSI = config.get('ALPHA_CSI', 0.0)
        BETA_MASS = config.get('BETA_MASS', 0.1)
        LAMBDA_DRY = config.get('LAMBDA_DRY', 5.0)
        ALPHA_CSI_MSE = config.get('ALPHA_CSI_MSE', 0.0)
        OMEGA_MSE = config.get('OMEGA_MSE', 0.0)

        if global_rank == 0:
            print(f"\nMODEL CONFIGURATION:")
            print("-" * 40)
            for key, value in config.items():
                print(f"{key}: {value}")
            print("-" * 40)

        if REPRODUCIBILITY:
            set_seed(SEED)
        
        device = torch.device(f"cuda:{local_rank}")
        print(f"Device for rank {global_rank}: {device}")

        print(f"Rank {global_rank}: Loading and splitting data...")

        # Rank 0 broadcasts file splits so each rank can load only its local subset.
        if global_rank == 0:
            splits, paths = load_and_split_all_data_paths(
                H_COARSE_DATA_PATH,
                H_FINE_DATA_PATH,
                TOPO_DATA_PATHS,
                Z_FINE_PATH,
                random_state=SEED
                )
        else:
            splits, paths = None, None

        splits = comm.bcast(splits, root=0)
        paths = comm.bcast(paths, root=0)

        # Each rank loads its own part of the data
        train_idx = splits['train']
        local_indices = np.array_split(train_idx, world_size)[global_rank] # Each process handles their own part of the data
        coarse_train, topo_train, y_train, z_fine_train = load_local_data(paths, local_indices, patch_based_mapping=PATCH_BASED_MAPPING)
        X_train = (coarse_train, topo_train)

        val_idx = splits['val']  
        local_indices = np.array_split(val_idx, world_size)[global_rank] # Each process handles their own part of the data
        coarse_val, topo_val, y_val, z_fine_val = load_local_data(paths, local_indices, patch_based_mapping=PATCH_BASED_MAPPING)
        X_val = (coarse_val, topo_val)

        test_idx = splits['test']
        local_indices = np.array_split(test_idx, world_size)[global_rank] # Each process handles their own part of the data
        coarse_test, topo_test, y_test, z_fine_test = load_local_data(paths, local_indices, patch_based_mapping=PATCH_BASED_MAPPING)
        X_test = (coarse_test, topo_test)

        print_memory_usage("After creating per-rank datasets", global_rank, device)

        # Each rank normalizes its own data
        print(f"Rank {global_rank}: Normalizing data...")
        (X_train_coarse_norm, X_train_topo_norm, y_train_norm, z_fine_train_norm,
            X_val_coarse_norm, X_val_topo_norm, y_val_norm, z_fine_val_norm,
            X_test_coarse_norm, X_test_topo_norm, y_test_norm, z_fine_test_norm,
            norm_params) = normalize_all_datasets_minmax(
            X_train[0], X_train[1], y_train, z_fine_train,
            X_val[0], X_val[1], y_val, z_fine_val,
            X_test[0], X_test[1], y_test, z_fine_test,
            log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
            device=device
        )
        print_memory_usage("After normalization", global_rank, device)

        if global_rank == 0:
            torch.save(norm_params, NORM_PARAMS_SAVE_PATH) # save for later use in real case
        
        y_min, y_max = norm_params[4], norm_params[5]
        
        # Move data to device
        X_train_coarse_norm = X_train_coarse_norm.to(device)
        X_train_topo_norm = X_train_topo_norm.to(device)
        y_train_norm = y_train_norm.to(device)
        z_fine_train_norm = z_fine_train_norm.to(device)
        X_val_coarse_norm = X_val_coarse_norm.to(device)
        X_val_topo_norm = X_val_topo_norm.to(device)
        y_val_norm = y_val_norm.to(device)
        z_fine_val_norm = z_fine_val_norm.to(device)
        X_test_coarse_norm = X_test_coarse_norm.to(device)
        X_test_topo_norm = X_test_topo_norm.to(device)
        y_test_norm = y_test_norm.to(device)
        z_fine_test_norm = z_fine_test_norm.to(device)

        print_memory_usage("After moving to device", global_rank, device)

        X_train_normalized = (X_train_coarse_norm, X_train_topo_norm)
        X_val_normalized = (X_val_coarse_norm, X_val_topo_norm)
        X_test_normalized = (X_test_coarse_norm, X_test_topo_norm)
        
        # Diagnose data (differs for each rank). Only rank 0 prints
        diagnose_all_data(X_train_normalized, y_train_norm,
                              X_val_normalized, y_val_norm,
                              X_test_normalized, y_test_norm)

        print_memory_usage("After moving data to GPU", global_rank, device)
        torch.cuda.synchronize()
        

        # Building model, infering shapes from data
        if global_rank == 0:
            print("\nBuilding model...")

        coarse_input_height, coarse_input_width = X_train_coarse_norm.shape[1:3]
        coarse_input_channels = X_train_coarse_norm.shape[3]
        fine_grid_height, fine_grid_width = y_train_norm.shape[1:3]
        output_channels = y_train_norm.shape[3] if y_train_norm.ndim == 4 else 1
        fine_grid_topographic_features = X_train_topo_norm.shape[3] if X_train_topo_norm.ndim == 4 else 1
        
        if FIRST_LAYER == 'SG':
            if global_rank == 0:
                print("Using SubGrid topographic features as first layer input.")
            model = UNetWithTopographicFeatures3_SG(
                LAST_ACTIVATION_FUNCTION,
                coarse_input_channels=coarse_input_channels,
                output_channels=output_channels,
                fine_grid_topographic_features=fine_grid_topographic_features,
                group_size_rows=GROUPING_PARAMETER_FOR_SUBGRID_ROWS,
                group_size_cols=GROUPING_PARAMETER_FOR_SUBGRID_COLS
            ).to(device)
        elif FIRST_LAYER == 'BI':
            if global_rank == 0:
                print("Using Bicubic Interpolation of coarse input as first layer input.")
            model = UNetWithTopographicFeatures3(
                LAST_ACTIVATION_FUNCTION,
                coarse_input_channels=coarse_input_channels,
                output_channels=output_channels,
                fine_grid_topographic_features=fine_grid_topographic_features
            ).to(device)
        else:
            raise ValueError(f"Unknown FIRST_LAYER option: {FIRST_LAYER}")

        # Model wrapped in DistributedDataParallel for multi-GPU training
        model = torch.nn.parallel.DistributedDataParallel(
            model, 
            device_ids=[local_rank], 
            output_device=local_rank,
            find_unused_parameters=False
        )

        # Create optimizer and loss
        optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LEARNING_RATE)
        if WHICH_LOSS == 'MAEMassConservationAndWetDryLoss':
            criterion = MAEMassConservationAndWetDryLoss(alpha_mass=BETA_MASS, alpha_dry=LAMBDA_DRY, threshold=THRESHOLD)
        elif WHICH_LOSS == 'MAESoftCSILoss':
            criterion = MAESoftCSILoss(alpha_softcsi=ALPHA_CSI, threshold=THRESHOLD, smooth_factor=1e-4)
        elif WHICH_LOSS == 'MSESoftCSILoss':
            criterion = MSESoftCSILoss(alpha_softcsi=ALPHA_CSI_MSE, threshold=THRESHOLD, smooth_factor=1e-4)
        elif WHICH_LOSS == 'MAEMSELoss':
            criterion = MAEMSELoss(omega_mse=OMEGA_MSE)
        else:
            raise ValueError(f"Unknown loss function: {WHICH_LOSS}")

        if HOTSTART and os.path.exists(MODEL_SAVE_PATH):
            if global_rank == 0:
                print(f"Loading model from checkpoint (HOTSTART): {MODEL_SAVE_PATH}")
            checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device)
            model.module.load_state_dict(checkpoint)

        if global_rank == 0:
            print(f"Model created and loaded successfully on {world_size} GPUs")
            print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Train Model
        if do_training:
            history = train_unet(
                model, optimizer, criterion,
                X_train_normalized, y_train_norm,
                X_val_normalized, y_val_norm,
                z_fine_train_norm, z_fine_val_norm,
                total_pixels_to_crop_on_each_dim=TOTAL_PIXELS_TO_CROP_ON_EACH_DIM,
                error_threshold=THRESHOLD,
                clip_value_min=CLIP_VALUE_MIN,
                clip_value_max=CLIP_VALUE_MAX,
                log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                model_save_path=MODEL_SAVE_PATH,
                device=device,
                y_min=y_min,
                y_max=y_max,
                MASK_FINE_MAP_TO_THRESHOLD=MASK_FINE_MAP_TO_THRESHOLD,
                world_size=world_size,
                rank=global_rank,
                SEED=SEED
            )

        # Load best model
        if global_rank == 0:
            print("\nLoading best model for evaluation...")
            
        checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device)
        model.module.load_state_dict(checkpoint)

        # Evaluate model
        model_metrics_tuple, subgrid_metrics_tuple, bicubic_metrics_tuple = evaluate_model(
            model, criterion,
            X_test_normalized, y_test_norm, z_fine_test_norm,
            log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
            normalization_parameters=norm_params,
            error_threshold=THRESHOLD,
            device=device,
            clip_value_min=CLIP_VALUE_MIN,
            clip_value_max=CLIP_VALUE_MAX,
            grouping_parameter_for_subgrid_rows=GROUPING_PARAMETER_FOR_SUBGRID_ROWS,
            grouping_parameter_for_subgrid_cols=GROUPING_PARAMETER_FOR_SUBGRID_COLS,
            save_txt_with_metrics=False,
            save_predictions=SAVE_PREDICTIONS,
            predictions_save_path=VISUALIZATION_SAVE_PATH,
            PATCH_BASED_MAPPING=PATCH_BASED_MAPPING,
            NUMBER_OF_SUBDOMAINS=NUMBER_OF_SUBDOMAINS
        )

        model_metrics = torch.tensor(model_metrics_tuple, device=device)
        subgrid_metrics = torch.tensor(subgrid_metrics_tuple, device=device)
        bicubic_metrics = torch.tensor(bicubic_metrics_tuple, device=device)

        if dist.is_initialized():
            dist.all_reduce(model_metrics, op=dist.ReduceOp.SUM)
            dist.all_reduce(subgrid_metrics, op=dist.ReduceOp.SUM)
            dist.all_reduce(bicubic_metrics, op=dist.ReduceOp.SUM)

        if global_rank == 0:
            
            # UNet Model
            (loss_sum, sum_sq_err, sum_abs_err, count_total,
            sum_sq_err_masked, sum_abs_err_masked, count_masked,
            vol_rel_error_sum, valid_vol_count,
            TP, FP, FN) = model_metrics.tolist()
            
            n_batches = len(y_test_norm) / (32 * world_size) if len(y_test_norm) > 0 else 1
            avg_loss_model = loss_sum / max(1, n_batches)
            avg_mse_model = sum_sq_err / max(1, count_total)
            avg_mae_model = sum_abs_err / max(1, count_total)
            avg_masked_mse_model = sum_sq_err_masked / max(1, count_masked)
            avg_masked_mae_model = sum_abs_err_masked / max(1, count_masked)
            avg_vol_rel_error_model = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
            FAR_model = FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0
            HIT_model = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0
            CSI_model = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0

            # Subgrid Interpolation
            (sum_sq_err, sum_abs_err, count_total_sub,
            sum_sq_err_masked, sum_abs_err_masked, count_masked,
            vol_rel_error_sum, valid_vol_count,
            TP, FP, FN) = subgrid_metrics.tolist()

            avg_mse_subgrid = sum_sq_err / max(1, count_total)
            avg_mae_subgrid = sum_abs_err / max(1, count_total)
            avg_masked_mse_subgrid = sum_sq_err_masked / max(1, count_masked)
            avg_masked_mae_subgrid = sum_abs_err_masked / max(1, count_masked)
            avg_vol_rel_error_subgrid = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
            FAR_subgrid = FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0
            HIT_subgrid = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0
            CSI_subgrid = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0

            # Bicubic Interpolation
            (sum_sq_err, sum_abs_err, count_total_bic,
            sum_sq_err_masked, sum_abs_err_masked, count_masked,
            vol_rel_error_sum, valid_vol_count,
            TP, FP, FN) = bicubic_metrics.tolist()
            
            avg_mse_bicubic = sum_sq_err / max(1, count_total)
            avg_mae_bicubic = sum_abs_err / max(1, count_total)
            avg_masked_mse_bicubic = sum_sq_err_masked / max(1, count_masked)
            avg_masked_mae_bicubic = sum_abs_err_masked / max(1, count_masked)
            avg_vol_rel_error_bicubic = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
            FAR_bicubic = FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0
            HIT_bicubic = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0
            CSI_bicubic = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0

            print("\n" + "="*65)
            print(" " * 22 + "Global Test Results")
            print("="*65)
            print(f"{'Metric':<20} | {'UNet Model':^12} | {'Subgrid':^12} | {'Bicubic':^12}")
            print("-"*65)
            print(f"{'Loss (Model Only)':<20} | {avg_loss_model:^12.6f} | {'N/A':^12} | {'N/A':^12}")
            print(f"{'MSE':<20} | {avg_mse_model:^12.6f} | {avg_mse_subgrid:^12.6f} | {avg_mse_bicubic:^12.6f}")
            print(f"{'MAE':<20} | {avg_mae_model:^12.6f} | {avg_mae_subgrid:^12.6f} | {avg_mae_bicubic:^12.6f}")
            print(f"{'Masked MSE':<20} | {avg_masked_mse_model:^12.6f} | {avg_masked_mse_subgrid:^12.6f} | {avg_masked_mse_bicubic:^12.6f}")
            print(f"{'Masked MAE':<20} | {avg_masked_mae_model:^12.6f} | {avg_masked_mae_subgrid:^12.6f} | {avg_masked_mae_bicubic:^12.6f}")
            print(f"{'Volume Rel Err (%)':<20} | {avg_vol_rel_error_model:^12.2f} | {avg_vol_rel_error_subgrid:^12.2f} | {avg_vol_rel_error_bicubic:^12.2f}")
            print("-"*65)
            print(f"Metrics for threshold {THRESHOLD}:")
            print(f"{'HIT (%)':<20} | {HIT_model:^12.2f} | {HIT_subgrid:^12.2f} | {HIT_bicubic:^12.2f}")
            print(f"{'FAR (%)':<20} | {FAR_model:^12.2f} | {FAR_subgrid:^12.2f} | {FAR_bicubic:^12.2f}")
            print(f"{'CSI (%)':<20} | {CSI_model:^12.2f} | {CSI_subgrid:^12.2f} | {CSI_bicubic:^12.2f}")
            print("="*65 + "\n")

            print("\n=== Global Test Results ===")
            print(f"Loss:               {avg_loss_model:.6f}")
            print(f"MSE:                {avg_mse_model:.6f}")
            print(f"MAE:                {avg_mae_model:.6f}")
            print(f"Rel Error (%):      -----")
            print(f"Masked MSE:         {avg_masked_mse_model:.6f}")
            print(f"Masked MAE:         {avg_masked_mae_model:.6f}")
            print(f"Masked Rel Error (%):   -----")
            print(f"Volume Rel Error (only for V_true > 0) (%):      {avg_vol_rel_error_model:.2f}")
            print(f"Threshold {THRESHOLD}: FAR={FAR_model:.2f}%, HIT={HIT_model:.2f}%, CSI={CSI_model:.2f}%")
            print("===========================\n")

            if do_training:
                plot_training_history(history, save_path=HISTORY_SAVE_PATH)
            else:
                print("Training was not performed, so no training history to plot.\n")
            
            if VISUALIZE_PREDICTIONS:
                predictions_np = visualize_predictions(
                    model, X_test_normalized, y_test_norm, z_fine_test_norm,
                    save_path=VISUALIZATION_SAVE_PATH,
                    total_pixels_to_crop_on_each_dim=TOTAL_PIXELS_TO_CROP_ON_EACH_DIM,
                    cell_size_ratio=CELLSIZE_RATIO,
                    log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                    normalization_parameters=norm_params,
                    n_samples=5,
                    device=device,
                    seed=SEED,
                    clip_value_min=CLIP_VALUE_MIN,
                    clip_value_max=CLIP_VALUE_MAX,
                    error_threshold=THRESHOLD,
                    grouping_parameter_for_subgrid_rows=GROUPING_PARAMETER_FOR_SUBGRID_ROWS,
                    grouping_parameter_for_subgrid_cols=GROUPING_PARAMETER_FOR_SUBGRID_COLS,
                    specific_indices=None,
                    PATCH_BASED_MAPPING=False,
                    NUMBER_OF_SUBDOMAINS=NUMBER_OF_SUBDOMAINS,
                    NUMBER_OF_COLUMNS_IN_SUBDOMAINS=NUMBER_OF_COLUMNS_IN_SUBDOMAINS
                )

            if PREDICTIONS_OF_REAL_CASE:
                print("\nMaking predictions for real case...\n")
                
                norm_params = torch.load(NORM_PARAMS_SAVE_PATH)
                X_real_case, y_real_case, z_fine_real_case = prepare_real_case_inputs(
                    H_COARSE_REAL_CASE_DATA_PATH, Z_FINE_PATH, TOPO_DATA_PATHS, norm_params, device,
                    H_FINE_REAL_CASE_DATA_PATH=H_FINE_REAL_CASE_DATA_PATH,
                    LOG1P_EXP1M_TRANSFORM=LOG1P_EXP1M_TRANSFORM
                )

                if y_real_case is not None:
                    model_metrics_tuple, subgrid_metrics_tuple, bicubic_metrics_tuple = evaluate_model(
                        model, criterion, X_real_case, y_real_case, z_fine_real_case,
                        log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                        normalization_parameters=norm_params,
                        error_threshold=THRESHOLD,
                        device=device,
                        clip_value_min=CLIP_VALUE_MIN,
                        clip_value_max=CLIP_VALUE_MAX,
                        grouping_parameter_for_subgrid_rows=GROUPING_PARAMETER_FOR_SUBGRID_ROWS,
                        grouping_parameter_for_subgrid_cols=GROUPING_PARAMETER_FOR_SUBGRID_COLS,
                        save_txt_with_metrics=True,
                        save_predictions=SAVE_PREDICTIONS,
                        predictions_save_path=VISUALIZATION_SAVE_PATH + '_RealCase',
                        PATCH_BASED_MAPPING=PATCH_BASED_MAPPING,
                        NUMBER_OF_SUBDOMAINS=NUMBER_OF_SUBDOMAINS
                    )

                    # UNet Model
                    (loss_sum, sum_sq_err, sum_abs_err, count_total,
                     sum_sq_err_masked, sum_abs_err_masked, count_masked,
                     vol_rel_error_sum, valid_vol_count,
                     TP, FP, FN) = model_metrics_tuple
    
                    avg_loss_model = loss_sum / max(1, len(y_real_case) / 32)
                    avg_mse_model = sum_sq_err / max(1, count_total)
                    avg_mae_model = sum_abs_err / max(1, count_total)
                    avg_masked_mse_model = sum_sq_err_masked / max(1, count_masked)
                    avg_masked_mae_model = sum_abs_err_masked / max(1, count_masked)
                    avg_vol_rel_error_model = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
                    FAR_model = FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0
                    HIT_model = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0
                    CSI_model = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0

                    # Subgrid Interpolation
                    (sum_sq_err, sum_abs_err, count_total,
                     sum_sq_err_masked, sum_abs_err_masked, count_masked,
                     vol_rel_error_sum, valid_vol_count,
                     TP, FP, FN) = subgrid_metrics_tuple

                    avg_mse_subgrid = sum_sq_err / max(1, count_total)
                    avg_mae_subgrid = sum_abs_err / max(1, count_total)
                    avg_masked_mse_subgrid = sum_sq_err_masked / max(1, count_masked)
                    avg_masked_mae_subgrid = sum_abs_err_masked / max(1, count_masked)
                    avg_vol_rel_error_subgrid = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
                    FAR_subgrid = FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0
                    HIT_subgrid = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0
                    CSI_subgrid = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0

                    # Bicubic Interpolation
                    (sum_sq_err, sum_abs_err, count_total,
                     sum_sq_err_masked, sum_abs_err_masked, count_masked,
                     vol_rel_error_sum, valid_vol_count,
                     TP, FP, FN) = bicubic_metrics_tuple
                     
                    avg_mse_bicubic = sum_sq_err / max(1, count_total)
                    avg_mae_bicubic = sum_abs_err / max(1, count_total)
                    avg_masked_mse_bicubic = sum_sq_err_masked / max(1, count_masked)
                    avg_masked_mae_bicubic = sum_abs_err_masked / max(1, count_masked)
                    avg_vol_rel_error_bicubic = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
                    FAR_bicubic = FP / (TP + FP) * 100 if (TP + FP) > 0 else 0.0
                    HIT_bicubic = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0.0
                    CSI_bicubic = TP / (TP + FP + FN) * 100 if (TP + FP + FN) > 0 else 0.0

                    print("\n=== Real Case Results ===")
                    print(f"Loss:               {avg_loss_model:.6f}")
                    print(f"MSE:                {avg_mse_model:.6f}")
                    print(f"MAE:                {avg_mae_model:.6f}")
                    print(f"Rel Error (%):      -----")
                    print(f"Masked MSE:         {avg_masked_mse_model:.6f}")
                    print(f"Masked MAE:         {avg_masked_mae_model:.6f}")
                    print(f"Masked Rel Error (%):   -----")
                    print(f"Volume Rel Error (only for V_true > 0) (%):   {avg_vol_rel_error_model:.2f}")
                    print(f"Threshold {THRESHOLD}: FAR={FAR_model:.2f}%, HIT={HIT_model:.2f}%, CSI={CSI_model:.2f}%")
                    print("===========================\n")

                    print("\n" + "="*65)
                    print(" " * 22 + "Real Case Results")
                    print("="*65)
                    print(f"{'Metric':<20} | {'UNet Model':^12} | {'Subgrid':^12} | {'Bicubic':^12}")
                    print("-"*65)
                    print(f"{'Loss (Model Only)':<20} | {avg_loss_model:^12.6f} | {'N/A':^12} | {'N/A':^12}")
                    print(f"{'MSE':<20} | {avg_mse_model:^12.6f} | {avg_mse_subgrid:^12.6f} | {avg_mse_bicubic:^12.6f}")
                    print(f"{'MAE':<20} | {avg_mae_model:^12.6f} | {avg_mae_subgrid:^12.6f} | {avg_mae_bicubic:^12.6f}")
                    print(f"{'Masked MSE':<20} | {avg_masked_mse_model:^12.6f} | {avg_masked_mse_subgrid:^12.6f} | {avg_masked_mse_bicubic:^12.6f}")
                    print(f"{'Masked MAE':<20} | {avg_masked_mae_model:^12.6f} | {avg_masked_mae_subgrid:^12.6f} | {avg_masked_mae_bicubic:^12.6f}")
                    print(f"{'Volume Rel Err (%)':<20} | {avg_vol_rel_error_model:^12.2f} | {avg_vol_rel_error_subgrid:^12.2f} | {avg_vol_rel_error_bicubic:^12.2f}")
                    print("-"*65)
                    print(f"Metrics for threshold {THRESHOLD}:")
                    print(f"{'HIT (%)':<20} | {HIT_model:^12.2f} | {HIT_subgrid:^12.2f} | {HIT_bicubic:^12.2f}")
                    print(f"{'FAR (%)':<20} | {FAR_model:^12.2f} | {FAR_subgrid:^12.2f} | {FAR_bicubic:^12.2f}")
                    print(f"{'CSI (%)':<20} | {CSI_model:^12.2f} | {CSI_subgrid:^12.2f} | {CSI_bicubic:^12.2f}")
                    print("="*65 + "\n")

                if VISUALIZE_PREDICTIONS:
                    predictions_real_case_np = visualize_predictions(
                        model, X_real_case, y_real_case, z_fine_real_case,
                        save_path=VISUALIZATION_SAVE_PATH + '_RealCase',
                        total_pixels_to_crop_on_each_dim=TOTAL_PIXELS_TO_CROP_ON_EACH_DIM,
                        cell_size_ratio=CELLSIZE_RATIO,
                        log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                        normalization_parameters=norm_params,
                        n_samples=6,
                        device=device,
                        seed=SEED,
                        clip_value_min=CLIP_VALUE_MIN,
                        clip_value_max=CLIP_VALUE_MAX,
                        error_threshold=THRESHOLD,
                        grouping_parameter_for_subgrid_rows=GROUPING_PARAMETER_FOR_SUBGRID_ROWS,
                        grouping_parameter_for_subgrid_cols=GROUPING_PARAMETER_FOR_SUBGRID_COLS,
                        specific_indices=[0, 1, 2, 3, 7, 239],  # Indices of specific time steps to visualize
                        PATCH_BASED_MAPPING=PATCH_BASED_MAPPING,
                        NUMBER_OF_SUBDOMAINS=NUMBER_OF_SUBDOMAINS,
                        NUMBER_OF_COLUMNS_IN_SUBDOMAINS=NUMBER_OF_COLUMNS_IN_SUBDOMAINS
                    )

                print("Real case predictions saved.")

                model.eval()
                y_real_case_np = y_real_case.cpu().numpy()

                dataset = TensorDataset(X_real_case[0], X_real_case[1])
                loader = DataLoader(dataset, batch_size=4, shuffle=False)

                preds_list = []
                bicubic_list = []

                target_h_resize, target_w_resize = y_real_case.shape[1], y_real_case.shape[2]
                resize_layer = ResizeWithBicubic(target_h_resize, target_w_resize).to(device)

                with torch.no_grad():
                    for batch_idx, (xb0, xb1) in enumerate(loader):
                        xb0, xb1 = xb0.to(device), xb1.to(device)
                        
                        pred = model(xb0, xb1)
                        bicubic = resize_layer(xb0[:, :, :, :1])

                        preds_list.append(pred.cpu().numpy())
                        bicubic_list.append(bicubic.cpu().numpy())

                        print(f"Processed batch {batch_idx + 1}/{len(loader)}")

                predictions_real_case_np = np.concatenate(preds_list, axis=0)
                bicubic_real_case_np = np.concatenate(bicubic_list, axis=0)

                y_min, y_max = float(norm_params[4]), float(norm_params[5])
                predictions_real_case_np = predictions_real_case_np * (y_max - y_min) + y_min
                y_real_case_np = y_real_case_np * (y_max - y_min) + y_min
                bicubic_real_case_np = bicubic_real_case_np * (y_max - y_min) + y_min
                if LOG1P_EXP1M_TRANSFORM:
                    predictions_real_case_np = np.expm1(predictions_real_case_np)
                    y_real_case_np = np.expm1(y_real_case_np)
                if CLIP_VALUE_MIN is not None:
                    predictions_real_case_np = np.clip(predictions_real_case_np, a_min=CLIP_VALUE_MIN, a_max=None)
                if CLIP_VALUE_MAX is not None:
                    predictions_real_case_np = np.clip(predictions_real_case_np, a_min=None, a_max=CLIP_VALUE_MAX)

                print(f"predictions_real_case_np shape: {predictions_real_case_np.shape}")
                print(f"y_real_case_np shape: {y_real_case_np.shape}")
                print(f"bicubic_real_case_np shape: {bicubic_real_case_np.shape}")

                # Central crop region of bicubic_real_case_np and y_real_case_np in h and w to match predictions
                t, h_pred, w_pred, c_pred = predictions_real_case_np.shape

                h_real, w_real = y_real_case_np.shape[1:3]
                start_h = (h_real - h_pred) // 2
                start_w = (w_real - w_pred) // 2
                y_real_case_np_cropped = y_real_case_np[:, start_h:start_h + h_pred, start_w:start_w + w_pred, :c_pred]

                h_real, w_real = bicubic_real_case_np.shape[1:3]
                start_h = (h_real - h_pred) // 2
                start_w = (w_real - w_pred) // 2
                bicubic_real_case_np_cropped = bicubic_real_case_np[:, start_h:start_h + h_pred, start_w:start_w + w_pred, :c_pred]

                print(f"predictions_real_case_np shape: {predictions_real_case_np.shape}")
                print(f"y_real_case_np_cropped shape: {y_real_case_np_cropped.shape}")
                print(f"bicubic_real_case_np_cropped shape: {bicubic_real_case_np_cropped.shape}")

                # Results
                scatter_plot_sim_vs_pred(
                        sim_points=y_real_case_np_cropped.flatten(),
                        pred_points=predictions_real_case_np.flatten(),
                        variable='Depth',
                        units='m',
                        savepath=VISUALIZATION_SAVE_PATH + f'_RealCase_scatter.png'
                    )
                histogram_errors_plot_sim_vs_pred(
                        sim_points=y_real_case_np_cropped.flatten(),
                        pred_points=predictions_real_case_np.flatten(),
                        variable='Depth',
                        units='m',
                        savepath=VISUALIZATION_SAVE_PATH + '_RealCase_histogram_errors.png'
                    )
        
                indices_interest = [0, 59, 119, 179, 239]
                for indice in indices_interest:
                    scatter_plot_sim_vs_pred(
                        sim_points=y_real_case_np_cropped[indice].flatten(),
                        pred_points=predictions_real_case_np[indice].flatten(),
                        variable='Depth',
                        units='m',
                        savepath=VISUALIZATION_SAVE_PATH + f'_RealCase_scatter_{indice}.png'
                    )

                    histogram_errors_plot_sim_vs_pred(
                        sim_points=y_real_case_np_cropped[indice].flatten(),
                        pred_points=predictions_real_case_np[indice].flatten(),
                        variable='Depth',
                        units='m',
                        savepath=VISUALIZATION_SAVE_PATH + f'_RealCase_histogram_errors_{indice}.png'
                    )

                confusion_matrix_sim_vs_pred(
                    sim_points=y_real_case_np_cropped.flatten(),
                    pred_points=predictions_real_case_np.flatten(),
                    variable='Depth',
                    units='m',
                    limits=[0.0, 0.1, 0.5, 1.0],
                    savepath=VISUALIZATION_SAVE_PATH + '_RealCase_confusion.png'
                )

                cellsize = 30
                n_timesteps = y_real_case_np_cropped.shape[0]

                print(f"\nCalculating wet area for {n_timesteps} timesteps...")

                wet_areas_sim = []
                wet_areas_pred = []
                wet_areas_int = []

                for t in range(n_timesteps):

                    img_sim = y_real_case_np_cropped[t]
                    img_pred = predictions_real_case_np[t]

                    img_int = np.zeros_like(img_sim)

                    if img_sim.ndim > 2:
                        img_sim = img_sim[..., 0]
                    if img_pred.ndim > 2:
                        img_pred = img_pred[..., 0]
                    if img_int.ndim > 2:
                        img_int = img_int[..., 0]

                    wet_areas_sim.append(compute_wet_area(img_sim, cellsize, [0.1, 0.5, 1.0]))
                    wet_areas_pred.append(compute_wet_area(img_pred, cellsize, [0.1, 0.5, 1.0]))
                    wet_areas_int.append(compute_wet_area(img_int, cellsize, [0.1, 0.5, 1.0]))

                wet_areas_sim = np.array(wet_areas_sim).T
                wet_areas_pred = np.array(wet_areas_pred).T
                wet_areas_int = np.array(wet_areas_int).T

                print("\nWet areas calculated.")
                print(f"\nShapes - wet_areas_sim: {wet_areas_sim.shape}, wet_areas_pred: {wet_areas_pred.shape}, wet_areas_int: {wet_areas_int.shape}")

                times = np.arange(1, n_timesteps+1)

                plot_wet_area_vs_time(
                    wet_areas_sim, wet_areas_pred, wet_areas_int, times,
                    variable='Depth', units='m',
                    limits=[0.1, 0.5, 1.0],
                    savepath=VISUALIZATION_SAVE_PATH + '_RealCase_wet_area.png'
                )

                print("\nResults for real case generated.\n")



    except Exception as e:
        print(f"Rank (global) {global_rank}: Error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group() # cleanup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Multi-GPU U-Net model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to the configuration .txt file')
    parser.add_argument("--master_addr", type=str, required=True)
    parser.add_argument("--master_port", type=str, required=True)
    args = parser.parse_args()
    
    num_gpus_per_node = torch.cuda.device_count() # it's 1, as we use --gpus-per-task=1 in srun, each GPU will only see its own GPU
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    global_rank = rank = comm.Get_rank()
    local_rank = int(rank) % int(num_gpus_per_node)
    
    # Environment variables for NCCL
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RANK'] = str(global_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    os.environ['MASTER_ADDR'] = str(args.master_addr)
    os.environ['MASTER_PORT'] = str(args.master_port)
    os.environ['NCCL_DEBUG'] = 'INFO'
    os.environ['NCCL_NET_GDR_LEVEL'] = '3'
    # Frontier-specific NCCL settings.
    # These variables were used for distributed multi-GPU training on the
    # Frontier supercomputer at Oak Ridge National Laboratory. They may need
    # to be adapted or removed on other HPC systems.
    # Uncomment or modify these settings only when running on Frontier.
    # os.environ['NCCL_IB_HCA'] = 'mlx5_0,mlx5_1,mlx5_2,mlx5_3'
    # os.environ['NCCL_SOCKET_IFNAME'] = 'hsn0'

    print(f"Global rank: {global_rank}, Local rank: {local_rank}, World size: {world_size}")

    dist.init_process_group(
        backend="nccl",
        init_method='env://',
        rank=global_rank,
        world_size=world_size,
    )
    
    torch.cuda.set_device(local_rank)
    
    # Each SLURM process directly calls main
    main(global_rank, local_rank, world_size, args, comm)
