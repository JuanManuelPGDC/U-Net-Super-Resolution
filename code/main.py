import torch
import torch.distributed as dist
import os
import sys
import math
import datetime
import inspect
import argparse
import time
from torch.utils.data import DataLoader, TensorDataset
from unet_model import *
from data_preparation import *
from data_postprocessing import *


def main(global_rank, local_rank, world_size, args):
    try:
        # Each rank loads its own config to avoid broadcasting issues
        config = load_info_model(args.config)

        # Extract config variables
        do_training = config.get('DO_TRAINING', False)
        PATCH_BASED_MAPPING = config.get('PATCH_BASED_MAPPING', False)
        NUMBER_OF_SUBDOMAINS = config.get('NUMBER_OF_SUBDOMAINS', None)
        NUMBER_OF_COLUMNS_IN_SUBDOMAINS = config.get('NUMBER_OF_COLUMNS_IN_SUBDOMAINS', None)
        TOPO_DATA_PATHS = config.get('TOPO_DATA_PATHS', None)
        Z_FINE_PATH = config.get('Z_FINE_PATH', None)
        H_COARSE_DATA_PATH_TRAIN = config.get('H_COARSE_DATA_PATH_TRAIN', None)
        H_FINE_DATA_PATH_TRAIN   = config.get('H_FINE_DATA_PATH_TRAIN', None)
        H_COARSE_DATA_PATH_VAL   = config.get('H_COARSE_DATA_PATH_VAL', None)
        H_FINE_DATA_PATH_VAL     = config.get('H_FINE_DATA_PATH_VAL', None)
        H_COARSE_DATA_PATH_TEST  = config.get('H_COARSE_DATA_PATH_TEST', None)
        H_FINE_DATA_PATH_TEST    = config.get('H_FINE_DATA_PATH_TEST', None)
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
        CSI_THRESHOLDS = [0.001, 0.01, 0.05, 0.1]  # 1mm, 1cm, 5cm, 10cm
        N_THR = len(CSI_THRESHOLDS)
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
        ALPHA_CSI_WETMAE = config.get('ALPHA_CSI_WETMAE', 0.0)

        # --- Distributed regime knobs (DDP / GH200) with surgical defaults ---
        # DATA_SHARDING_MODE: 'sampler' (default: replicated dataset + DistributedSampler with global shuffling per epoch)
        #                     'manual'  (legacy Frontier: static np.array_split across ranks)
        DATA_SHARDING_MODE = str(config.get('DATA_SHARDING_MODE', 'sampler')).strip().lower()
        # SHARD_VAL: False by default -> all ranks validate on the COMPLETE val set (identical to 1 GPU / 5090)
        SHARD_VAL = bool(config.get('SHARD_VAL', False))
        # Effective batch size control:
        # - If EFFECTIVE_BATCH_SIZE is defined in the .txt (e.g. 8 or 16), batch_per_rank = EFFECTIVE_BATCH_SIZE // world_size.
        # - If it is None (default), BATCH_SIZE from the .txt remains the batch_per_rank (as on 5090 / Frontier).
        EFFECTIVE_BATCH_SIZE = config.get('EFFECTIVE_BATCH_SIZE', None)
        REF_EFFECTIVE_BATCH_SIZE = int(config.get('REF_EFFECTIVE_BATCH_SIZE', 4))
        # AUTO_SCALE_STEPS: scales EPOCHS, EARLY_STOPPING_PATIENCE and LR_PATIENCE by k = max(1, B_eff / REF_EFFECTIVE_BATCH_SIZE)
        # to keep exactly the same optimizer step budget as on the RTX 5090 (B_eff=4).
        AUTO_SCALE_STEPS = bool(config.get('AUTO_SCALE_STEPS', True))
        LR_PATIENCE = int(config.get('LR_PATIENCE', 5))
        LR_FACTOR = float(config.get('LR_FACTOR', 0.75))
        # LR_SCALING_MODE: 'none' (default, keeps lr untouched in the presence of losses with abrupt sigmoid), 'sqrt' or 'linear'
        LR_SCALING_MODE = str(config.get('LR_SCALING_MODE', 'none')).strip().lower()
        LR_WARMUP_EPOCHS_RAW = config.get('LR_WARMUP_EPOCHS', None)
        SYNC_BATCHNORM = bool(config.get('SYNC_BATCHNORM', True))
        NUM_WORKERS = int(config.get('NUM_WORKERS', 2))
        DROP_LAST_TRAIN = bool(config.get('DROP_LAST_TRAIN', False))
        ALLOW_TF32 = config.get('ALLOW_TF32', None)

        # --- GPU acceleration knobs (code_julich2) ---
        # All defaults except PRECISION_MODE preserve pure FP32 100% (0% loss of precision).
        # PRECISION_MODE: 'fp32' (default, identical to 5090), 'bf16' (recommended on GH200 if exploring AMP:
        #                 same exponent as FP32 and ~2x Tensor Core TFLOPS, keeping SubGrid + final layer + loss in FP32),
        #                 or 'fp16' (AMP float16 with GradScaler + SubGrid/final layer/loss in FP32).
        KEEP_DATA_ON_GPU = bool(config.get('KEEP_DATA_ON_GPU', True))
        PRECOMPUTE_FIRST_LAYER = bool(config.get('PRECOMPUTE_FIRST_LAYER', True))
        PACK_INPUTS_NCHW = bool(config.get('PACK_INPUTS_NCHW', True))
        FUSED_ADAM = bool(config.get('FUSED_ADAM', True))
        # By default we prioritize manual CUDA Graphs (0% Triton bug risk, ~6-8x speedup with native SyncBatchNorm).
        # If USE_TORCH_COMPILE=True is enabled in the .txt, it uses CompiledSyncBatchNorm + fullgraph static Inductor.
        USE_TORCH_COMPILE = bool(config.get('USE_TORCH_COMPILE', False))
        USE_CUDA_GRAPHS = bool(config.get('USE_CUDA_GRAPHS', not USE_TORCH_COMPILE))
        PRECISION_MODE = str(config.get('PRECISION_MODE', 'fp32')).strip().lower()

        # Computation of the effective hyperparameters of the DDP regime
        if EFFECTIVE_BATCH_SIZE is not None:
            eff_target = int(EFFECTIVE_BATCH_SIZE)
            if world_size > 1 and (eff_target < world_size or eff_target % world_size != 0):
                raise ValueError(
                    f"EFFECTIVE_BATCH_SIZE ({eff_target}) must be a multiple >= world_size ({world_size})."
                )
            batch_per_rank = eff_target // world_size if world_size > 1 else eff_target
        else:
            batch_per_rank = int(BATCH_SIZE)

        effective_batch_size = batch_per_rank * world_size
        batch_ratio = float(effective_batch_size) / float(max(1, REF_EFFECTIVE_BATCH_SIZE))
        step_scale = max(1.0, batch_ratio) if AUTO_SCALE_STEPS else 1.0

        effective_epochs = int(math.ceil(EPOCHS * step_scale))
        effective_es_patience = int(math.ceil(EARLY_STOPPING_PATIENCE * step_scale))
        effective_lr_patience = int(math.ceil(LR_PATIENCE * step_scale))

        if LR_SCALING_MODE == 'none':
            effective_lr = float(INITIAL_LEARNING_RATE)
            base_warmup_epochs = int(LR_WARMUP_EPOCHS_RAW) if LR_WARMUP_EPOCHS_RAW is not None else 0
            warmup_start_lr = effective_lr * 0.1 if base_warmup_epochs > 0 else effective_lr
        elif LR_SCALING_MODE == 'sqrt':
            effective_lr = float(INITIAL_LEARNING_RATE) * math.sqrt(max(1.0, batch_ratio))
            base_warmup_epochs = int(LR_WARMUP_EPOCHS_RAW) if LR_WARMUP_EPOCHS_RAW is not None else (5 if batch_ratio > 1.0 else 0)
            warmup_start_lr = float(INITIAL_LEARNING_RATE)
        elif LR_SCALING_MODE == 'linear':
            effective_lr = float(INITIAL_LEARNING_RATE) * max(1.0, batch_ratio)
            base_warmup_epochs = int(LR_WARMUP_EPOCHS_RAW) if LR_WARMUP_EPOCHS_RAW is not None else (5 if batch_ratio > 1.0 else 0)
            warmup_start_lr = float(INITIAL_LEARNING_RATE)
        else:
            raise ValueError(f"Unknown LR_SCALING_MODE: {LR_SCALING_MODE}. Expected 'none', 'sqrt', or 'linear'.")

        effective_warmup_epochs = int(math.ceil(base_warmup_epochs * step_scale)) if base_warmup_epochs > 0 else 0

        if global_rank == 0:
            print(f"\nMODEL CONFIGURATION:")
            print("-" * 40)
            for key, value in config.items():
                print(f"{key}: {value}")
            print("-" * 40)
            print(f"EFFECTIVE DDP REGIME (world_size={world_size}):")
            print(f"  DATA_SHARDING_MODE: {DATA_SHARDING_MODE} | SHARD_VAL: {SHARD_VAL} | SYNC_BATCHNORM: {SYNC_BATCHNORM and world_size > 1}")
            print(f"  batch_per_rank: {batch_per_rank} | effective_batch_size: {effective_batch_size} (ref={REF_EFFECTIVE_BATCH_SIZE}, step_scale={step_scale:.2f}x)")
            print(f"  epochs: {effective_epochs} (base={EPOCHS}) | ES patience: {effective_es_patience} (base={EARLY_STOPPING_PATIENCE}) | LR patience: {effective_lr_patience} (base={LR_PATIENCE})")
            print(f"  lr: {effective_lr:.9f} (mode={LR_SCALING_MODE}, warmup_epochs={effective_warmup_epochs})")
            print(f"  GPU speedups: KEEP_DATA_ON_GPU={KEEP_DATA_ON_GPU} | PRECOMPUTE_FIRST_LAYER={PRECOMPUTE_FIRST_LAYER} | PACK_INPUTS_NCHW={PACK_INPUTS_NCHW} | CUDA_GRAPHS={USE_CUDA_GRAPHS} | FUSED_ADAM={FUSED_ADAM} | TORCH_COMPILE={USE_TORCH_COMPILE} | PRECISION_MODE={PRECISION_MODE}")
            print("-" * 40)


        # Cheap seeds: ALWAYS (initial weights, dropout and reproducible shuffling)
        set_seed(SEED)
        # Full kernel determinism: expensive, only if exact reproducibility is required
        if REPRODUCIBILITY:
            enable_deterministic_cudnn()
        else:
            torch.backends.cudnn.benchmark = True

        if ALLOW_TF32 is not None:
            allow_tf32_bool = bool(ALLOW_TF32)
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32_bool
            torch.backends.cudnn.allow_tf32 = allow_tf32_bool
        
        device = torch.device(f"cuda:{local_rank}")
        print(f"Device for rank {global_rank}: {device}")

        # Loading and splitting (each rank lists and sorts deterministically with natural_key + random_state=42)
        if global_rank == 0:
            print("Loading and splitting data...")
        splits, paths = load_data_paths_per_split(
            H_COARSE_DATA_PATH_TRAIN, H_FINE_DATA_PATH_TRAIN,
            H_COARSE_DATA_PATH_VAL,   H_FINE_DATA_PATH_VAL,
            H_COARSE_DATA_PATH_TEST,  H_FINE_DATA_PATH_TEST,
            TOPO_DATA_PATHS,
            Z_FINE_PATH
        )

        if DATA_SHARDING_MODE not in ('sampler', 'manual'):
            raise ValueError(f"Unknown DATA_SHARDING_MODE: {DATA_SHARDING_MODE}. Expected 'sampler' or 'manual'.")
        use_distributed_sampler = (DATA_SHARDING_MODE == 'sampler') and (world_size > 1)

        # Train: replicated in 'sampler' mode (DistributedSampler shuffles globally each epoch); split in 'manual'
        if use_distributed_sampler:
            local_indices = splits['train']
        else:
            local_indices = np.array_split(splits['train'], world_size)[global_rank]
        coarse_train, topo_train, y_train, z_fine_train = load_local_data(paths['train'], local_indices, patch_based_mapping=PATCH_BASED_MAPPING)
        X_train = (coarse_train, topo_train)

        # Val: complete by default (SHARD_VAL=False) so that scheduler and early stopping match 1 GPU (5090)
        shard_val_with_sampler = False
        if world_size > 1 and SHARD_VAL:
            if use_distributed_sampler:
                local_indices = splits['val']
                shard_val_with_sampler = True
            else:
                local_indices = np.array_split(splits['val'], world_size)[global_rank]
        else:
            local_indices = splits['val']
        coarse_val, topo_val, y_val, z_fine_val = load_local_data(paths['val'], local_indices, patch_based_mapping=PATCH_BASED_MAPPING)
        X_val = (coarse_val, topo_val)

        # Test: always split across ranks (all_reduce in float64 is exact and parallelizes the analytical SubGrid x4)
        local_indices = np.array_split(splits['test'], world_size)[global_rank]
        coarse_test, topo_test, y_test, z_fine_test = load_local_data(paths['test'], local_indices, patch_based_mapping=PATCH_BASED_MAPPING)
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
        # Free raw unnormalized tensors from CPU RAM (~36 GB/rank in PB)
        del X_train, y_train, z_fine_train, X_val, y_val, z_fine_val, X_test, y_test, z_fine_test
        del coarse_train, topo_train, coarse_val, topo_val, coarse_test, topo_test
        print_memory_usage("After normalization", global_rank, device)

        if global_rank == 0:
            for out_path in (NORM_PARAMS_SAVE_PATH, MODEL_SAVE_PATH, VISUALIZATION_SAVE_PATH, HISTORY_SAVE_PATH):
                if out_path:
                    out_dir = os.path.dirname(os.path.abspath(out_path))
                    if out_dir:
                        os.makedirs(out_dir, exist_ok=True)
            torch.save(norm_params, NORM_PARAMS_SAVE_PATH) # save for later use in real case
        if dist.is_initialized():
            dist.barrier()

        #! think about the HOTSTART issue together with the normalization parameters...
        # if HOTSTART and os.path.exists(MODEL_SAVE_PATH):
        #     if global_rank == 0:
        #         print(f"Loading normalization parameters from checkpoint (HOTSTART): {NORM_PARAMS_SAVE_PATH}")
        #     norm_params = torch.load(NORM_PARAMS_SAVE_PATH, map_location=device)
        
        y_min, y_max = norm_params[4], norm_params[5]
        
        # Move data to device (z_fine_train_norm and z_fine_val_norm are not used in train/val: they stay on CPU saving ~8.4 GB VRAM/rank)
        X_train_coarse_norm = X_train_coarse_norm.to(device)
        X_train_topo_norm = X_train_topo_norm.to(device)
        y_train_norm = y_train_norm.to(device)
        X_val_coarse_norm = X_val_coarse_norm.to(device)
        X_val_topo_norm = X_val_topo_norm.to(device)
        y_val_norm = y_val_norm.to(device)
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
        
        # coarse_input_channels = 1
        # output_channels = 1
        # fine_grid_topographic_features = 3

        if FIRST_LAYER == 'SG':
            if global_rank == 0:
                print("Using SubGrid topographic features as first layer input.")
            model = UNetWithTopographicFeatures3_SG(
                LAST_ACTIVATION_FUNCTION,
                alpha_for_leaky_relu=ALPHA_FOR_LEAKY_RELU,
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
                alpha_for_leaky_relu=ALPHA_FOR_LEAKY_RELU,
                coarse_input_channels=coarse_input_channels,
                output_channels=output_channels,
                fine_grid_topographic_features=fine_grid_topographic_features
            ).to(device)
        else:
            raise ValueError(f"Unknown FIRST_LAYER option: {FIRST_LAYER}")

        ddp_stream = torch.cuda.Stream(device=device) if (USE_CUDA_GRAPHS and str(device).startswith('cuda')) else None

        if world_size > 1 and SYNC_BATCHNORM:
            if USE_TORCH_COMPILE:
                # Functional SyncBatchNorm without graph breaks (avoids the 14 aten.nonzero calls and the explosion of recompilations)
                model = CompiledSyncBatchNorm.convert_compiled_sync_batchnorm(model).to(device)
            else:
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)

        # Wrap model with DistributedDataParallel:
        # - broadcast_buffers=False when SyncBatchNorm is active (avoids 4,410 redundant NCCL broadcasts per epoch)
        # - bucket_cap_mb=64 groups the ~30.7 MiB of FP32 parameters into a single all_reduce bucket after rebuild
        # - gradient_as_bucket_view=True saves D2D gradient copies
        # - initialized in ddp_stream if manual CUDA Graphs are used (official PyTorch DDP + CUDAGraphs requirement)
        ddp_kwargs = dict(
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            broadcast_buffers=not (world_size > 1 and SYNC_BATCHNORM),
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
        )
        if ddp_stream is not None:
            ddp_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(ddp_stream):
                model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
            torch.cuda.current_stream(device).wait_stream(ddp_stream)
        else:
            model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)

        # Create optimizer and loss (LR as a 0-D GPU Tensor if CUDA Graphs are used so that ReduceLROnPlateau updates it in-place)
        use_tensor_lr = (ddp_stream is not None) and str(device).startswith('cuda')
        lr_param = torch.tensor(effective_lr, dtype=torch.float32, device=device) if use_tensor_lr else effective_lr
        adam_kwargs = dict(lr=lr_param)
        if FUSED_ADAM and 'fused' in inspect.signature(torch.optim.Adam).parameters:
            try:
                optimizer = torch.optim.Adam(model.parameters(), fused=True, capturable=use_tensor_lr, **adam_kwargs)
            except Exception:
                optimizer = torch.optim.Adam(model.parameters(), capturable=use_tensor_lr, **adam_kwargs)
        else:
            optimizer = torch.optim.Adam(model.parameters(), capturable=use_tensor_lr, **adam_kwargs)

        if WHICH_LOSS == 'MAEMassConservationAndWetDryLoss':
            criterion = MAEMassConservationAndWetDryLoss(alpha_mass=BETA_MASS, alpha_dry=LAMBDA_DRY, threshold=THRESHOLD)
        elif WHICH_LOSS == 'MAESoftCSILoss':
            criterion = MAESoftCSILoss(alpha_softcsi=ALPHA_CSI, threshold=THRESHOLD, smooth_factor=1e-4)
        elif WHICH_LOSS == 'MSESoftCSILoss':
            criterion = MSESoftCSILoss(alpha_softcsi=ALPHA_CSI_MSE, threshold=THRESHOLD, smooth_factor=1e-4)
        elif WHICH_LOSS == 'MAEMSELoss':
            criterion = MAEMSELoss(omega_mse=OMEGA_MSE)
        elif WHICH_LOSS == 'WetMAEWithSoftCSILoss':
            criterion = WetMAEWithSoftCSILoss(alpha_softcsi=ALPHA_CSI_WETMAE, threshold=THRESHOLD, smooth_factor=1e-4)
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
        if do_training == True:
            raw_model_ref = model.module if hasattr(model, 'module') else model
            train_inputs_for_loop = X_train_normalized
            val_inputs_for_loop = X_val_normalized
            preinterpolated_flag = False

            # 1) Precompute the deterministic SubGrid/Bicubic layer only once and, if there is ample headroom,
            #    directly pack [X_interp, X_topo] into contiguous NCHW, freeing intermediate copies.
            if PRECOMPUTE_FIRST_LAYER:
                total_in_ch = coarse_input_channels + fine_grid_topographic_features
                pack_peak_bytes = (
                    X_train_topo_norm.shape[0]
                    * X_train_topo_norm.shape[1] * X_train_topo_norm.shape[2]
                    * total_in_ch * 4
                )
                interp_only_bytes = (
                    (X_train_topo_norm.shape[0] + X_val_topo_norm.shape[0])
                    * X_train_topo_norm.shape[1] * X_train_topo_norm.shape[2]
                    * coarse_input_channels * 4
                )
                free_bytes, _ = torch.cuda.mem_get_info(device)
                if PACK_INPUTS_NCHW and KEEP_DATA_ON_GPU and free_bytes > pack_peak_bytes + 4 * (1024 ** 3):
                    prep_mode = 2
                elif (not KEEP_DATA_ON_GPU) or (free_bytes > interp_only_bytes + 4 * (1024 ** 3)):
                    prep_mode = 1
                else:
                    prep_mode = 0

                prep_mode_t = torch.tensor(prep_mode, dtype=torch.int32, device=device)
                if dist.is_initialized() and world_size > 1:
                    dist.all_reduce(prep_mode_t, op=dist.ReduceOp.MIN)
                prep_mode = int(prep_mode_t.item())

                if prep_mode == 2:
                    t_pre0 = time.time()
                    X_train_packed = precompute_and_pack_nchw_tensor(
                        raw_model_ref, X_train_coarse_norm, X_train_topo_norm, device=device
                    )
                    del X_train_coarse_norm, X_train_topo_norm, X_train_normalized
                    X_val_packed = precompute_and_pack_nchw_tensor(
                        raw_model_ref, X_val_coarse_norm, X_val_topo_norm, device=device
                    )
                    del X_val_coarse_norm, X_val_topo_norm, X_val_normalized
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    train_inputs_for_loop = (X_train_packed, None)
                    val_inputs_for_loop = (X_val_packed, None)
                    preinterpolated_flag = True
                    if global_rank == 0:
                        print(f"⚡ Precomputed '{FIRST_LAYER}' + packed contiguous NCHW inputs for train+val in {time.time() - t_pre0:.2f} s")
                elif prep_mode == 1:
                    t_pre0 = time.time()
                    X_train_interp = precompute_first_layer_tensor(raw_model_ref, X_train_normalized[0], X_train_normalized[1], device=device)
                    X_val_interp = precompute_first_layer_tensor(raw_model_ref, X_val_normalized[0], X_val_normalized[1], device=device)
                    torch.cuda.synchronize(device)
                    train_inputs_for_loop = (X_train_interp, X_train_normalized[1])
                    val_inputs_for_loop = (X_val_interp, X_val_normalized[1])
                    preinterpolated_flag = True
                    if global_rank == 0:
                        print(f"⚡ Precomputed deterministic '{FIRST_LAYER}' first layer for train+val in {time.time() - t_pre0:.2f} s")
                elif global_rank == 0:
                    print("⚠️  Not enough VRAM to precompute the first layer on GPU; it will be computed on the fly in forward().")

            # 2) Optional static compilation free of graph breaks (on raw_model.forward + criterion, without breaking DDP)
            exec_model = None
            train_criterion = criterion
            orig_raw_forward = raw_model_ref.forward
            if USE_TORCH_COMPILE and hasattr(torch, 'compile'):
                try:
                    torch._dynamo.config.automatic_dynamic_shapes = False
                    torch._dynamo.config.recompile_limit = max(32, getattr(torch._dynamo.config, 'recompile_limit', 8))
                    raw_model_ref.forward = torch.compile(
                        orig_raw_forward, mode="default", dynamic=False, fullgraph=True
                    )
                    train_criterion = torch.compile(criterion, mode="default", dynamic=False, fullgraph=True)
                    if global_rank == 0:
                        print("⚡ torch.compile(dynamic=False, fullgraph=True) enabled on UNet + CompiledSyncBatchNorm + Loss.")
                except Exception as comp_err:
                    raw_model_ref.forward = orig_raw_forward
                    train_criterion = criterion
                    if global_rank == 0:
                        print(f"⚠️  torch.compile not available ({comp_err}); continuing without compilation.")

            try:
                history = train_unet_with_callbacks_pytorch(
                    model, optimizer, train_criterion,
                    train_inputs_for_loop, y_train_norm,
                    val_inputs_for_loop, y_val_norm,
                    z_fine_train_norm, z_fine_val_norm,
                    total_pixels_to_crop_on_each_dim=TOTAL_PIXELS_TO_CROP_ON_EACH_DIM,
                    error_threshold=THRESHOLD,
                    clip_value_min=CLIP_VALUE_MIN,
                    clip_value_max=CLIP_VALUE_MAX,
                    log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                    epochs=effective_epochs,
                    batch_size=batch_per_rank,
                    early_stopping_patience=effective_es_patience,
                    model_save_path=MODEL_SAVE_PATH,
                    device=device,
                    y_min=y_min,
                    y_max=y_max,
                    MASK_FINE_MAP_TO_THRESHOLD=MASK_FINE_MAP_TO_THRESHOLD,
                    world_size=world_size,
                    rank=global_rank,
                    SEED=SEED,
                    use_distributed_sampler=use_distributed_sampler,
                    shard_val_with_sampler=shard_val_with_sampler,
                    lr_patience=effective_lr_patience,
                    lr_factor=LR_FACTOR,
                    lr_warmup_epochs=effective_warmup_epochs,
                    warmup_start_lr=warmup_start_lr,
                    num_workers=NUM_WORKERS,
                    drop_last_train=DROP_LAST_TRAIN,
                    keep_data_on_gpu=KEEP_DATA_ON_GPU,
                    preinterpolated_inputs=preinterpolated_flag,
                    precision_mode=PRECISION_MODE,
                    exec_model=exec_model,
                    graph_stream=ddp_stream
                )
            finally:
                # Restore the intact eager forward before evaluate_model (batch_size=8 / RealCase)
                raw_model_ref.forward = orig_raw_forward

            # Free training tensors before evaluating Test and RealCase
            del train_inputs_for_loop, val_inputs_for_loop, train_criterion, y_train_norm, y_val_norm
            torch.cuda.empty_cache()

        # Load best model
        if dist.is_initialized():
            dist.barrier()
        if global_rank == 0:
            print("\nLoading best model for evaluation...")
            
        checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device)
        model.module.load_state_dict(checkpoint)
        eval_model = model.module if hasattr(model, 'module') else model

        # --- Evaluate model ---
        model_metrics_tuple, subgrid_metrics_tuple, bicubic_metrics_tuple = evaluate_model(
            eval_model, criterion,
            X_test_normalized, y_test_norm, z_fine_test_norm,
            csi_thresholds=CSI_THRESHOLDS,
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

        # --- Convert to tensors and reduce ---
        model_metrics = model_metrics_tuple.to(device)
        subgrid_metrics = subgrid_metrics_tuple.to(device)
        bicubic_metrics = bicubic_metrics_tuple.to(device)
        n_test_batches_tensor = torch.tensor(math.ceil(len(y_test_norm) / 8), dtype=torch.float64, device=device)

        if dist.is_initialized():
            dist.all_reduce(model_metrics, op=dist.ReduceOp.SUM)
            dist.all_reduce(subgrid_metrics, op=dist.ReduceOp.SUM)
            dist.all_reduce(bicubic_metrics, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_test_batches_tensor, op=dist.ReduceOp.SUM)

        if global_rank == 0:
            # --- Unpack and Process Metrics ---
            
            # UNet Model: [10 scalars | TP per threshold | FP per threshold | FN per threshold]
            m = model_metrics.tolist()
            (loss_sum, sum_sq_err, sum_abs_err, count_total,
             sum_sq_err_masked, sum_abs_err_masked, count_masked,
             vol_rel_error_sum, valid_vol_count, bias_sum) = m[:10]
            TP_th = m[10:10 + N_THR]
            FP_th = m[10 + N_THR:10 + 2 * N_THR]
            FN_th = m[10 + 2 * N_THR:10 + 3 * N_THR]

            n_batches = n_test_batches_tensor.item()
            avg_loss_model = loss_sum / max(1.0, n_batches)
            avg_mse_model = sum_sq_err / max(1, count_total)
            avg_rmse_model = avg_mse_model ** 0.5
            avg_mae_model = sum_abs_err / max(1, count_total)
            avg_bias_model = bias_sum / max(1, count_total)
            avg_masked_mse_model = sum_sq_err_masked / max(1, count_masked)
            avg_masked_mae_model = sum_abs_err_masked / max(1, count_masked)
            avg_vol_rel_error_model = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
            HIT_model = [TP_th[i] / (TP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
            FAR_model = [FP_th[i] / (TP_th[i] + FP_th[i]) * 100 if (TP_th[i] + FP_th[i]) > 0 else 0.0 for i in range(N_THR)]
            CSI_model = [TP_th[i] / (TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
            F1_model = [2 * TP_th[i] / (2 * TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (2 * TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]

            # Subgrid: [9 scalars | TP | FP | FN]
            m = subgrid_metrics.tolist()
            (sum_sq_err, sum_abs_err, count_total,
             sum_sq_err_masked, sum_abs_err_masked, count_masked,
             vol_rel_error_sum, valid_vol_count, bias_sum) = m[:9]
            TP_th = m[9:9 + N_THR]
            FP_th = m[9 + N_THR:9 + 2 * N_THR]
            FN_th = m[9 + 2 * N_THR:9 + 3 * N_THR]

            avg_mse_subgrid = sum_sq_err / max(1, count_total)
            avg_rmse_subgrid = avg_mse_subgrid ** 0.5
            avg_mae_subgrid = sum_abs_err / max(1, count_total)
            avg_bias_subgrid = bias_sum / max(1, count_total)
            avg_masked_mse_subgrid = sum_sq_err_masked / max(1, count_masked)
            avg_masked_mae_subgrid = sum_abs_err_masked / max(1, count_masked)
            avg_vol_rel_error_subgrid = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
            HIT_subgrid = [TP_th[i] / (TP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
            FAR_subgrid = [FP_th[i] / (TP_th[i] + FP_th[i]) * 100 if (TP_th[i] + FP_th[i]) > 0 else 0.0 for i in range(N_THR)]
            CSI_subgrid = [TP_th[i] / (TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
            F1_subgrid = [2 * TP_th[i] / (2 * TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (2 * TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]

            # Bicubic: [9 scalars | TP | FP | FN]
            m = bicubic_metrics.tolist()
            (sum_sq_err, sum_abs_err, count_total,
             sum_sq_err_masked, sum_abs_err_masked, count_masked,
             vol_rel_error_sum, valid_vol_count, bias_sum) = m[:9]
            TP_th = m[9:9 + N_THR]
            FP_th = m[9 + N_THR:9 + 2 * N_THR]
            FN_th = m[9 + 2 * N_THR:9 + 3 * N_THR]

            avg_mse_bicubic = sum_sq_err / max(1, count_total)
            avg_rmse_bicubic = avg_mse_bicubic ** 0.5
            avg_mae_bicubic = sum_abs_err / max(1, count_total)
            avg_bias_bicubic = bias_sum / max(1, count_total)
            avg_masked_mse_bicubic = sum_sq_err_masked / max(1, count_masked)
            avg_masked_mae_bicubic = sum_abs_err_masked / max(1, count_masked)
            avg_vol_rel_error_bicubic = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
            HIT_bicubic = [TP_th[i] / (TP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
            FAR_bicubic = [FP_th[i] / (TP_th[i] + FP_th[i]) * 100 if (TP_th[i] + FP_th[i]) > 0 else 0.0 for i in range(N_THR)]
            CSI_bicubic = [TP_th[i] / (TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
            F1_bicubic = [2 * TP_th[i] / (2 * TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (2 * TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]

            # --- Print the Comparison Table ---
            print("\n" + "="*65)
            print(" " * 22 + "Global Test Results")
            print("="*65)
            print(f"{'Metric':<20} | {'UNet Model':^12} | {'Subgrid':^12} | {'Bicubic':^12}")
            print("-"*65)
            print(f"{'Loss (Model Only)':<20} | {avg_loss_model:^12.6f} | {'N/A':^12} | {'N/A':^12}")
            print(f"{'MSE':<20} | {avg_mse_model:^12.6f} | {avg_mse_subgrid:^12.6f} | {avg_mse_bicubic:^12.6f}")
            print(f"{'RMSE':<20} | {avg_rmse_model:^12.6f} | {avg_rmse_subgrid:^12.6f} | {avg_rmse_bicubic:^12.6f}")
            print(f"{'MAE':<20} | {avg_mae_model:^12.6f} | {avg_mae_subgrid:^12.6f} | {avg_mae_bicubic:^12.6f}")
            print(f"{'Bias (m)':<20} | {avg_bias_model:^12.6f} | {avg_bias_subgrid:^12.6f} | {avg_bias_bicubic:^12.6f}")
            print(f"{'Masked MSE':<20} | {avg_masked_mse_model:^12.6f} | {avg_masked_mse_subgrid:^12.6f} | {avg_masked_mse_bicubic:^12.6f}")
            print(f"{'Masked MAE':<20} | {avg_masked_mae_model:^12.6f} | {avg_masked_mae_subgrid:^12.6f} | {avg_masked_mae_bicubic:^12.6f}")
            print(f"{'Volume Rel Err (%)':<20} | {avg_vol_rel_error_model:^12.2f} | {avg_vol_rel_error_subgrid:^12.2f} | {avg_vol_rel_error_bicubic:^12.2f}")
            print("-"*65)
            print("CSI / F1 / HIT / FAR (%) per threshold (UNet | Subgrid | Bicubic):")
            for i, thr in enumerate(CSI_THRESHOLDS):
                label = f"{thr*1000:g} mm" if thr < 0.01 else f"{thr*100:g} cm"
                print(f"  {label:>8} | CSI: {CSI_model[i]:6.2f} | {CSI_subgrid[i]:6.2f} | {CSI_bicubic[i]:6.2f} "
                      f"| F1: {F1_model[i]:6.2f} | {F1_subgrid[i]:6.2f} | {F1_bicubic[i]:6.2f} "
                      f"| HIT: {HIT_model[i]:6.2f} | {HIT_subgrid[i]:6.2f} | {HIT_bicubic[i]:6.2f} "
                      f"| FAR: {FAR_model[i]:6.2f} | {FAR_subgrid[i]:6.2f} | {FAR_bicubic[i]:6.2f}")
            print("="*65 + "\n")

            print("\n=== Global Test Results ===")
            print(f"Loss:               {avg_loss_model:.6f}")
            print(f"MSE:                {avg_mse_model:.6f}")
            print(f"RMSE:               {avg_rmse_model:.6f}")
            print(f"MAE:                {avg_mae_model:.6f}")
            print(f"Bias (m):           {avg_bias_model:.6f}")
            print(f"Rel Error (%):      NOT COMPUTED")
            print(f"Masked MSE:         {avg_masked_mse_model:.6f}")
            print(f"Masked MAE:         {avg_masked_mae_model:.6f}")
            print(f"Masked Rel Error (%):   NOT COMPUTED")
            print(f"Volume Rel Error (only for V_true > 0) (%):      {avg_vol_rel_error_model:.2f}")
            for i, thr in enumerate(CSI_THRESHOLDS):
                print(f"Threshold {thr} m: FAR={FAR_model[i]:.2f}%, HIT={HIT_model[i]:.2f}%, CSI={CSI_model[i]:.2f}%")
            print("===========================\n")

            # print("\n*** Global Test Results ***")
            # print(f"M: {GROUPING_PARAMETER_FOR_SUBGRID_ROWS}")
            # print(f"MAE SubGrid:                {avg_mae_subgrid:.6f}")
            # print(f"MAE Bicubic:                {avg_mae_bicubic:.6f}")
            # print(f"Masked MAE SubGrid:         {avg_masked_mae_subgrid:.6f}")
            # print(f"Masked MAE Bicubic:         {avg_masked_mae_bicubic:.6f}")
            # print(f"Vol Err SubGrid:      {avg_vol_rel_error_subgrid:.2f}")
            # print(f"Vol Err Bicubic:      {avg_vol_rel_error_bicubic:.2f}")
            # print(f"Threshold {THRESHOLD}")
            # print(f"CSI SubGrid:            {CSI_subgrid:.2f}%")
            # print(f"CSI Bicubic:            {CSI_bicubic:.2f}%")
            # print("***************************\n")

            if do_training == True:
                plot_training_history(history, save_path=HISTORY_SAVE_PATH)
            else:
                print("Training was not performed, so no training history to plot.\n")
            
            # Visualize some predictions
            if VISUALIZE_PREDICTIONS and len(y_test_norm) > 0:
                predictions_np = visualize_predictions(
                    eval_model, X_test_normalized, y_test_norm, z_fine_test_norm,
                    save_path=VISUALIZATION_SAVE_PATH,
                    total_pixels_to_crop_on_each_dim=TOTAL_PIXELS_TO_CROP_ON_EACH_DIM,
                    cell_size_ratio=CELLSIZE_RATIO,
                    log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                    normalization_parameters=norm_params,
                    n_samples=min(5, len(y_test_norm)),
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
                
                # --- Data preparation (unchanged) ---
                norm_params = torch.load(NORM_PARAMS_SAVE_PATH, map_location='cpu')
                X_real_case, y_real_case, z_fine_real_case = prepare_real_case_inputs(
                    H_COARSE_REAL_CASE_DATA_PATH, Z_FINE_PATH, TOPO_DATA_PATHS, norm_params, device,
                    H_FINE_REAL_CASE_DATA_PATH=H_FINE_REAL_CASE_DATA_PATH,
                    LOG1P_EXP1M_TRANSFORM=LOG1P_EXP1M_TRANSFORM
                )

                if y_real_case is not None:
                    # --- Call to the evaluation function (now returns sums and counters) ---
                    model_metrics_tuple, subgrid_metrics_tuple, bicubic_metrics_tuple = evaluate_model(
                        eval_model, criterion, X_real_case, y_real_case, z_fine_real_case,
                        csi_thresholds=CSI_THRESHOLDS,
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

                    # # --- Unpack and Process Metrics ---

                    # UNet Model: [10 scalars | TP per threshold | FP per threshold | FN per threshold]
                    m = model_metrics_tuple.tolist()
                    (loss_sum, sum_sq_err, sum_abs_err, count_total,
                     sum_sq_err_masked, sum_abs_err_masked, count_masked,
                     vol_rel_error_sum, valid_vol_count, bias_sum) = m[:10]
                    TP_th = m[10:10 + N_THR]
                    FP_th = m[10 + N_THR:10 + 2 * N_THR]
                    FN_th = m[10 + 2 * N_THR:10 + 3 * N_THR]

                    avg_loss_model = loss_sum / max(1, math.ceil(len(y_real_case) / 8)) # evaluate_model uses batch_size=8
                    avg_mse_model = sum_sq_err / max(1, count_total)
                    avg_rmse_model = avg_mse_model ** 0.5
                    avg_mae_model = sum_abs_err / max(1, count_total)
                    avg_bias_model = bias_sum / max(1, count_total)
                    avg_masked_mse_model = sum_sq_err_masked / max(1, count_masked)
                    avg_masked_mae_model = sum_abs_err_masked / max(1, count_masked)
                    avg_vol_rel_error_model = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
                    HIT_model = [TP_th[i] / (TP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    FAR_model = [FP_th[i] / (TP_th[i] + FP_th[i]) * 100 if (TP_th[i] + FP_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    CSI_model = [TP_th[i] / (TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    F1_model = [2 * TP_th[i] / (2 * TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (2 * TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]

                    # Subgrid: [9 scalars | TP | FP | FN]
                    m = subgrid_metrics_tuple.tolist()
                    (sum_sq_err, sum_abs_err, count_total,
                     sum_sq_err_masked, sum_abs_err_masked, count_masked,
                     vol_rel_error_sum, valid_vol_count, bias_sum) = m[:9]
                    TP_th = m[9:9 + N_THR]
                    FP_th = m[9 + N_THR:9 + 2 * N_THR]
                    FN_th = m[9 + 2 * N_THR:9 + 3 * N_THR]

                    avg_mse_subgrid = sum_sq_err / max(1, count_total)
                    avg_rmse_subgrid = avg_mse_subgrid ** 0.5
                    avg_mae_subgrid = sum_abs_err / max(1, count_total)
                    avg_bias_subgrid = bias_sum / max(1, count_total)
                    avg_masked_mse_subgrid = sum_sq_err_masked / max(1, count_masked)
                    avg_masked_mae_subgrid = sum_abs_err_masked / max(1, count_masked)
                    avg_vol_rel_error_subgrid = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
                    HIT_subgrid = [TP_th[i] / (TP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    FAR_subgrid = [FP_th[i] / (TP_th[i] + FP_th[i]) * 100 if (TP_th[i] + FP_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    CSI_subgrid = [TP_th[i] / (TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    F1_subgrid = [2 * TP_th[i] / (2 * TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (2 * TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]

                    # Bicubic: [9 scalars | TP | FP | FN]
                    m = bicubic_metrics_tuple.tolist()
                    (sum_sq_err, sum_abs_err, count_total,
                     sum_sq_err_masked, sum_abs_err_masked, count_masked,
                     vol_rel_error_sum, valid_vol_count, bias_sum) = m[:9]
                    TP_th = m[9:9 + N_THR]
                    FP_th = m[9 + N_THR:9 + 2 * N_THR]
                    FN_th = m[9 + 2 * N_THR:9 + 3 * N_THR]

                    avg_mse_bicubic = sum_sq_err / max(1, count_total)
                    avg_rmse_bicubic = avg_mse_bicubic ** 0.5
                    avg_mae_bicubic = sum_abs_err / max(1, count_total)
                    avg_bias_bicubic = bias_sum / max(1, count_total)
                    avg_masked_mse_bicubic = sum_sq_err_masked / max(1, count_masked)
                    avg_masked_mae_bicubic = sum_abs_err_masked / max(1, count_masked)
                    avg_vol_rel_error_bicubic = (vol_rel_error_sum / max(1, valid_vol_count)) * 100
                    HIT_bicubic = [TP_th[i] / (TP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    FAR_bicubic = [FP_th[i] / (TP_th[i] + FP_th[i]) * 100 if (TP_th[i] + FP_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    CSI_bicubic = [TP_th[i] / (TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]
                    F1_bicubic = [2 * TP_th[i] / (2 * TP_th[i] + FP_th[i] + FN_th[i]) * 100 if (2 * TP_th[i] + FP_th[i] + FN_th[i]) > 0 else 0.0 for i in range(N_THR)]

                    print("\n=== Real Case Results ===")
                    print(f"Loss:               {avg_loss_model:.6f}")
                    print(f"MSE:                {avg_mse_model:.6f}")
                    print(f"RMSE:               {avg_rmse_model:.6f}")
                    print(f"MAE:                {avg_mae_model:.6f}")
                    print(f"Bias (m):           {avg_bias_model:.6f}")
                    print(f"Rel Error (%):      NOT COMPUTED")
                    print(f"Masked MSE:         {avg_masked_mse_model:.6f}")
                    print(f"Masked MAE:         {avg_masked_mae_model:.6f}")
                    print(f"Masked Rel Error (%):   NOT COMPUTED")
                    print(f"Volume Rel Error (only for V_true > 0) (%):   {avg_vol_rel_error_model:.2f}")
                    for i, thr in enumerate(CSI_THRESHOLDS):
                        print(f"Threshold {thr} m: FAR={FAR_model[i]:.2f}%, HIT={HIT_model[i]:.2f}%, CSI={CSI_model[i]:.2f}%, F1={F1_model[i]:.2f}%")
                    print("===========================\n")

                    # --- FINAL COMPARISON TABLE ---
                    print("\n" + "="*65)
                    print(" " * 22 + "Real Case Results")
                    print("="*65)
                    print(f"{'Metric':<20} | {'UNet Model':^12} | {'Subgrid':^12} | {'Bicubic':^12}")
                    print("-"*65)
                    print(f"{'Loss (Model Only)':<20} | {avg_loss_model:^12.6f} | {'N/A':^12} | {'N/A':^12}")
                    print(f"{'MSE':<20} | {avg_mse_model:^12.6f} | {avg_mse_subgrid:^12.6f} | {avg_mse_bicubic:^12.6f}")
                    print(f"{'RMSE':<20} | {avg_rmse_model:^12.6f} | {avg_rmse_subgrid:^12.6f} | {avg_rmse_bicubic:^12.6f}")
                    print(f"{'MAE':<20} | {avg_mae_model:^12.6f} | {avg_mae_subgrid:^12.6f} | {avg_mae_bicubic:^12.6f}")
                    print(f"{'Bias (m)':<20} | {avg_bias_model:^12.6f} | {avg_bias_subgrid:^12.6f} | {avg_bias_bicubic:^12.6f}")
                    print(f"{'Masked MSE':<20} | {avg_masked_mse_model:^12.6f} | {avg_masked_mse_subgrid:^12.6f} | {avg_masked_mse_bicubic:^12.6f}")
                    print(f"{'Masked MAE':<20} | {avg_masked_mae_model:^12.6f} | {avg_masked_mae_subgrid:^12.6f} | {avg_masked_mae_bicubic:^12.6f}")
                    print(f"{'Volume Rel Err (%)':<20} | {avg_vol_rel_error_model:^12.2f} | {avg_vol_rel_error_subgrid:^12.2f} | {avg_vol_rel_error_bicubic:^12.2f}")
                    print("-"*65)
                    print("CSI / F1 / HIT / FAR (%) per threshold (UNet | Subgrid | Bicubic):")
                    for i, thr in enumerate(CSI_THRESHOLDS):
                        label = f"{thr*1000:g} mm" if thr < 0.01 else f"{thr*100:g} cm"
                        print(f"  {label:>8} | CSI: {CSI_model[i]:6.2f} | {CSI_subgrid[i]:6.2f} | {CSI_bicubic[i]:6.2f} "
                              f"| F1: {F1_model[i]:6.2f} | {F1_subgrid[i]:6.2f} | {F1_bicubic[i]:6.2f} "
                              f"| HIT: {HIT_model[i]:6.2f} | {HIT_subgrid[i]:6.2f} | {HIT_bicubic[i]:6.2f} "
                              f"| FAR: {FAR_model[i]:6.2f} | {FAR_subgrid[i]:6.2f} | {FAR_bicubic[i]:6.2f}")
                    print("="*65 + "\n")

                    # print("\n*** Real Case Results ***")
                    # print(f"M: {GROUPING_PARAMETER_FOR_SUBGRID_ROWS}")
                    # print(f"MAE SubGrid:                {avg_mae_subgrid:.6f}")
                    # print(f"MAE Bicubic:                {avg_mae_bicubic:.6f}")
                    # print(f"Masked MAE SubGrid:         {avg_masked_mae_subgrid:.6f}")
                    # print(f"Masked MAE Bicubic:         {avg_masked_mae_bicubic:.6f}")
                    # print(f"Vol Err SubGrid:      {avg_vol_rel_error_subgrid:.2f}")
                    # print(f"Vol Err Bicubic:      {avg_vol_rel_error_bicubic:.2f}")
                    # print(f"Threshold {THRESHOLD}")
                    # print(f"CSI SubGrid:            {CSI_subgrid:.2f}%")
                    # print(f"CSI Bicubic:            {CSI_bicubic:.2f}%")
                    # print("***************************\n")

                # Visualize predictions for real case
                if VISUALIZE_PREDICTIONS:
                    n_real_samples = X_real_case[0].shape[0]
                    valid_specific_indices = [idx for idx in [0, 1, 2, 3, 7, 239] if idx < n_real_samples]
                    predictions_real_case_np = visualize_predictions(
                        eval_model, X_real_case, y_real_case, z_fine_real_case,
                        save_path=VISUALIZATION_SAVE_PATH + '_RealCase',
                        total_pixels_to_crop_on_each_dim=TOTAL_PIXELS_TO_CROP_ON_EACH_DIM,
                        cell_size_ratio=CELLSIZE_RATIO,
                        log1p_exp1m_transform=LOG1P_EXP1M_TRANSFORM,
                        normalization_parameters=norm_params,
                        n_samples=min(6, len(valid_specific_indices)) if valid_specific_indices else min(6, n_real_samples),
                        device=device,
                        seed=SEED,
                        clip_value_min=CLIP_VALUE_MIN,
                        clip_value_max=CLIP_VALUE_MAX,
                        error_threshold=THRESHOLD,
                        grouping_parameter_for_subgrid_rows=GROUPING_PARAMETER_FOR_SUBGRID_ROWS,
                        grouping_parameter_for_subgrid_cols=GROUPING_PARAMETER_FOR_SUBGRID_COLS,
                        # specific_indices=[0, 47, 95, 143, 191, 239],  # Indices of specific time steps to visualize
                        specific_indices=valid_specific_indices if valid_specific_indices else None,  # Indices of specific time steps to visualize
                        PATCH_BASED_MAPPING=PATCH_BASED_MAPPING,
                        NUMBER_OF_SUBDOMAINS=NUMBER_OF_SUBDOMAINS,
                        NUMBER_OF_COLUMNS_IN_SUBDOMAINS=NUMBER_OF_COLUMNS_IN_SUBDOMAINS
                    )

                print("Real case predictions saved.")


                #! TO GENERATE THE STITCHED IMAGE OF ALL CHUNKS FOR THE UNET_REDUCED
                # folders_to_search_list = [f'/lustre/orion/cli190/proj-shared/juanma/Models/UNet_reduced/results/red_{i}/MODELS_22' for i in range(1,43)]
                # file_pattern_list = ['*_RealCase_GT_*.txt', '*_RealCase_pred_*.txt', '*_RealCase_abs_err_*.txt', '*_RealCase_bin_err_*.txt']
                # n_samples = 6
                # n_subs = 42
                # n_cols = 6
                # title_list = ['Ground Truth', 'UNet Prediction', 'Absolute Error', 'Binary Error']
                # cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red']) # Value order: -1 (Blue), 0 (White), 1 (Red)
                # cmaps_reds = plt.cm.viridis.copy()
                # cmaps_reds.set_bad(color='white')  # to fix the color used to mark NaN pixels
                # cmap_list = ['winter', 'winter', cmaps_reds, cmap_binary]
                # save_path = './RealCase_stitched_UNet_reduced.png'

                # load_and_stitch_and_plot_tensors_from_files(folders_to_search_list, file_pattern_list, 
                #                                                 n_samples, n_subs, n_cols, 
                #                                                 title_list, cmap_list,
                #                                                 save_path)



                #! CLEAN THIS UP AND MOVE IT INTO A FUNCTION IN ANOTHER FILE
                print("\nGenerating complete predictions for the real case (all images in temporal order)...")

                eval_model.eval()
                y_real_case_np = y_real_case.cpu().numpy()

                dataset = TensorDataset(X_real_case[0], X_real_case[1])
                loader = DataLoader(dataset, batch_size=4, shuffle=False)

                preds_list = []
                bicubic_list = []

                target_h_resize, target_w_resize = y_real_case.shape[1], y_real_case.shape[2]
                resize_layer = ResizeWithBicubic(target_h_resize, target_w_resize).to(device)
                Xc_min_dev, Xc_max_dev = norm_params[0].to(device), norm_params[1].to(device)

                # Warm-up outside the measurement (the first pass compiles cuDNN kernels)
                with torch.no_grad():
                    for xb0, xb1 in loader:
                        _ = eval_model(xb0.to(device), xb1.to(device))
                        break

                torch.cuda.synchronize(device)
                inference_start = time.time()

                with torch.no_grad():
                    for batch_idx, (xb0, xb1) in enumerate(loader):
                        xb0, xb1 = xb0.to(device), xb1.to(device)

                        pred = eval_model(xb0, xb1)
                        xb0_phys = xb0[:, :, :, :1] * (Xc_max_dev - Xc_min_dev + 1e-8) + Xc_min_dev
                        if LOG1P_EXP1M_TRANSFORM:
                            xb0_phys = torch.expm1(xb0_phys)
                        bicubic = resize_layer(xb0_phys)

                        preds_list.append(pred.cpu().numpy())
                        bicubic_list.append(bicubic.cpu().numpy())

                        print(f"Processed batch {batch_idx + 1}/{len(loader)}")

                torch.cuda.synchronize(device)
                inference_time = time.time() - inference_start
                print(f"\n⏱️  Real-case inference: {inference_time:.2f} s in total "
                      f"({inference_time / y_real_case.shape[0]:.4f} s per instant, "
                      f"{y_real_case.shape[0]} instants)\n")

                predictions_real_case_np = np.concatenate(preds_list, axis=0)
                bicubic_real_case_np = np.concatenate(bicubic_list, axis=0)

                # Denormalize, inverse transform, and clip if needed
                y_min, y_max = float(norm_params[4]), float(norm_params[5]) # so numpy can use them
                Xcoarse_min, Xcoarse_max = float(norm_params[0]), float(norm_params[1]) # so numpy can use them
                predictions_real_case_np = predictions_real_case_np * (y_max - y_min) + y_min
                y_real_case_np = y_real_case_np * (y_max - y_min) + y_min
                # bicubic_real_case_np was already interpolated in physical space (denormalized with Xcoarse_min/Xcoarse_max + expm1, same as in evaluate_model)
                if LOG1P_EXP1M_TRANSFORM:
                    predictions_real_case_np = np.expm1(predictions_real_case_np)
                    y_real_case_np = np.expm1(y_real_case_np)
                if CLIP_VALUE_MIN is not None:
                    predictions_real_case_np = np.clip(predictions_real_case_np, a_min=CLIP_VALUE_MIN, a_max=None)
                    bicubic_real_case_np = np.clip(bicubic_real_case_np, a_min=CLIP_VALUE_MIN, a_max=None)
                if CLIP_VALUE_MAX is not None:
                    predictions_real_case_np = np.clip(predictions_real_case_np, a_min=None, a_max=CLIP_VALUE_MAX)
                    bicubic_real_case_np = np.clip(bicubic_real_case_np, a_min=None, a_max=CLIP_VALUE_MAX)

                # Ensure shapes match
                print(f"predictions_real_case_np shape: {predictions_real_case_np.shape}")
                print(f"y_real_case_np shape: {y_real_case_np.shape}")
                print(f"bicubic_real_case_np shape: {bicubic_real_case_np.shape}")

                # Crop central region of bicubic_real_case_np and y_real_case_np in h and w to match predictions
                t, h_pred, w_pred, c_pred = predictions_real_case_np.shape

                h_real, w_real = y_real_case_np.shape[1:3]
                start_h = (h_real - h_pred) // 2
                start_w = (w_real - w_pred) // 2
                y_real_case_np_cropped = y_real_case_np[:, start_h:start_h + h_pred, start_w:start_w + w_pred, :c_pred]

                h_real, w_real = bicubic_real_case_np.shape[1:3]
                start_h = (h_real - h_pred) // 2
                start_w = (w_real - w_pred) // 2
                bicubic_real_case_np_cropped = bicubic_real_case_np[:, start_h:start_h + h_pred, start_w:start_w + w_pred, :c_pred]

                # Ensure shapes match
                print(f"predictions_real_case_np shape: {predictions_real_case_np.shape}")
                print(f"y_real_case_np_cropped shape: {y_real_case_np_cropped.shape}")
                print(f"bicubic_real_case_np_cropped shape: {bicubic_real_case_np_cropped.shape}")

                # =========================================================
                # 1) Scatter plot and error distribution histogram
                # =========================================================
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
                
                indices_interes = [idx for idx in [0, 59, 119, 179, 239] if idx < y_real_case_np_cropped.shape[0]]
                for indice in indices_interes:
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
                # =========================================================
                # 2) Confusion matrix
                # =========================================================
                confusion_matrix_sim_vs_pred(
                    sim_points=y_real_case_np_cropped.flatten(),
                    pred_points=predictions_real_case_np.flatten(),
                    variable='Depth',
                    units='m',
                    limits=[0.0, 0.1, 0.5, 1.0],
                    savepath=VISUALIZATION_SAVE_PATH + '_RealCase_confusion.png'
                )

                # =========================================================
                # 3) Temporal evolution of the wet area
                # =========================================================
                cellsize = 30  #! hardcoded
                n_timesteps = y_real_case_np_cropped.shape[0]

                print(f"\nCalculating wet area for {n_timesteps} timesteps...")

                wet_areas_sim = []
                wet_areas_pred = []
                wet_areas_int = []  # if you have no interpolated data, you can leave it at zeros

                for t in range(n_timesteps):

                    img_sim = y_real_case_np_cropped[t]
                    img_pred = predictions_real_case_np[t]

                    # img_int = bicubic_real_case_np_cropped[t]
                    img_int = np.zeros_like(img_sim)  #! if you have no interpolated data, you can leave it at zeros

                    if img_sim.ndim > 2:
                        img_sim = img_sim[..., 0]   # take the first channel of the last dimension
                    if img_pred.ndim > 2:
                        img_pred = img_pred[..., 0]
                    if img_int.ndim > 2:
                        img_int = img_int[..., 0]

                    wet_areas_sim.append(calculate_wet_area(img_sim, cellsize, [0.1, 0.5, 1.0]))
                    wet_areas_pred.append(calculate_wet_area(img_pred, cellsize, [0.1, 0.5, 1.0]))
                    wet_areas_int.append(calculate_wet_area(img_int, cellsize, [0.1, 0.5, 1.0]))

                wet_areas_sim = np.array(wet_areas_sim).T
                wet_areas_pred = np.array(wet_areas_pred).T
                wet_areas_int = np.array(wet_areas_int).T

                print("\nWet areas calculated.")
                print(f"\nShapes - wet_areas_sim: {wet_areas_sim.shape}, wet_areas_pred: {wet_areas_pred.shape}, wet_areas_int: {wet_areas_int.shape}")

                times = np.arange(1, n_timesteps+1)  # assumes each index is a timestep

                plot_wet_area_vs_time(
                    wet_areas_sim, wet_areas_pred, wet_areas_int, times,
                    variable='Depth', units='m',
                    limits=[0.1, 0.5, 1.0],
                    savepath=VISUALIZATION_SAVE_PATH + '_RealCase_wet_area.png'
                )

                print("\nAll images for the real case have been generated.\n")

        if dist.is_initialized():
            dist.barrier()

    except Exception as e:
        print(f"Rank (global) {global_rank}: Error occurred: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group() # cleanup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Single-GPU or Multi-GPU (DDP) U-Net model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to the configuration .txt file')
    args = parser.parse_args()

    # Supports both torchrun multi-GPU (RANK, LOCAL_RANK, WORLD_SIZE in the environment)
    # and direct execution on 1 GPU (python main.py --config ...).
    global_rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))

    os.environ.setdefault('WORLD_SIZE', str(world_size))
    os.environ.setdefault('RANK', str(global_rank))
    os.environ.setdefault('LOCAL_RANK', str(local_rank))
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', '29500')

    # Disable the NCCL async watchdog before init_process_group if CUDA Graphs are going to be captured with DDP
    try:
        _cfg_boot = load_info_model(args.config)
        _boot_compile = bool(_cfg_boot.get('USE_TORCH_COMPILE', False))
        _boot_cg = bool(_cfg_boot.get('USE_CUDA_GRAPHS', not _boot_compile))
        if _boot_cg:
            os.environ.setdefault('TORCH_NCCL_ASYNC_ERROR_HANDLING', '0')
            os.environ.setdefault('NCCL_ASYNC_ERROR_HANDLING', '0')
    except Exception:
        pass

    print(f"Global rank: {global_rank}, Local rank: {local_rank}, World size: {world_size}", flush=True)

    torch.cuda.set_device(local_rank)

    init_pg_kwargs = dict(
        backend="nccl",
        init_method='env://',
        rank=global_rank,
        world_size=world_size,
        timeout=datetime.timedelta(minutes=60),
    )
    if 'device_id' in inspect.signature(dist.init_process_group).parameters:
        init_pg_kwargs['device_id'] = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(**init_pg_kwargs)

    main(global_rank, local_rank, world_size, args)
