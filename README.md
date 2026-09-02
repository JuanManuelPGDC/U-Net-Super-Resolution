# U-Net Super-Resolution for Flood Depth Downscaling

This repository contains PyTorch code for training and evaluating U-Net models that downscale coarse hydraulic simulation depth maps to fine-grid depth predictions using fine-resolution topographic features. It also includes a complete bundled example, `example1`, with configuration, input data, a trained model, normalization parameters, and expected output figures/tables.

Users can either run the example workflow or inspect the provided results directly.

## Repository Structure

```text
.
├── cfg/
│   └── example1.txt                 # Configuration for the bundled example
├── data/
│   └── example1/                    # Static, synthetic, and real-case input rasters
├── models/
│   ├── example1.pth                 # Trained model checkpoint
│   └── example1_norm_params.pt      # Normalization parameters
├── results/
│   └── example1/                    # Provided output plots, arrays, metrics, and history
├── src/
│   └── floodsr/
│       ├── cli.py                   # Distributed training/evaluation entry point
│       ├── models.py                # U-Net models, losses, training, and evaluation code
│       ├── data_preparation.py      # Data loading, preprocessing, splitting, normalization
│       ├── data_postprocessing.py   # Visualization, plotting, and result-analysis utilities
│       └── analysis.py              # Standalone log-parsing and parameter-study utilities
├── tests/                           # Unit tests for the pure helper functions
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
├── README.md
└── LICENSE
```

## Requirements

The project has been tested with Python 3.12, but it should also work with Python 3.10 or newer. The `requirements.txt` file contains the direct Python dependencies used by the project:

- PyTorch
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- psutil
- mpi4py (optional: only needed for multi-GPU runs)

The main workflow uses PyTorch Distributed Data Parallel (DDP) with the NCCL backend and is intended for GPU execution.
Single-GPU runs work directly with the `floodsr` command; for multi-GPU runs, launch one process per GPU with MPI.

## Installation

Create a clean environment and install the dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install .
```
The last command installs the `floodsr` package and the `floodsr` command-line entry point.
If the default PyTorch package is not suitable for your hardware, install the appropriate PyTorch build (CUDA for NVIDIA GPUs or ROCm for AMD GPUs) following the official PyTorch installation instructions before installing the remaining dependencies.
For multi-GPU runs, `mpi4py` must also be installed, which requires MPI headers and libraries (e.g. OpenMPI or MPICH) on the system.

## Tested Environments

The code has been tested on the following environments:

|  Platform |  Python |  PyTorch |  Backend |
|---|---|---|---|
|  Local workstation  |  3.12 |  2.11 |  CUDA 12.8 |
|  OLCF Frontier |  3.10 |  2.5 |  ROCm 6.2 |

## The Bundled Example (`example1`)

`example1` is configured by `cfg/example1.txt`.

### `cfg/`

Contains plain-text configuration files with `KEY=VALUE` entries parsed by `data_preparation.load_info_model`.

`cfg/example1.txt` defines:

- synthetic coarse/fine training and evaluation data paths;
- static topographic feature paths;
- real-case input paths;
- model and normalization-parameter paths;
- output path prefix under `results/example1/results`;
- training and evaluation options.

### `data/`

`data/example1/` contains:

- `synthetic/h_coarse120/`: coarse synthetic depth rasters.
- `synthetic/h_fine30/`: fine synthetic depth rasters.
- `real_case/h_coarse120_real_case/`: coarse real-case depth rasters.
- `real_case/h_fine30_real_case/`: fine real-case reference depth rasters.
- `dem_fine30/`, `slope_fine30/`, `catch_fine30/`: fine-grid topographic features.
- `z_fine30/`: fine-grid elevation data used for normalization/evaluation support.

The directory names reflect the coarse and fine grid resolutions used by this example.

### `models/`

Contains the trained checkpoint and normalization parameters for `example1`:

- `models/example1.pth`
- `models/example1_norm_params.pt`

### `results/`

`results/example1/` contains the provided output artifacts, including:

- training history: `results_history_plot.png`, `results_history.pkl`;
- test-set maps: predictions, ground truth, DEM views, binary error maps, absolute error maps, and cropped coarse inputs;
- real-case maps and arrays with the `results_RealCase_*` prefix;
- real-case scatter plots, error histograms, confusion matrix, wet-area plot, and per-image metrics.

Most plots also have corresponding `.txt` arrays where the code saved numeric outputs.

### Provided Metrics (Real Case)

The bundled results include per-time-step metrics for the 240 real-case predictions in `results/example1/results_RealCase_detailed_metrics_per_image.txt`, computed with a flood threshold of 0.01 m:

| Metric                    | Value                 |
|---------------------------|-----------------------|
| MAE (pooled and per-step) | 0.068 m (max 0.270 m) |
| Pooled CSI                | 0.885                 |
| Mean per-timestep CSI     | 0.801                 |

Two aggregation views are reported, and they are intentionally different:

- **Pooled** metrics sum the errors or the contingency counts (TP/FP/FN) over all pixels of all 240 time steps and compute one ratio over the totals. These are the values printed in the `Global Test Results` and `Real Case Results` stdout tables.
- **Mean per-timestep** metrics are computed independently for each time step and then averaged; these are the values in the per-time-step metrics file.

The two agree for MAE because every time step has the same pixel count, but not for ratio metrics such as CSI: time steps early in the event have very few wet pixels, so their per-step CSI is low and noisy, which pulls the per-timestep mean down (0.801) while contributing little to the pooled counts (88.5 %).

These are the metrics of the provided checkpoint on the bundled real case. They are regenerated (and the global test-set metrics printed to stdout) when following Option 2 below.

## Running `example1`

Run commands from the repository root.

### Option 1: Inspect the Provided Results

No computation is required. Open files in:
```text
results/example1/
```
### Option 2: Reproduce Outputs With the Provided Checkpoint

To evaluate and regenerate outputs without retraining, make a copy of the config and set `DO_TRAINING=False`:
```bash
cp cfg/example1.txt cfg/example1_eval.txt
```
Edit `cfg/example1_eval.txt` so it contains:
```text
DO_TRAINING=False
```
Then run on a single GPU:
```bash
floodsr \
  --config cfg/example1_eval.txt \
  --master_addr 127.0.0.1 \
  --master_port 29500
```
This loads `models/example1.pth`, evaluates the model, and writes outputs under the configured `results/example1/results` prefix. Existing files with matching names may be overwritten.

### Option 3: Train From Scratch

The bundled config is set to train:
```text
DO_TRAINING=True
EPOCHS=2000
```
Run:
```bash
floodsr \
  --config cfg/example1.txt \
  --master_addr 127.0.0.1 \
  --master_port 29500
```
For multiple GPUs, use MPI with one process per GPU, for example (4 GPUs):
```bash
mpirun -n 4 floodsr \
  --config cfg/example1.txt \
  --master_addr 127.0.0.1 \
  --master_port 29500
```
Training writes the best checkpoint to `models/example1.pth`, saves normalization parameters to `models/example1_norm_params.pt`, and writes plots/results under `results/example1/`. Existing example artifacts may be overwritten.

## Running on HPC Systems (OLCF Frontier Example)

The workflow runs on Frontier with one MPI rank per GPU under Slurm. The settings below were verified on one node with 6 GPUs using the bundled example.

### Environment

`mpi4py` must be built against the system Cray MPICH so that ranks are visible under `srun`:

```bash
module load PrgEnv-cray cray-mpich
source activate <your environment>
MPICC=cc pip install --no-cache-dir --no-binary mpi4py mpi4py
pip install --no-deps .   # floodsr itself
```

A plain `pip install mpi4py` is not sufficient on HPC systems: the binary wheel bundles its own MPICH and every task comes up as a world of size 1 (the entry point then falls back to single-process mode and prints a warning). Quick check before a real run:

```bash
srun -n 6 python3 -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank(), 'of', MPI.COMM_WORLD.Get_size())"
```

### Session variables

```bash
export MASTER_ADDR=127.0.0.1   # single-node jobs; do not use `hostname -i` from the
                               # login shell (it resolves to the login node and ranks
                               # hang; IPv6 is not available on compute nodes)
export MASTER_PORT=4021
export NCCL_SOCKET_IFNAME=hsn0 # Slingshot interface
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3
export NCCL_DMABUF_ENABLE=1

# MIOpen kernel cache: the default SQLite cache lives on $HOME (Lustre), where
# concurrent access from one rank per GPU fails with "disk I/O error". Route it
# to node-local RAM instead:
export MIOPEN_USER_DB_PATH="/dev/shm/$USER-miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
export MIOPEN_DISABLE_CACHE=1
mkdir -p "${MIOPEN_USER_DB_PATH}" && chmod 700 "${MIOPEN_USER_DB_PATH}"
```

`src/floodsr/cli.py` contains a commented-out block with the Frontier NCCL variables as an alternative to exporting them in the shell.

### Launch

```bash
salloc -A <project> -N 1 -n 6 -c 7 --gpus-per-task=1 --gpu-bind=closest -t 01:00:00
srun -N 1 -n 6 -c 7 --gpus-per-task=1 --gpu-bind=closest \
    python3 -W ignore -u -m floodsr.cli \
    --config cfg/example1_eval.txt \
    --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT"
```

With `--gpus-per-task=1`, each task sees only its assigned GPU, so every rank reports `Local rank: 0` and uses `cuda:0` (one physical GPU per rank). The bundled example is a quick multi-rank verification: the metrics tables must match the single-GPU run.

## Expected Outputs

Depending on the enabled config flags, the workflow can produce:

- a trained model checkpoint (`.pth`);
- normalization parameters (`.pt`);
- global test metrics printed to stdout (pooled over all test pixels);
- real-case metrics and per-image metric files;
- prediction, ground-truth, DEM, binary-error, and absolute-error maps;
- scatter plots and error histograms;
- wet-area comparison plots;
- training-history plots and pickled history.

The provided `results/example1/` directory shows the expected output structure for the bundled example.

## Tests

Unit tests cover the pure helper functions (metric reduction and table printing, wet-area computation, configuration parsing, patch stitching, ASCII grid export, and evaluation bookkeeping). They run on CPU and require neither a GPU nor MPI:
```bash
python -m pip install pytest
python -m pytest tests/
```

## Assumptions and Limitations

- The entry point (`src/floodsr/cli.py`) is designed for GPU-based distributed execution using PyTorch DDP. CPU-only execution is not supported by the current entry point.
- The code expects raster inputs as text files and loads tensors in NHWC layout: `(N, H, W, C)`.
- Config files are parsed as Python literals where possible; paths and strings should be quoted.
- Exact retraining results may differ across hardware, PyTorch/CUDA versions, and distributed settings. Use the provided checkpoint to inspect or regenerate outputs from the included trained model.
- Training reproducibility is controlled by the `REPRODUCIBILITY` config flag. When `True`, Python/NumPy/PyTorch seeds are fixed and deterministic algorithm variants are enabled before training. It is `False` in the bundled example, matching how the provided checkpoint was produced; enabling it changes the training trajectory.
- Exploratory analysis helpers for parsing experiment logs, aggregating metrics across runs, and detecting outliers live in `src/floodsr/analysis.py`. They support the parameter studies but are not part of the main `example1` execution path.

## Citation

Citation metadata is provided in `CITATION.cff`. If you use this software, please cite the associated publication and Zenodo record referenced by that file.

## License

This project is released under the MIT License. See `LICENSE` for details.
