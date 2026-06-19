# U-Net Super-Resolution Code

Research code for training and evaluating U-Net models that downscale coarse hydraulic simulation depth maps to fine-grid predictions using fine-resolution topographic features. The repository also includes utilities for preparing raster inputs, running distributed training, comparing against bicubic interpolation and a classical subgrid method, and generating diagnostic plots.

## Author

Juan Manuel Pérez García de Carellán

Computational Hydraulics and Hemodynamics Group (CH2G)\
Fluid Dynamic Technologies Group (FDT), I3A\
University of Zaragoza, Spain

## Repository Contents

- `main.py`: entry point for distributed training, evaluation, prediction, and real-case plotting.
- `unet_model.py`: PyTorch U-Net architectures, resize/subgrid layers, custom losses, training loop, evaluation metrics, and training-history plotting.
- `data_preparation.py`: utilities for DEM/Manning/runoff preprocessing, patch generation, loading file lists, distributed data loading, normalization, and real-case input preparation.
- `data_postprocessing.py`: plotting, metric extraction from logs, prediction visualization, confusion matrices, wet-area plots, and study-comparison utilities.

## Installation

Use Python 3.10 or newer in a clean environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CUDA/HPC environment if the default package is not appropriate.

## Usage

Training and evaluation are configured through a plain-text config file containing `KEY = VALUE` entries parseable by Python literals. The main script expects an MPI/NCCL distributed launch:

```bash
mpirun -n 4 python3 main.py \
  --config path/to/config.txt \
  --master_addr 127.0.0.1 \
  --master_port 29500
```

Typical config entries include paths such as `H_COARSE_DATA_PATH`, `H_FINE_DATA_PATH`, `TOPO_DATA_PATHS`, `Z_FINE_PATH`, model/output paths, training hyperparameters, `FIRST_LAYER` (`"SG"` or `"BI"`), loss selection, and flags such as `DO_TRAINING`, `SAVE_PREDICTIONS`, and `VISUALIZE_PREDICTIONS`.

## Inputs and Outputs

Expected inputs are text raster grids for coarse water depth, fine water depth, fine DEM/topographic features, and optional real-case inputs. Arrays are loaded as `(N, H, W, C)` tensors.

Typical outputs are:

- trained model checkpoints (`.pth`);
- normalization parameters (`.pt`);
- prediction text files and figures;
- training-history plots and pickle files;
- metric summaries and comparison plots.

## Dependencies

Core dependencies are listed in `requirements.txt`: PyTorch, NumPy, SciPy, scikit-learn, Matplotlib, mpi4py, and psutil.

## HPC Notes

The distributed training workflow was tested on the Frontier supercomputer (Oak Ridge National Laboratory). Depending on the target HPC system, NCCL and network-interface environment variables may need to be adjusted.

## Citation

Please cite the associated publication and the Zenodo DOI corresponding to the version of the software used.

## License

This project is released under the MIT License. See the `LICENSE` file for details.