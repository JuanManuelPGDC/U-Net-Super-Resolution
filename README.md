# U-Net Super-Resolution of Hydrodynamic Flood Simulations — training and analysis code

Code used in the revised version of the manuscript *"A Statistical Sensitivity
Analysis of Training Choices for U-Net Super-Resolution of Hydrodynamic Flood
Simulations"* (Elsevier, *Artificial Intelligence in Geosciences*). It trains a
U-Net that downscales coarse-grid (120 m) TRITON flood-depth simulations to a
fine grid (30 m, factor 4), and performs the replicated statistical analysis of
the paper (25 training runs per configuration, bootstrap confidence intervals,
hypothesis tests with Holm correction, effect sizes).

The campaign was executed on the JUPITER booster (Jülich Supercomputing
Centre; 4 × NVIDIA GH200 per node, PyTorch 2.9 with DDP).

## Layout

| Path | Contents |
|---|---|
| `code/` | Model, losses, data pipeline and training/evaluation entry point (`main.py`, `unet_model.py`, `data_preparation.py`, `data_postprocessing.py`). |
| `cfg/` | One configuration file per training run, grouped by study: loss-function sweep, input layer (BI/SG), dataset size (Few/Many) and spatial strategies (FS/PB/PT). Paths inside the configs point to the JUPITER scratch locations where the input rasters live. |
| `script.sh` | Per-job wrapper for JUPITER (JSC modules: Stages/2026, GCC, CUDA, Python 3.13, PyTorch; optional lightweight venv). |
| `job_launcher.sh` | Generates and submits the full replicated campaign via Slurm. |
| `sbatch.sh`, `sbatch/` | Slurm templates (1 node, 4 × GH200, `torchrun --standalone --nproc_per_node=4`). |
| `analysis/` | Statistical pipeline of the paper: `extract_results.py` parses every training log into `results.csv`; `study1_loss.py`–`study4_approaches.py` produce the figures and tables of Section 4 and the Appendix (mean ± std over the 25 runs, 95% bootstrap confidence intervals, Mann–Whitney/Kruskal–Wallis tests with Holm correction, effect sizes). `results.csv` — one row per run with all metrics — is included in this deposit, so the whole statistical analysis can be reproduced without retraining. |

## Requirements

- Python ≥ 3.10 with PyTorch ≥ 2.0 (CUDA build for training).
- On JSC systems: `module load Stages/2026 GCC CUDA Python PyTorch`.
- The analysis scripts additionally need `numpy`, `scipy`, `pandas` and
  `matplotlib` (`analysis/run_all.sh` loads the JSC modules for this).

## Reproducing the campaign

```bash
# 1) adapt the data paths in cfg/ (input rasters: coarse/fine depth chunks,
#    topographic features, DEM), the account/partition in job_launcher.sh,
#    and the campaign base directory in sbatch/ and analysis/run_all.sh
bash job_launcher.sh          # trains every configuration 25 times (Slurm)

# 2) statistical analysis of all runs (figures + tables of the paper);
#    without a logs/ tree, the included analysis/results.csv can be used
cd analysis && bash run_all.sh
```

## Input data

The training rasters are generated with the TRITON hydrodynamic model
(https://code.ornl.gov/hydro/triton) for the Allatoona test case and are **not
part of this deposit**; every cfg file documents the exact chunk layout
(coarse 120 m and fine 30 m depth fields, DEM/slope/catchment topographic
features) so the datasets can be regenerated. Normalization parameters
(min–max after `log1p`) are computed from the training split only and saved
with each checkpoint.

## License

Distributed under the MIT license (see `LICENSE`). If you use this code,
please cite the manuscript and this deposit.
