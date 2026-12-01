#!/bin/bash
# ==============================================================================
# sbatch.sh — Slurm template for 1 node with 4x NVIDIA GH200 on JUPITER (JSC)
#
# Chosen HPC design:
#   --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --gres=gpu:4
#   + srun launching a single wrapper (script.sh) that invokes:
#     torchrun --standalone --nnodes=1 --nproc_per_node=4 main.py --config ...
#
# Why this combination is more robust on Slurm + GH200 (JUPITER) than srun -n 4:
#   1) On 1 node, torchrun --standalone manages the 4 local workers over loopback
#      (127.0.0.1) with an automatically chosen free port (no MASTER_PORT collisions and no
#      multi-NIC hostname issues (ib0/hsn) that are common at JSC without torchrun_jsc).
#   2) The 4 ranks see the full NVLink 4 topology (900 GB/s intra-node) without
#      artificial GPU cgroup isolation between separate Slurm tasks, with each rank
#      pinning its GPU via LOCAL_RANK (0..3).
#   3) script.sh runs exactly once per node (clean module loading and checks).
#
# NOTE on the JUPITER Booster:
#   - Each node has 4 GH200 = 4 Hopper GPUs (96 GB HBM3 each) + 4 Grace ARM CPUs
#     (72 Neoverse V2 cores each = 288 physical cores per node, no SMT).
#   - Before submitting the first job, run ONCE on the login node:
#       bash script.sh --setup-only
# ==============================================================================

#SBATCH --account=ehrtas
#SBATCH --partition=booster
# #SBATCH --reservation=develbooster   # Uncomment only for short tests (max. 2h on JUPITER)
#SBATCH --job-name=chunk_15_MAE_MSE_1e-2_1
#SBATCH --time=00:30:00              # Format HH:MM:SS or minutes, e.g. 04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288            # Full JUPITER Booster node: 4x72 = 288 ARM64 cores
#SBATCH --gres=gpu:4                   # 4 NVIDIA GH200 GPUs of the node
#SBATCH --output=/e/project1/ehrtas/perezgarcadecarellan1/revision1/logs/4_partitioned_study/PT/chunk_15/slurm-%j.out
#SBATCH --error=/e/project1/ehrtas/perezgarcadecarellan1/revision1/logs/4_partitioned_study/PT/chunk_15/slurm-%j.err

set -eo pipefail

# === Project root path on JUPITER (e.g. under $PROJECT or $SCRATCH) ===
BASE_DIR="${BASE_DIR:-/e/project1/ehrtas/perezgarcadecarellan1/revision1}"
script="${BASE_DIR}/script.sh"
LOG_DIR="${BASE_DIR}/logs/4_partitioned_study/PT/chunk_15"

n_try="1"
cfg_file="/e/project1/ehrtas/perezgarcadecarellan1/revision1/cfg/4_partitioned_study/PT/chunk_15/MAE_MSE_1e-2_1.txt"

mkdir -p "$LOG_DIR"

# Keeps exactly the pattern chunk_15_MAE_MSE_1e-2_1-SLURM_JOB_ID.{o,e} to maintain
# fully compatible with the log parsers of data_postprocessing.py
log_out="${LOG_DIR}/chunk_15_MAE_MSE_1e-2_${n_try}-${SLURM_JOB_ID}.o"
log_err="${LOG_DIR}/chunk_15_MAE_MSE_1e-2_${n_try}-${SLURM_JOB_ID}.e"

export BASE_DIR
export NPROC_PER_NODE=4
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

echo "[Slurm Job ${SLURM_JOB_ID}] Node: $(hostname) | GPUs: ${NPROC_PER_NODE} | Config: ${cfg_file}"

srun --nodes=1 \
     --ntasks=1 \
     --cpus-per-task="${SLURM_CPUS_PER_TASK:-288}" \
     --cpu-bind=none \
     bash "$script" "$cfg_file" >"$log_out" 2>"$log_err"
