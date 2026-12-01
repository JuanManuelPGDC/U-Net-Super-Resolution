#!/bin/bash
# ==============================================================================
# script.sh — Python environment setup (aarch64 / GH200) and launch with torchrun
# Target cluster: JUPITER Booster (JSC) — 4x NVIDIA GH200 Grace-Hopper per node
#
# Usage modes:
#   1) Set up the environment ONCE from a JUPITER login node (with internet):
#        bash script.sh --setup-only
#
#   2) Launch training (invoked automatically by sbatch.sh, or manually):
#        bash script.sh /path/to/config.txt
#
#   3) Force 1 GPU (e.g. quick test or an RTX 5090-class workstation):
#        CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash script.sh /path/to/config.txt
# ==============================================================================
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# === Base paths (adjust BASE_DIR to your project under JUPITER $PROJECT / $SCRATCH) ===
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}}"
CODE_DIR="${CODE_DIR:-${BASE_DIR}/code}"

# === Python environment mode on JUPITER (choose one) ===
#   "modules_venv" : (RECOMMENDED on JUPITER) Loads the official JSC modules
#                    (Stages + PyTorch built for ARM64/GH200 + NVLink) and creates
#                    a lightweight venv with --system-site-packages for extra packages.
#   "modules_only" : Uses only the JSC modules without creating a venv.
#   "pure_venv"    : Creates an isolated venv from scratch and installs CUDA PyTorch (aarch64
#                    or x86_64) via pip. Requires running --setup-only on the login node.
ENV_MODE="${ENV_MODE:-modules_venv}"
JSC_STAGE="${JSC_STAGE:-2026}"   # If Stages/2026 is not yet active on your account, falls back to 2025
VENV_DIR="${VENV_DIR:-${BASE_DIR}/venv_gh200_${ENV_MODE}}"
TORCH_CUDA_INDEX_AARCH64="${TORCH_CUDA_INDEX_AARCH64:-https://download.pytorch.org/whl/cu128}"

SETUP_ONLY=0
if [ "${1:-}" = "--setup-only" ]; then
    SETUP_ONLY=1
fi

cfg_file="${1:-${BASE_DIR}/cfg/1_loss_study/MAE_MSE_0_1.txt}"
if [ "${SETUP_ONLY}" -eq 0 ] && [ ! -f "$cfg_file" ]; then
    echo "ERROR: configuration file '$cfg_file' does not exist" >&2
    exit 1
fi

# ------------------------------------------------------------------------------
# 1. Optional loading of Environment Modules on JUPITER (JSC)
# ------------------------------------------------------------------------------
load_jsc_modules() {
    if ! command -v module >/dev/null 2>&1; then
        # In non-login Slurm subshells, initialize Lmod if available
        for init_sh in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
            if [ -f "$init_sh" ]; then
                # shellcheck disable=SC1090
                source "$init_sh"
                break
            fi
        done
    fi

    if ! command -v module >/dev/null 2>&1; then
        echo "ERROR: 'module' command not available and ENV_MODE='${ENV_MODE}'. Use ENV_MODE=pure_venv outside the cluster." >&2
        exit 1
    fi

    echo "Loading JSC software modules (JUPITER GH200 / aarch64)..."
    module purge || true
    if ! module load "Stages/${JSC_STAGE}" 2>/dev/null; then
        echo "  Stages/${JSC_STAGE} not available; trying Stages/2025..."
        module load Stages/2025
    fi

    # JSC-native GCC + CUDA + Python + PyTorch (optimized for Grace-Hopper and NCCL/NVLink)
    module load GCC CUDA Python
    module load PyTorch

    # Usual EasyBuild scientific packages at JSC (optional: if any of them is renamed
    # between Stages, the venv with --system-site-packages will cover it via pip)
    for opt_mod in SciPy-Stack SciPy-bundle scikit-learn matplotlib psutil; do
        module load "${opt_mod}" 2>/dev/null || true
    done
}

py_ok() {  # Python >= 3.10 recommended for PyTorch 2.5+ on ARM64/GH200
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null
}

missing_python_deps() {
    "$1" - <<'EOF'
import importlib, sys
required = ["torch", "numpy", "scipy", "sklearn", "matplotlib", "psutil"]
missing = []
for mod in required:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(mod)
print(" ".join(missing))
EOF
}

# ------------------------------------------------------------------------------
# 2. Activate / build the Python environment according to ENV_MODE
# ------------------------------------------------------------------------------
case "${ENV_MODE}" in
    modules_only)
        load_jsc_modules
        ;;

    modules_venv)
        load_jsc_modules
        # Atomic lock in case several jobs start the first-time creation simultaneously
        LOCK_DIR="${VENV_DIR}.lock"
        if [ ! -f "${VENV_DIR}/bin/activate" ]; then
            if mkdir "${LOCK_DIR}" 2>/dev/null; then
                trap 'rm -rf "${LOCK_DIR}"' EXIT
                echo "Creating venv (with --system-site-packages on top of JSC PyTorch) at ${VENV_DIR}..."
                python3 -m venv --system-site-packages "${VENV_DIR}"
                # Install only what is not already covered by the JSC modules
                MISSING_PKGS=$(missing_python_deps "${VENV_DIR}/bin/python")
                if [ -n "${MISSING_PKGS}" ]; then
                    echo "Installing missing dependencies in the venv: ${MISSING_PKGS}"
                    # Map sklearn -> scikit-learn
                    PIP_PKGS="${MISSING_PKGS//sklearn/scikit-learn}"
                    if ! "${VENV_DIR}/bin/pip" install --no-cache-dir ${PIP_PKGS}; then
                        echo "ERROR: pip install failed (${PIP_PKGS}). JUPITER compute nodes have NO internet access." >&2
                        echo "Run once from the login node:  bash script.sh --setup-only" >&2
                        rm -rf "${VENV_DIR}"
                        exit 1
                    fi
                fi
                rm -rf "${LOCK_DIR}"
                trap - EXIT
            else
                echo "Waiting for another process to finish creating ${VENV_DIR}..."
                while [ -d "${LOCK_DIR}" ]; do sleep 2; done
            fi
        fi
        # shellcheck disable=SC1091
        source "${VENV_DIR}/bin/activate"
        ;;

    pure_venv)
        if [ -d "${VENV_DIR}" ] && ! py_ok "${VENV_DIR}/bin/python"; then
            echo "The existing venv uses Python < 3.10; recreating ${VENV_DIR}..."
            rm -rf "${VENV_DIR}"
        fi
        if [ ! -f "${VENV_DIR}/bin/activate" ]; then
            BASE_PY=""
            for cand in python3.12 python3.11 python3.10 python3; do
                if command -v "${cand}" >/dev/null 2>&1 && py_ok "${cand}"; then
                    BASE_PY="${cand}"; break
                fi
            done
            if [ -z "${BASE_PY}" ]; then
                echo "ERROR: no Python >= 3.10 found to create pure_venv. Load a Python module or use ENV_MODE=modules_venv." >&2
                exit 1
            fi
            echo "Creating pure_venv at ${VENV_DIR} with $(${BASE_PY} --version 2>&1) (architecture: $(uname -m))..."
            "${BASE_PY}" -m venv "${VENV_DIR}"
            if ! "${VENV_DIR}/bin/pip" install --upgrade pip; then
                echo "ERROR: no access to PyPI. Run 'ENV_MODE=pure_venv bash script.sh --setup-only' on the login node." >&2
                rm -rf "${VENV_DIR}"
                exit 1
            fi
            ARCH="$(uname -m)"
            if [ "${ARCH}" = "aarch64" ]; then
                # On ARM64 (Grace-Hopper GH200) the CUDA wheels index (sbsa/aarch64) is essential
                echo "aarch64 architecture detected: installing torch with CUDA support from ${TORCH_CUDA_INDEX_AARCH64}..."
                "${VENV_DIR}/bin/pip" install --no-cache-dir torch --index-url "${TORCH_CUDA_INDEX_AARCH64}"
            else
                "${VENV_DIR}/bin/pip" install --no-cache-dir torch
            fi
            "${VENV_DIR}/bin/pip" install --no-cache-dir numpy scipy scikit-learn matplotlib psutil
        fi
        # shellcheck disable=SC1091
        source "${VENV_DIR}/bin/activate"
        ;;

    *)
        echo "ERROR: unknown ENV_MODE '${ENV_MODE}' (options: modules_venv | modules_only | pure_venv)" >&2
        exit 1
        ;;
esac

if [ "${SETUP_ONLY}" -eq 1 ]; then
    echo "✅ Python environment (${ENV_MODE}) ready."
    python3 -c "import torch, numpy, scipy, sklearn, matplotlib, psutil; print('PyTorch:', torch.__version__, '| CUDA build:', torch.version.cuda, '| Arch:', '$(uname -m)')"
    exit 0
fi

# ------------------------------------------------------------------------------
# 3. CPU thread configuration (Grace ARM Neoverse V2: 72 cores/chip, 288/node)
#    and runtime environment variables
# ------------------------------------------------------------------------------
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# Avoid CUDA allocator fragmentation with large FP32 meshes
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# torch.compile / Triton caches on the JUPITER node's local RAM disk (/tmp) (avoids stalls on GPFS $HOME)
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER:-user}_triton_${SLURM_JOB_ID:-local}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/${USER:-user}_inductor_${SLURM_JOB_ID:-local}}"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

# Number of processes (GPUs) to launch on this node:
# If NPROC_PER_NODE is not forced externally, we detect how many GPUs PyTorch sees (4 on a JUPITER Booster node).
if [ -z "${NPROC_PER_NODE:-}" ]; then
    NPROC_PER_NODE=$(python3 -c "import torch; n = torch.cuda.device_count(); print(n if n > 0 else 1)")
fi

# Clean distribution of OpenMP threads across ranks and DataLoader workers (avoids oversubscription on the 288 Grace cores)
if [ -z "${OMP_NUM_THREADS:-}" ]; then
    TOTAL_CORES="${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 16)}"
    CALC_THREADS=$(( TOTAL_CORES / (NPROC_PER_NODE * 2) ))
    [ "${CALC_THREADS}" -lt 1 ] && CALC_THREADS=1
    [ "${CALC_THREADS}" -gt 16 ] && CALC_THREADS=16
    export OMP_NUM_THREADS="${CALC_THREADS}"
fi

# Quick check of visible GPUs before starting torchrun
python3 - <<EOF || { echo "ERROR: PyTorch does not detect the expected GPUs (NPROC_PER_NODE=${NPROC_PER_NODE})." >&2; exit 1; }
import torch
avail = torch.cuda.is_available()
count = torch.cuda.device_count()
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) | CUDA available: {avail} | Visible GPUs: {count}")
assert avail and count >= int("${NPROC_PER_NODE}"), f"${NPROC_PER_NODE} GPUs were requested but torch only sees {count}"
for idx in range(int("${NPROC_PER_NODE}")):
    props = torch.cuda.get_device_properties(idx)
    print(f"  [GPU {idx}] {props.name} — {props.total_memory / (1024**3):.1f} GB VRAM")
EOF

# ------------------------------------------------------------------------------
# 4. Defensive pre-creation of the output directories defined in the cfg
# ------------------------------------------------------------------------------
get_cfg_dir() {
    local val
    val=$(grep -E -m1 "^[[:space:]]*${1}[[:space:]]*=" "$cfg_file" | cut -d= -f2- | sed 's/#.*//' | sed "s/[\"']//g" | awk '{print $1}' || true)
    if [ -n "$val" ]; then
        dirname "$val"
    fi
}

for key in MODEL_SAVE_PATH NORM_PARAMS_SAVE_PATH VISUALIZATION_SAVE_PATH HISTORY_SAVE_PATH; do
    dir_path="$(get_cfg_dir "${key}")"
    [ -n "${dir_path}" ] && mkdir -p "${dir_path}"
done


# ------------------------------------------------------------------------------
# 4.5 Stage data to local disk (/tmp is RAM on the booster nodes).
#     Reason: opening ~161k small files directly from GPFS/EXAJUST
#     clogs the node's storage client (D-state in cxiWaitEventWait).
#     Activated ONLY if the cfg references data/PB and PB.tar exists.
# ------------------------------------------------------------------------------
STAGE_REWRITE_FROM="${STAGE_REWRITE_FROM:-/e/scratch/ehrtas/perezgarcadecarellan1/revision1/data/PB}"
STAGE_TAR_SRC="${STAGE_TAR_SRC:-${STAGE_REWRITE_FROM}.tar}"
if grep -q "${STAGE_REWRITE_FROM}" "$cfg_file" 2>/dev/null && [ -f "${STAGE_TAR_SRC}" ]; then
    LOCAL_DATA_ROOT="${TMPDIR:-/tmp}/${USER:-user}_staged_${SLURM_JOB_ID:-local}"
    mkdir -p "${LOCAL_DATA_ROOT}"
    echo "[stage] Copying ${STAGE_TAR_SRC} to the node (sequential, no metadata storm)..."
    cp "${STAGE_TAR_SRC}" "${LOCAL_DATA_ROOT}/"
    echo "[stage] Extracting into ${LOCAL_DATA_ROOT}..."
    tar -xf "${LOCAL_DATA_ROOT}/$(basename "${STAGE_TAR_SRC}")" -C "${LOCAL_DATA_ROOT}"
    rm -f "${LOCAL_DATA_ROOT}/$(basename "${STAGE_TAR_SRC}")"
    LOCAL_DATA="${LOCAL_DATA_ROOT}/PB"
    if [ ! -d "${LOCAL_DATA}" ]; then
        echo "ERROR: after extraction ${LOCAL_DATA} does not exist" >&2
        exit 1
    fi
    # Copy of the cfg with the data paths rewritten to the local /tmp.
    # NOTE: the OUTPUT paths (models/results under /e/project1) remain untouched.
    STAGED_CFG="${LOCAL_DATA_ROOT}/$(basename "$cfg_file" .txt)_staged.txt"
    sed "s|${STAGE_REWRITE_FROM}|${LOCAL_DATA}|g" "$cfg_file" > "$STAGED_CFG"
    cfg_file="$STAGED_CFG"
    export STAGED_LOCAL_ROOT="${LOCAL_DATA_ROOT}"
    cleanup_stage() { [ -n "${STAGED_LOCAL_ROOT:-}" ] && rm -rf "${STAGED_LOCAL_ROOT}"; }
    trap cleanup_stage EXIT
    echo "[stage] Data at ${LOCAL_DATA}"
    echo "[stage] Rewritten CFG: ${STAGED_CFG}"
fi


cd "${CODE_DIR}"

echo "=================================================================="
echo "Launching training with torchrun (${NPROC_PER_NODE} GPU(s))"
echo "  Config : ${cfg_file}"
echo "  Code   : ${CODE_DIR}/main.py"
echo "  OMP_NUM_THREADS=${OMP_NUM_THREADS} | ENV_MODE=${ENV_MODE}"
echo "=================================================================="

# ------------------------------------------------------------------------------
# 5. Execution:
#    --standalone --nnodes=1 uses a local rendezvous (127.0.0.1 + free ephemeral port),
#    avoiding MASTER_PORT collisions and multi-NIC DNS resolution issues at JSC.
# ------------------------------------------------------------------------------
if [ -n "${SLURM_JOB_ID:-}" ]; then
    # Under Slurm (sbatch.sh already redirects stdout/stderr to JOBNAME_NUMTRY-JOBID.o / .e)
    torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
        main.py --config "$cfg_file"
else
    # Interactive execution / outside Slurm: save a copy under logs/ as on the 5090
    mkdir -p "${BASE_DIR}/logs"
    log="${BASE_DIR}/logs/$(basename "$cfg_file" .txt)_$(date +%Y%m%d_%H%M%S).log"
    echo "Interactive log: ${log}"
    torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
        main.py --config "$cfg_file" 2>&1 | tee "$log"
fi
