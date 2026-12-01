#!/bin/bash
# ==============================================================================
# job_launcher.sh — Bulk training launcher for JUPITER (JSC, 4x GH200)
#
# Inspired by code_for_frontier/job_launcher.sh and extended to allow:
#   - Sweeping multiple base configurations (CASENAMES=(...)) AND multiple tries
#     (TRY_FIRST..TRY_LAST) in a single pass.
#   - Optionally varying the SEED per try (INCREMENT_SEED_PER_TRY=0 by default
#     to preserve the exact Frontier behaviour).
#   - Dry-run mode without submitting: DRY_RUN=1 bash job_launcher.sh
#
# PREREQUISITE ON JUPITER (compute nodes have no internet access):
#   Run once on the login node before submitting the batch of jobs:
#     BASE_DIR=/path/to/project bash script.sh --setup-only
# ==============================================================================
set -eo pipefail

#! ================= STUDY CONFIGURATION TO FILL IN =================
WALLTIME="${WALLTIME:-02:30:00}" # Time limit per job (2 h in hh:mm:ss format, or minutes, e.g. 04:00:00)
STUDY_FOLDER="${STUDY_FOLDER:-3_data_size_study/data_doubled}"
JOBNAME_PREFIX="${JOBNAME_PREFIX:-}" # Optional short prefix for the Slurm job name (if left empty, each CASENAME is used)
TRY_FIRST="${TRY_FIRST:-1}"
TRY_LAST="${TRY_LAST:-25}"

ACCOUNT='ehrtas'                       # Computing account on JUPITER (project ehrtas)
PARTITION='booster'                    # GH200 partition on JUPITER (booster)
# List of .txt templates inside ${BASE_DIR}/cfg/${STUDY_FOLDER}/ (without .txt)
# You can provide one or several different configurations to submit them all:
CASENAMES=(
    'MAE_MSE_1e-2'
)

# If set to 1, adds (NUMTRY - 1) to the cfg SEED to assess real statistical variability
INCREMENT_SEED_PER_TRY=0

#! ================= PROJECT PATHS =================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-/e/project1/ehrtas/perezgarcadecarellan1/revision1}"  # JUPITER $PROJECT (EXAJUST, /e/...)
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    if [[ "${BASE_DIR}" == "[FILL_IN]" ]] || [[ "${ACCOUNT}" == "[FILL_IN]" ]] || [[ "${WALLTIME}" == "[FILL_IN]" ]]; then
        echo "ERROR: Fill in ACCOUNT, WALLTIME and BASE_DIR in job_launcher.sh before submitting (or try DRY_RUN=1 BASE_DIR=${SCRIPT_DIR})." >&2
        exit 1
    fi
fi

CFG_STUDY_DIR="${BASE_DIR}/cfg/${STUDY_FOLDER}"
SBATCH_TEMPLATE="${SCRIPT_DIR}/sbatch.sh"

if [ ! -f "${SBATCH_TEMPLATE}" ]; then
    echo "ERROR: sbatch template not found at ${SBATCH_TEMPLATE}" >&2
    exit 1
fi

# Create the output folder structure (avoids failures when writing logs or models)
mkdir -p "${BASE_DIR}/models/${STUDY_FOLDER}" \
         "${BASE_DIR}/results/${STUDY_FOLDER}" \
         "${BASE_DIR}/logs/${STUDY_FOLDER}" \
         "${BASE_DIR}/sbatch/${STUDY_FOLDER}"

TOTAL_SUBMITTED=0

for CASENAME in "${CASENAMES[@]}"; do
    CFG_TEMPLATE="${CFG_STUDY_DIR}/${CASENAME}.txt"   # Template with NUMTRY/CASENAME; NEVER modified in-place
    if [ ! -f "${CFG_TEMPLATE}" ]; then
        echo "ERROR: Configuration template does not exist: ${CFG_TEMPLATE}" >&2
        exit 1
    fi

    if [ -n "${JOBNAME_PREFIX}" ]; then
        JOBNAME="${JOBNAME_PREFIX}_${CASENAME}"
    else
        JOBNAME="${CASENAME}"
    fi

    for NUMTRY in $(seq "${TRY_FIRST}" "${TRY_LAST}"); do
        TRY_CFG="${CFG_STUDY_DIR}/${CASENAME}_${NUMTRY}.txt"
        TRY_SBATCH="${BASE_DIR}/sbatch/${STUDY_FOLDER}/sbatch_${CASENAME}_${NUMTRY}.sh"

        # 1) Generate the config for this try by substituting CASENAME and NUMTRY
        cp "${CFG_TEMPLATE}" "${TRY_CFG}"
        sed -i \
            -e "s|CASENAME|${CASENAME}|g" \
            -e "s|NUMTRY|${NUMTRY}|g" \
            "${TRY_CFG}"

        # Optional: shift the SEED per try if explicitly requested
        if [ "${INCREMENT_SEED_PER_TRY}" -eq 1 ]; then
            BASE_SEED=$(grep -E -m1 '^[[:space:]]*SEED[[:space:]]*=' "${TRY_CFG}" | cut -d= -f2- | sed 's/#.*//' | tr -d '[:space:]' || true)
            if [[ "${BASE_SEED}" =~ ^[0-9]+$ ]]; then
                NEW_SEED=$(( BASE_SEED + NUMTRY - 1 ))
                sed -i -E "s|^([[:space:]]*SEED[[:space:]]*=[[:space:]]*)[0-9]+|\1${NEW_SEED}|" "${TRY_CFG}"
            fi
        fi

        # Also pre-create any specific subfolders declared inside TRY_CFG
        for key in MODEL_SAVE_PATH NORM_PARAMS_SAVE_PATH VISUALIZATION_SAVE_PATH HISTORY_SAVE_PATH; do
            val=$(grep -E -m1 "^[[:space:]]*${key}[[:space:]]*=" "${TRY_CFG}" | cut -d= -f2- | sed 's/#.*//' | sed "s/[\"']//g" | awk '{print $1}' || true)
            [ -n "${val}" ] && mkdir -p "$(dirname "${val}")"
        done

        # 2) Generate the sbatch script for this try by filling in placeholders and paths
        cp "${SBATCH_TEMPLATE}" "${TRY_SBATCH}"
        sed -i \
            -e "s|^#SBATCH --account=\[FILL_IN\]|#SBATCH --account=${ACCOUNT}|g" \
            -e "s|^#SBATCH --partition=booster|#SBATCH --partition=${PARTITION}|g" \
            -e "s|^#SBATCH --time=\[FILL_IN\]|#SBATCH --time=${WALLTIME}|g" \
            -e "s|^#SBATCH --output=\[FILL_IN\]|#SBATCH --output=${BASE_DIR}|g" \
            -e "s|^#SBATCH --error=\[FILL_IN\]|#SBATCH --error=${BASE_DIR}|g" \
            -e "s|^BASE_DIR=\"\${BASE_DIR:-\[FILL_IN\]}\"|BASE_DIR=\"\${BASE_DIR:-${BASE_DIR}}\"|g" \
            -e "s|JOBNAME|${JOBNAME}|g" \
            -e "s|STUDY_FOLDER|${STUDY_FOLDER}|g" \
            -e "s|NUMTRY|${NUMTRY}|g" \
            -e "s|TRY_CFG|${TRY_CFG}|g" \
            "${TRY_SBATCH}"

        # 3) Submit to Slurm (on JUPITER we use --export=ALL or a clean export depending on the environment; sbatch.sh loads its modules)
        if [ "${DRY_RUN:-0}" = "1" ]; then
            echo "[DRY_RUN] Generated ${TRY_CFG} and ${TRY_SBATCH} (not submitted to sbatch)"
        else
            echo "Submitting ${TRY_SBATCH} (cfg: ${TRY_CFG})"
            sbatch "${TRY_SBATCH}"
        fi
        TOTAL_SUBMITTED=$(( TOTAL_SUBMITTED + 1 ))
    done
done

echo "=================================================================="
echo "Total training runs processed: ${TOTAL_SUBMITTED}"
echo "=================================================================="
