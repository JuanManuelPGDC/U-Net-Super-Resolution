#!/bin/bash
# ==============================================================================
# run_all.sh — full statistical analysis of the paper
#
# Usage:  bash run_all.sh          (everything)
#         bash run_all.sh 1        (a single study: 1..4)  ... etc.
#         bash run_all.sh extract  (only extract_results.py)
#
# The campaign base directory (logs/, cfg/, ...) can be overridden with the
# REVISION1_BASE environment variable; it defaults to the original JUPITER path.
# ==============================================================================
set -uo pipefail
cd "$(dirname "$0")"
BASE="${REVISION1_BASE:-/e/project1/ehrtas/perezgarcadecarellan1/revision1}"

# JUPITER Python environment (exact module names of the Stage 2026 software)
module --force purge 2>/dev/null || true
module load Stages/2026
module load GCCcore/14.3.0
module load Python/3.13.5
module load matplotlib/3.10.5

ONLY="${1:-all}"

run() {  # run <name> <script>
  if [[ "$ONLY" == "all" || "$ONLY" == "$1" ]]; then
    echo ""; echo "================ $1 : $2 ================"
    python3 "$2" "$BASE" || echo "ERROR in $2 (continuing)"
  fi
}

run extract extract_results.py
run study1  study1_loss.py
run study2  study2_layer.py
run study3  study3_datasize.py
run study4  study4_approaches.py

echo ""
echo "=============================================================="
echo " Done. Outputs in: $(pwd)/outputs/{figures,tables,stats}"
echo " Also check: missing_runs.txt"
echo "=============================================================="
