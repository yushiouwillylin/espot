#!/bin/bash
#SBATCH --job-name=gda-eval-collect
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# CPU only: tidy tables (+ figures when matplotlib is installed; otherwise make them on Colab).
#   bash scripts/slurm/sb.sh cpu scripts/slurm/collect.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
python -m gda_eval.cli collect
if python -c "import matplotlib" 2>/dev/null; then
  python -m gda_eval.cli figures --panel stratified        # case study: case_study_budget (64)
else
  echo "matplotlib not installed in this env: tables are in _collected/; run 'figures' on Colab."
fi
