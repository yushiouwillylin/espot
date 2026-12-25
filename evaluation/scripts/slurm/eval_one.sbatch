#!/bin/bash
#SBATCH --job-name=gda-eval-run
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Score one training run on every panel that takes its budget:  sbatch scripts/slurm/eval_one.sbatch RUN_DIR
# (a budget-64 run is scored on all 9 panels, ~3-4 h; resubmitting resumes finished stages)
# Submit through the wrapper (adds account/partition/GPU type from the training site.env):
#   bash scripts/slurm/sb.sh gpu scripts/slurm/eval_one.sbatch RUN_DIR
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
RUN_DIR="${1:?usage: sbatch eval_one.sbatch RUN_DIR}"
python -m gda_eval.cli score --run-dir "$RUN_DIR"
