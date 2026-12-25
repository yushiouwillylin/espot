#!/bin/bash
#SBATCH --job-name=gda-eval-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# 3-book end-to-end check of every GPU path (vLLM, encoders, perplexity). Run once before the study.
# Outputs go to eval_panels/.../_smoke and eval_results/.../_smoke (safe to delete afterwards).
# Submit through the wrapper (adds account/partition/GPU type from the training site.env):
#   ANY_GPU=1 bash scripts/slurm/sb.sh gpu scripts/slurm/smoke.sbatch   (or with GDA_GPU_TYPE set)
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
python -m gda_eval.cli env
if [ -n "${1:-}" ]; then
  python -m gda_eval.cli smoke --run-dir "$1"
else
  python -m gda_eval.cli smoke
fi
