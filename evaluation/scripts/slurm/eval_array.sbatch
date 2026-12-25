#!/bin/bash
#SBATCH --job-name=gda-eval-array
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
# One array task = one (panel, run) line of $JOBS (written by `gda-eval pending --write-list`).
# Submit through the wrapper (adds account/partition/GPU type from the training site.env):
#   submitted by scripts/slurm/submit_pending.sh (do not sbatch directly)
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${JOBS:?JOBS not set}")
PANEL=$(echo "$LINE" | cut -f1); NAME=$(echo "$LINE" | cut -f2); DIR=$(echo "$LINE" | cut -f3)
if [ "$NAME" = "base" ]; then
  python -m gda_eval.cli score-base --panel "$PANEL"
else
  python -m gda_eval.cli score --run-dir "$DIR" --panel "$PANEL"
fi
