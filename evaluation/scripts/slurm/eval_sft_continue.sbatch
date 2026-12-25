#!/bin/bash
#SBATCH --job-name=sftc-gda-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Score the SFT-only ablation (1+0 re-scored, 2+0, 3+0) on the stratified panel, one run after another.
#   bash scripts/slurm/sb.sh gpu --export=ALL,LIMIT=1 scripts/slurm/eval_sft_continue.sbatch   # first run only
#   bash scripts/slurm/sb.sh gpu scripts/slurm/eval_sft_continue.sbatch                        # all pending
# Resubmitting resumes: finished stages and runs are skipped. The job name avoids gda-eval-* (would
# block submit_pending.sh) and gda-* (training).
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
python -m gda_eval.cli --config configs/eval_sft_continue.yaml \
  score-pending --panel stratified --no-base ${LIMIT:+--limit "$LIMIT"}
