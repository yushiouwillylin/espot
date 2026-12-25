#!/bin/bash
#SBATCH --job-name=gda-eval-panels
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Once per study: build panels (skips any already built), freeze human features, score the base model.
# Submit through the wrapper (adds account/partition/GPU type from the training site.env):
#   bash scripts/slurm/sb.sh gpu scripts/slurm/eval_panels.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
python -m gda_eval.cli env
python -m gda_eval.cli panels build
python -m gda_eval.cli panels freeze
python -m gda_eval.cli score-base
