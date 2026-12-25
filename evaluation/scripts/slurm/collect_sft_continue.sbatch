#!/bin/bash
#SBATCH --job-name=sftc-gda-collect
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# CPU only: tables for the SFT-only ablation in eval_results/sft_continue_full64_v1/_collected/.
#   bash scripts/slurm/sb.sh cpu scripts/slurm/collect_sft_continue.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/cluster/env.sh"
python -m gda_eval.cli --config configs/eval_sft_continue.yaml collect
