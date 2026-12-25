#!/bin/bash
# Queue evaluation of one run to start when its training job succeeds (run from evaluation/):
#   bash scripts/slurm/chain_after_training.sh TRAIN_JOB_ID RUN_DIR
# Note: training jobs resubmit themselves at the 12 h limit under a NEW job id, so only chain on the
# job that will finish the run; otherwise prefer submit_pending.sh after runs complete.
set -euo pipefail
bash scripts/slurm/sb.sh gpu --dependency=afterok:"${1:?TRAIN_JOB_ID}" scripts/slurm/eval_one.sbatch "${2:?RUN_DIR}"
