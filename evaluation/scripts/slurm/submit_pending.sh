#!/bin/bash
# Submit every unscored (panel, run) pair as one array; MAX_PARALLEL limits concurrent GPUs.
#   bash scripts/slurm/submit_pending.sh            (run from evaluation/ on the login node)
# Refuses while other gda-eval jobs are queued or running, because a pair that is still being
# scored also counts as "pending" and two jobs must never write the same output folder.
# FORCE=1 skips that check (only when you are sure the queued jobs touch other pairs).
# Default MAX_PARALLEL=2 leaves GPUs for the training jobs that share the account.
set -euo pipefail
source scripts/cluster/env.sh
if [ "${FORCE:-0}" != "1" ] && command -v squeue >/dev/null; then
  ACTIVE=$(squeue -u "$USER" -h -o "%i %j %T" | grep " gda-eval-" || true)
  if [ -n "$ACTIVE" ]; then
    echo "gda-eval jobs are still queued/running:"; echo "$ACTIVE"
    echo "Wait for them to finish (or FORCE=1 if they cannot overlap with pending pairs)."; exit 1
  fi
fi
JOBS="$(pwd)/logs/jobs_$(date +%Y%m%d_%H%M%S).tsv"
python -m gda_eval.cli pending --write-list "$JOBS"
N=$(grep -c . "$JOBS" || true)
if [ "$N" -eq 0 ]; then echo "nothing pending"; exit 0; fi
bash scripts/slurm/sb.sh gpu --array=0-$((N - 1))%${MAX_PARALLEL:-2} --export=ALL,JOBS="$JOBS" \
  scripts/slurm/eval_array.sbatch
echo "submitted $N jobs (list: $JOBS)"
