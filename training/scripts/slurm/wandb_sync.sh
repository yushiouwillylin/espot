#!/bin/bash
# Upload offline W&B runs (only needed when compute nodes have no internet). Login node only.
#   scripts/slurm/wandb_sync.sh            # once
#   scripts/slurm/wandb_sync.sh --loop     # every 15 minutes; leave it running in tmux
# A job part is uploaded once its files have been quiet for 20 minutes (its job has ended).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/site.env"
source "$HERE/package.env"
source "$GDA_VENV/bin/activate"

sync_once() {
  shopt -s nullglob
  local n=0
  for d in "$WANDB_DIR"/wandb/offline-run-*; do
    [[ -e $d/.gda_synced ]] && continue
    [[ -n $(find "$d" -mmin -20 -print -quit) ]] && continue      # still being written
    if nice -n 10 wandb sync "$d"; then touch "$d/.gda_synced"; n=$((n + 1)); fi
  done
  echo "$(date -Is) uploaded $n offline run part(s)"
}

if [[ ${1:-} == --loop ]]; then
  while true; do sync_once; sleep 900; done
else
  sync_once
fi
