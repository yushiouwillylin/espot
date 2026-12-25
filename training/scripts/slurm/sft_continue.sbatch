#!/bin/bash
# SFT-only ablation for ONE replicate: 2+0 from the run's 1+0 adapter, then 3+0 from 2+0.
# Submitted by scripts/slurm/submit.sh continue ... (it sets account, GPU, time); do not sbatch directly.
#   $1 = real | smoke     $2 = arm (full64)     $3 = replicate
# smoke: trains the smoke-profile 1+0 first (8 books, a few steps), then 2+0 and 3+0: plumbing only.
#
# Wall time: SLURM sends USR1 15 min before the limit. We stop, resubmit this job and exit; the next
# job resumes from the newest rolling checkpoint of the unfinished epoch. Finished epochs are no-ops.
set -uo pipefail
PROFILE=$1 ARM=$2 REP=$3
source "$GDA_REPO/scripts/slurm/site.env"
source "$GDA_REPO/scripts/slurm/package.env"
source "$GDA_VENV/bin/activate"
cd "$GDA_REPO"
export GDA_SCRATCH="${SLURM_TMPDIR:-/tmp/$USER}/gda_$SLURM_JOB_ID"
mkdir -p "$GDA_SCRATCH" "$GDA_LOG_DIR"

pflag=(); [[ $PROFILE != real ]] && pflag=(--profile "$PROFILE")
sets=(); for s in ${GDA_SET:-}; do sets+=(--set "$s"); done
ARGS=(--study "$GDA_STUDY" --arm "$ARM" --replicate "$REP" "${pflag[@]}" "${sets[@]}")
if [[ ${GDA_REPORT_TO:-none} != none ]]; then
  ARGS+=(--set "execution.tracking.report_to=$GDA_REPORT_TO")
  if [[ -z ${WANDB_MODE:-} ]]; then
    if curl -s --max-time 10 -o /dev/null https://api.wandb.ai; then export WANDB_MODE=online
    else export WANDB_MODE=offline; fi
  fi
  mkdir -p "$WANDB_DIR"
fi
ledger() { printf '%s\t%s\t%s\t%s\t%s\tsft-continue %s\n' "$(date -Is)" "$SLURM_JOB_ID" "$PROFILE" "$ARM" "$REP" "$*" >> "$GDA_LOG_DIR/ledger.tsv"; }

echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname): sft-continue $PROFILE $ARM rep$REP (resubmission ${GDA_RESUBMITS:-0})"
if git rev-parse --git-dir >/dev/null 2>&1; then
  echo "== code $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo ' + uncommitted changes')"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
ledger "started host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

child=0
on_exit() { rm -rf "$GDA_SCRATCH"; }
on_limit() {
  echo "== $(date -Is) wall-time limit near: stopping and resubmitting"
  if (( child )); then kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; fi
  local n=$(( ${GDA_RESUBMITS:-0} + 1 ))
  if (( n > GDA_MAX_RESUBMITS )); then ledger "timeout: NOT resubmitted"; exit 1; fi
  ledger "timeout: resubmitting ($n)"
  GDA_RESUBMITS=$n "$GDA_REPO/scripts/slurm/submit.sh" continue-again "$PROFILE" "$ARM" "$REP"
  exit 0
}
trap on_exit EXIT
trap on_limit USR1

step() {                      # run in the background so the USR1 trap fires promptly
  "$@" & child=$!
  wait "$child"; local rc=$?; child=0
  if (( rc )); then ledger "FAILED: $* (exit $rc)"; echo "== failed ($rc): $*"; fi
  return $rc
}

if [[ $PROFILE == smoke ]]; then
  step gda train "${ARGS[@]}" --stage sft || exit 1          # smoke-size 1+0 (own _SMOKE folder)
fi
step gda sft-continue "${ARGS[@]}" --to-epoch 2 || exit 1
step gda sft-continue "${ARGS[@]}" --to-epoch 3 || exit 1
gda sft-continue "${ARGS[@]}" --check
ledger "finished"
echo "== $(date -Is) done"
