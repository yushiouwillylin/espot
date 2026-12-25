#!/bin/bash
# One run (PROFILE ARM REPLICATE) on one GPU. Submitted by submit.sh, which sets the #SBATCH
# options (account, GPU type, time) from site.env; do not sbatch this file directly.
#
# Wall time: SLURM sends USR1 15 min before the 12 h limit (--signal=B:USR1@900). We stop training
# (the newest rolling checkpoint is at most ~100 steps old), resubmit the same run and exit; the next
# job resumes from that checkpoint. Re-running a finished stage is a no-op, so this is always safe.
set -uo pipefail
PROFILE=$1 ARM=$2 REP=$3
REPO_DIR="$GDA_REPO"                  # the folder submit.sh ran from; an old site.env must not move it
source "$REPO_DIR/scripts/slurm/site.env"
source "$REPO_DIR/scripts/slurm/package.env"
source "$GDA_VENV/bin/activate"
cd "$GDA_REPO"
export GDA_SCRATCH="/tmp/$USER/gda_$SLURM_JOB_ID"
mkdir -p "$GDA_SCRATCH"

pflag=(); [[ $PROFILE != real ]] && pflag=(--profile "$PROFILE")
sets=(); for s in ${GDA_SET:-}; do sets+=(--set "$s"); done
[[ ${GDA_SPEED:-standard} != standard ]] && sets+=(--set "execution.physical_batch.speed=$GDA_SPEED")
GDA_ARGS=(--study "$GDA_STUDY" --arm "$ARM" --replicate "$REP" "${pflag[@]}" "${sets[@]}")
if [[ ${GDA_REPORT_TO:-none} != none ]]; then
  GDA_ARGS+=(--set "execution.tracking.report_to=$GDA_REPORT_TO")
  if [[ -z ${WANDB_MODE:-} ]]; then      # compute nodes may have no internet: test, then choose
    if curl -s --max-time 10 -o /dev/null https://api.wandb.ai; then export WANDB_MODE=online
    else export WANDB_MODE=offline; fi
  fi
  mkdir -p "$WANDB_DIR"
fi
ledger() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$PROFILE" "$ARM" "$REP" "$*" >> "$GDA_LOG_DIR/ledger.tsv"; }

echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname): $PROFILE $ARM rep$REP (resubmission ${GDA_RESUBMITS:-0})"
echo "== study $GDA_STUDY, code folder $GDA_REPO, speed ${GDA_SPEED:-standard}"
if git rev-parse --git-dir >/dev/null 2>&1; then
  echo "== code $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo ' + uncommitted changes')"
else
  echo "== code: not a git repo"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[[ ${GDA_REPORT_TO:-none} != none ]] && echo "== tracking: $GDA_REPORT_TO, W&B mode ${WANDB_MODE:-online}, project $WANDB_PROJECT"
ledger "started host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

child=0
on_exit() { rm -rf "$GDA_SCRATCH"; }
on_limit() {
  echo "== $(date -Is) wall-time limit near: stopping training and resubmitting"
  if (( child )); then kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; fi
  local n=$(( ${GDA_RESUBMITS:-0} + 1 ))
  if (( n > GDA_MAX_RESUBMITS )); then
    ledger "timeout: NOT resubmitted (reached GDA_MAX_RESUBMITS=$GDA_MAX_RESUBMITS)"; exit 1
  fi
  ledger "timeout: resubmitting ($n)"
  GDA_RESUBMITS=$n "$GDA_REPO/scripts/slurm/submit.sh" again "$PROFILE" "$ARM" "$REP"
  exit 0
}
trap on_exit EXIT
trap on_limit USR1

stage() {                     # run one stage in the background so the USR1 trap fires promptly
  gda train "${GDA_ARGS[@]}" --stage "$1" & child=$!
  wait "$child"; local rc=$?; child=0
  if (( rc )); then ledger "FAILED in $1 (exit $rc)"; echo "== $1 failed with exit $rc"; fi
  return $rc
}

if [[ $PROFILE == pilot ]]; then
  # SFT, then GRPO killed just after its step-40 checkpoint and restarted: proves resume works.
  stage sft || exit 1
  RUN_DIR=$(gda where "${GDA_ARGS[@]}")
  gda train "${GDA_ARGS[@]}" --stage grpo & child=$!
  step=0
  while kill -0 "$child" 2>/dev/null; do
    step=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['step'])" \
             "$RUN_DIR/progress/grpo_latest.json" 2>/dev/null || echo 0)
    if (( step >= 44 )) && [[ -d $RUN_DIR/grpo/checkpoint-40 ]]; then
      echo "== resume test: killing GRPO at step $step"; kill -TERM "$child"; break
    fi
    sleep 5
  done
  wait "$child" 2>/dev/null; child=0
  if (( step < 44 )); then ledger "FAILED: GRPO stopped before step 44"; echo "== GRPO died before the resume test"; exit 1; fi
  stage grpo > >(tee "$GDA_SCRATCH/grpo_resume.log") 2>&1 || exit 1
  sleep 1                                     # let tee flush
  if grep -Eq "resuming from .*checkpoint-[0-9]+" "$GDA_SCRATCH/grpo_resume.log"; then
    echo "== RESUME TEST PASSED ($(grep -Eo 'checkpoint-[0-9]+' "$GDA_SCRATCH/grpo_resume.log" | head -1) -> finished)"
    ledger "pilot resume test passed"
  else
    echo "== RESUME TEST FAILED: GRPO did not resume from a checkpoint"; ledger "FAILED: pilot resume test"; exit 1
  fi
  gda progress "${GDA_ARGS[@]}" --history 3 --project
else
  stage sft || exit 1
  stage grpo || exit 1
fi

gda status "${GDA_ARGS[@]}"
if [[ $PROFILE == real ]]; then
  gda clean "${GDA_ARGS[@]}" --yes          # drop rolling checkpoints; adapters and logs stay
fi
ledger "finished"
echo "== $(date -Is) done"
