#!/bin/bash
# Submit jobs on a SLURM cluster (run on the login node).
#   scripts/slurm/submit.sh smoke              # 8 books, toy sizes: plumbing (arm $GDA_TEST_ARM, package.env)
#   scripts/slurm/submit.sh pilot              # real sizes, capped steps, resume-after-kill test (~1-2 h)
#   scripts/slurm/submit.sh run ARM REP        # one real run
#   scripts/slurm/submit.sh study [REPS]       # all arms of replicates REPS: "1", "1-3", "4,7" (default all)
#   scripts/slurm/submit.sh continue [REPS]    # epoch ablation: 2+0 then 3+0 from each full64 replicate's 1+0
#   scripts/slurm/submit.sh continue-smoke     # the same on a smoke-size 1+0 (minutes): plumbing only
# Runs that are finished, queued or running are skipped. Each job resubmits itself at the 12 h limit.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/site.env"
source "$HERE/package.env"
source "$GDA_VENV/bin/activate"
mkdir -p "$GDA_LOG_DIR"

if [[ ${GDA_REPORT_TO:-none} == wandb ]]; then     # fail here, not hours later on a GPU node
  if [[ -z ${WANDB_API_KEY:-} ]] && ! grep -qs "api.wandb.ai" "$HOME/.netrc"; then
    echo "W&B tracking is on (GDA_REPORT_TO=wandb) but this account is not logged in."
    echo "Run once:  wandb login     (or set GDA_REPORT_TO=none in site.env to submit without W&B)"
    exit 1
  fi
  if [[ -z ${WANDB_ENTITY:-} ]]; then
    echo "Set WANDB_ENTITY (your W&B username) in site.env so runs go to your private project."
    exit 1
  fi
fi

flags=(--account="$GDA_ACCOUNT" --cpus-per-task="$GDA_CPUS" --mem="$GDA_MEM" --time="$GDA_TIME"
       --signal=B:USR1@900 --output="$GDA_LOG_DIR/%x_%j.out" --gres="gpu:${GDA_GPU_TYPE:+$GDA_GPU_TYPE:}1")
[[ -n ${GDA_PARTITION:-} ]] && flags+=(--partition="$GDA_PARTITION")

job_name() { echo "gda-$1-$2-r$3"; }            # profile arm replicate

STUDY_ARMS=""
other_gpu_types() {   # GPU types already used by real runs of replicate $1 in THIS study (other than ours)
  [[ -f $GDA_LOG_DIR/ledger.tsv ]] || return 0
  [[ -n $STUDY_ARMS ]] || STUDY_ARMS=" $(gda plan --study "$GDA_STUDY" | awk '$2 ~ /^rep[0-9]+$/ {print $1}' | sort -u | tr '\n' ' ')"
  awk -F'\t' -v rep="$1" -v arms="$STUDY_ARMS" -v cur="gpu=${GDA_GPU_TYPE:-any}" '
    $3 == "real" && $5 == rep && $6 == "submitted" && index(arms, " " $4 " ") {
      n = split($7, f, " "); for (i = 1; i <= n; i++) if (f[i] ~ /^gpu=/ && f[i] != cur) print substr(f[i], 5) }
  ' "$GDA_LOG_DIR/ledger.tsv" | sort -u | tr '\n' ' '
}

submit() {                                       # profile arm replicate [resubmission]
  local name; name="$(job_name "$1" "$2" "$3")"
  if [[ -z ${4:-} ]] && squeue -u "$USER" -h -o %j | grep -qx "$name"; then
    echo "skip $name: already queued or running"; return 0
  fi
  if [[ $1 == real && -z ${4:-} && -z ${GDA_ALLOW_GPU_MIX:-} ]]; then
    local others; others="$(other_gpu_types "$3")"
    if [[ -n ${others// /} ]]; then
      echo "skip $name: replicate $3 already has runs on GPU type(s) ${others% } (now: ${GDA_GPU_TYPE:-any})."
      echo "     Keep every budget of a replicate on one GPU type (submit it with GDA_GPU_TYPE=${others%% *})."
      return 0
    fi
  fi
  local pflag=(); [[ $1 != real ]] && pflag=(--profile "$1")
  if gda status --study "$GDA_STUDY" --arm "$2" --replicate "$3" "${pflag[@]}" | grep -q "grpo=done"; then
    echo "skip $name: finished"; return 0
  fi
  local id
  id=$(sbatch --parsable "${flags[@]}" --job-name="$name" \
         --export=ALL,GDA_RESUBMITS="${GDA_RESUBMITS:-0}" "$HERE/job.sbatch" "$1" "$2" "$3")
  printf '%s\t%s\t%s\t%s\t%s\tsubmitted\tresubmission=%s gpu=%s\n' "$(date -Is)" "$id" "$1" "$2" "$3" \
    "${GDA_RESUBMITS:-0}" "${GDA_GPU_TYPE:-any}" >> "$GDA_LOG_DIR/ledger.tsv"
  echo "submitted $name as job $id"
}

submit_cont() {                                  # profile arm replicate [resubmission]: sft_continue.sbatch
  local name="gda-cont-$1-$2-r$3"
  if [[ -z ${4:-} ]] && squeue -u "$USER" -h -o %j | grep -qx "$name"; then
    echo "skip $name: already queued or running"; return 0
  fi
  local id
  id=$(sbatch --parsable "${flags[@]}" --job-name="$name" \
         --export=ALL,GDA_RESUBMITS="${GDA_RESUBMITS:-0}" "$HERE/sft_continue.sbatch" "$1" "$2" "$3")
  printf '%s\t%s\t%s\t%s\t%s\tsubmitted\tsft-continue resubmission=%s gpu=%s\n' "$(date -Is)" "$id" "$1" "$2" "$3" \
    "${GDA_RESUBMITS:-0}" "${GDA_GPU_TYPE:-any}" >> "$GDA_LOG_DIR/ledger.tsv"
  echo "submitted $name as job $id"
}

in_range() {                                     # rep spec -> 0 if rep is selected
  local rep=$1 spec=$2 part
  [[ $spec == all ]] && return 0
  IFS=, read -ra parts <<< "$spec"
  for part in "${parts[@]}"; do
    if [[ $part == *-* ]]; then (( rep >= ${part%-*} && rep <= ${part#*-} )) && return 0
    else (( rep == part )) && return 0; fi
  done
  return 1
}

case "${1:-}" in
  smoke) submit smoke "${GDA_TEST_ARM:-complete4}" 1 ;;
  pilot) submit pilot "${GDA_TEST_ARM:-complete4}" 1 ;;
  run)   submit real "${2:?arm}" "${3:?replicate}" ;;
  again) submit "${2:?profile}" "${3:?arm}" "${4:?replicate}" resubmission ;;   # job.sbatch, at the time limit
  continue)
    spec="${2:-all}"
    for rep in $(seq 1 10); do in_range "$rep" "$spec" && submit_cont real full64 "$rep"; done ;;
  continue-smoke) submit_cont smoke full64 1 ;;
  continue-again) submit_cont "${2:?profile}" "${3:?arm}" "${4:?replicate}" resubmission ;;
  study)
    if [[ -z ${GDA_GPU_TYPE:-} ]]; then
      echo "Set GDA_GPU_TYPE first (site.env, or for one command: GDA_GPU_TYPE=<type> $0 study <reps>)."
      echo "Every budget of a replicate runs on one GPU type; different replicates may use different types."
      exit 1
    fi
    spec="${2:-all}"
    gda plan --study "$GDA_STUDY" | awk '$2 ~ /^rep[0-9]+$/ {print $1, substr($2, 4) + 0}' |
      while read -r arm rep; do
        in_range "$rep" "$spec" && submit real "$arm" "$rep" < /dev/null
      done ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
