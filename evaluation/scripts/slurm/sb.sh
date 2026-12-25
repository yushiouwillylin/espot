#!/bin/bash
# Submit an eval job with the training's SLURM settings (account, partition, GPU type from site.env).
#   bash scripts/slurm/sb.sh gpu [sbatch options] scripts/slurm/<job>.sbatch [args]
#   bash scripts/slurm/sb.sh cpu [sbatch options] scripts/slurm/collect.sbatch
# GPU jobs use GDA_GPU_TYPE, the one GPU model of the study; ANY_GPU=1 allows any GPU (smoke only).
set -euo pipefail
source scripts/cluster/env.sh
kind="${1:?gpu|cpu}"; shift
flags=()
[[ -n ${GDA_ACCOUNT:-} ]] && flags+=(--account="$GDA_ACCOUNT")
[[ -n ${GDA_PARTITION:-} ]] && flags+=(--partition="$GDA_PARTITION")
if [[ $kind == gpu ]]; then
  if [[ -z ${GDA_GPU_TYPE:-} && ${ANY_GPU:-0} != 1 ]]; then
    echo "GDA_GPU_TYPE is empty in site.env. Evaluation uses one GPU model for every job;"
    echo "set it (normally the training's type), or ANY_GPU=1 for the smoke test only."; exit 1
  fi
  flags+=(--gres="gpu:${GDA_GPU_TYPE:+$GDA_GPU_TYPE:}1")
fi
sbatch "${flags[@]}" "$@"
