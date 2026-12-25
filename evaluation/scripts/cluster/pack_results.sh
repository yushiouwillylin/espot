#!/bin/bash
# Pack evaluation results for copying off the cluster (same pattern as the training's results tar).
#   bash scripts/cluster/pack_results.sh            -> ~/gda_eval_results_<date>.tar
# Includes every table, text and marker; excludes generation chunks in progress, the smoke
# outputs and (unless FULL=1) embedding arrays. Then from your laptop:
#   scp <you>@<login-host>:~/gda_eval_results_<date>.tar .
set -euo pipefail
source scripts/cluster/env.sh
OUT="$HOME/gda_eval_results_$(date +%Y%m%d_%H%M).tar"
EXCL=(--exclude='_parts_*' --exclude='eval_results/rlda_replicates_v1/_smoke' --exclude='eval_panels/rlda_v1/_smoke')
[[ ${FULL:-0} == 1 ]] || EXCL+=(--exclude='*/features/*.npy')
cd "$GOODREADS_PROJECT_ROOT"
tar "${EXCL[@]}" -cf "$OUT" eval_results/rlda_replicates_v1 eval_panels/rlda_v1
echo "$OUT: $(du -h "$OUT" | cut -f1)"
