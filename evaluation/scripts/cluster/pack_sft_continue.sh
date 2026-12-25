#!/bin/bash
# Pack the SFT-only ablation's evaluation: ~/gda_sft_continue_eval_results_<date>.tar
# (tables, texts, markers; no embedding arrays, no in-progress chunks). Then from your laptop:
#   scp <you>@<login-host>:~/gda_sft_continue_eval_results_<date>.tar .
set -euo pipefail
source scripts/cluster/env.sh
OUT="$HOME/gda_sft_continue_eval_results_$(date +%Y%m%d_%H%M).tar"
cd "$GOODREADS_PROJECT_ROOT"
tar --exclude='_parts_*' --exclude='*/features/*.npy' --exclude='eval_results/sft_continue_full64_v1/_smoke' \
    -cf "$OUT" eval_results/sft_continue_full64_v1 sft_continue_v1/runs/*/sft_continue/*/continuation.json
sha256sum "$OUT" | tee "$OUT.sha256"
echo "$OUT: $(du -h "$OUT" | cut -f1)"
