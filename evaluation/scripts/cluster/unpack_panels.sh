#!/bin/bash
# Unpack the panel bundle made on Colab (`python -m gda_eval.cli panels bundle --out ...`), verify it.
#   bash scripts/cluster/unpack_panels.sh [path/to/eval_panels_bundle.tar]
# Default location: $GDA_PROJECT_ROOT/eval_panels_bundle.tar (where you scp'd it).
set -euo pipefail
source scripts/cluster/env.sh
TAR="${1:-$GOODREADS_PROJECT_ROOT/eval_panels_bundle.tar}"
[[ -f $TAR ]] || { echo "Missing $TAR. From your laptop: scp eval_panels_bundle.tar <you>@<login-host>:$GOODREADS_PROJECT_ROOT/"; exit 1; }
tar -xf "$TAR" -C "$GOODREADS_PROJECT_ROOT"
(cd "$GOODREADS_PROJECT_ROOT" && sha256sum -c --quiet EVAL_PANELS_SHA256SUMS) && echo "all panel checksums match"
python -m gda_eval.cli status | tail -n 12
echo "You can delete $TAR now (the panels are unpacked and verified)."
