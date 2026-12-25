#!/bin/bash
# One-time setup on the LOGIN node of a SLURM cluster: Python env, data, models, selections.
# Mostly downloads (single core, light CPU), so it follows the login-node rule.
# Safe to re-run: every step skips work that is already done and verified.
#   bash scripts/slurm/setup_env.sh            # all steps
#   bash scripts/slurm/setup_env.sh env        # one step: env | data | models | select | report
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/site.env"
source "$HERE/package.env"
cd "$GDA_REPO"
ONLY="${1:-all}"
want() { [[ $ONLY == all || $ONLY == "$1" ]]; }
step() { echo; echo "=== $* ==="; }
mkdir -p "$GDA_PROJECT_ROOT" "$GDA_LOG_DIR" "$HF_HOME" "$UV_CACHE_DIR" "$(dirname "$GDA_VENV")"

if want env; then
  step "env 1/3: uv (one binary in ~/.local/bin)"
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  fi
  uv --version

  step "env 2/3: Python 3.12 venv at $GDA_VENV (uv downloads a standalone CPython; no module needed)"
  [[ -x $GDA_VENV/bin/python ]] || uv venv --python 3.12 "$GDA_VENV"
  source "$GDA_VENV/bin/activate"
  # copy (not hardlink) from the cache so deleting the cache frees the space; 2 parallel installs
  UV_LINK_MODE=copy UV_CONCURRENT_INSTALLS=2 nice -n 10 uv pip install -r requirements/train.txt
  uv pip install --no-deps -e .
  rm -rf "$UV_CACHE_DIR"
  echo "installed versions (no imports on the login node):"
  uv pip list 2>/dev/null | grep -Ei '^(torch|transformers|trl|peft|accelerate|datasets|vllm|liger-kernel|pyarrow|huggingface-hub) '
  echo "venv: $(du -sh "$GDA_VENV" | cut -f1), $(find "$GDA_VENV" | wc -l) files (compare with your $HOME file quota)"

  step "env 3/3: code under git, so every change is recorded"
  if ! git rev-parse --git-dir >/dev/null 2>&1; then    # a clone of the repository is already under git
    git init -q && git add -A && git -c user.name="${USER}" -c user.email="${USER}@localhost" commit -qm "goodreads-da as delivered"
  fi
  git log --oneline -1
fi

source "$GDA_VENV/bin/activate"

if want data; then
  step "data: unpack and verify the panel bundle made by 'gda bundle' on Colab (~0.6 GB)"
  BUNDLE="$GDA_PROJECT_ROOT/gda_panel_bundle.tar"
  if [[ -f $GDA_PROJECT_ROOT/GDA_BUNDLE_SHA256SUMS ]] && (cd "$GDA_PROJECT_ROOT" && sha256sum -c --quiet GDA_BUNDLE_SHA256SUMS); then
    echo "panel files already in place and verified"
  elif [[ -f $BUNDLE ]]; then
    tar -xf "$BUNDLE" -C "$GDA_PROJECT_ROOT"
    (cd "$GDA_PROJECT_ROOT" && sha256sum -c --quiet GDA_BUNDLE_SHA256SUMS) && echo "all checksums match"
    rm -f "$BUNDLE"
  else
    echo "Missing $BUNDLE. From your laptop:"
    echo "  scp gda_panel_bundle.tar <you>@<cluster-login-host>:$GDA_PROJECT_ROOT/"
    exit 1
  fi
fi

if want models; then
  step "models: Qwen2.5-3B-Instruct + Qwen3-Embedding-0.6B at pinned revisions (~7.5 GB)"
  # compute nodes run offline; this is the one place that downloads
  gda prefetch --study "$GDA_STUDY" --set env.hf_offline=false
fi

if want select; then
  step "select: prove the port reproduces the saved seed-20260926 family, then build replicates 2..10"
  nice -n 10 gda select --study "$GDA_STUDY" --verify-legacy
  gda plan --study "$GDA_STUDY" | tail -1
fi

if want report || [[ $ONLY == all ]]; then
  step "storage"
  du -sh "$GDA_VENV" "$GDA_PROJECT_ROOT"/* 2>/dev/null || true
  df -h "$GDA_PROJECT_ROOT" "$HOME" 2>/dev/null || true
  echo
  echo "Setup done. Next: scripts/slurm/submit.sh smoke"
fi
