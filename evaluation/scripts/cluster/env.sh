# Source this before anything else: at the top of every job and on the login node before
# submitting jobs. Run from evaluation/.
#
# On a SLURM cluster where the training package is set up, this reuses the TRAINING setup
# unchanged. It sources ../training/scripts/slurm/site.env (project root, SLURM account,
# partition, GPU type, caches) and activates the training venv ($GDA_VENV). Nothing to edit here.
_GDA_EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GDA_SITE_ENV="${GDA_SITE_ENV:-$_GDA_EVAL_DIR/../training/scripts/slurm/site.env}"
if [[ -f $GDA_SITE_ENV ]]; then
  source "$GDA_SITE_ENV" || { return 1 2>/dev/null || exit 1; }
  source "$GDA_VENV/bin/activate"
  export GOODREADS_PROJECT_ROOT="$GDA_PROJECT_ROOT"          # runs/, base_models/ are the training's
  # 32 GB free-tier quota: drop generated-review embeddings once a run is scored (texts stay).
  # Set GDA_EVAL_KEEP_EMBEDDINGS=true before sourcing if you have the space.
  export GDA_EVAL_KEEP_EMBEDDINGS="${GDA_EVAL_KEEP_EMBEDDINGS:-false}"
else
  # Other machines without the training repo: set these yourself.
  # source /path/to/venv/bin/activate
  export GOODREADS_PROJECT_ROOT="${GOODREADS_PROJECT_ROOT:-/path/to/project_root}"
  export HF_HOME="${HF_HOME:-$GOODREADS_PROJECT_ROOT/hf_home}"
fi

export GDA_EVAL_HOME="${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH="${GDA_EVAL_HOME}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # jobs never download; `prefetch` (login node) does
export TOKENIZERS_PARALLELISM=true VLLM_LOGGING_LEVEL=WARNING
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${GDA_EVAL_HOME}/logs"
