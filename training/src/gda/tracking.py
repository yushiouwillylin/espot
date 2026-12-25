"""Optional Weights & Biases tracking (execution.tracking.report_to: wandb).

The trainers' own W&B callback logs loss, reward, reward_std, completion length, grad norm and
learning rate. This module opens the W&B run first, so that:
  * the run carries the full science config (recipe, seeds, arm, replicate) and the GPU plan;
  * SFT and GRPO of one training run share a W&B group; arm/replicate/profile are tags;
  * a job resubmitted at the 12 h limit continues the SAME W&B run (fixed run id, resume="allow"),
    when compute nodes are online. In offline mode each job part is its own W&B run in the group,
    because offline parts are uploaded separately later (scripts/slurm/wandb_sync.sh).
Nothing here touches training math; with report_to: none it is a no-op.
"""
from __future__ import annotations

import hashlib
import os
import sys


def enabled(ctx) -> bool:
    report_to = (ctx.execution.get("tracking") or {}).get("report_to", "none")
    targets = report_to if isinstance(report_to, (list, tuple)) else [report_to]
    return "wandb" in targets


def run_id(run_name: str, stage: str, segment: int | None = None) -> str:
    base = hashlib.sha256(f"{run_name}|{stage}".encode()).hexdigest()[:20]
    return base if segment is None else f"{base}-p{segment}"


def init_kwargs(ctx, stage: str, plan=None) -> dict:
    offline = os.environ.get("WANDB_MODE", "").lower() in ("offline", "dryrun")
    segment = int(os.environ.get("GDA_RESUBMITS", "0") or 0) if offline else None
    r = ctx.run
    tags = [r.arm, f"rep{r.replicate:02d}", r.condition, stage, ctx.profile or "real"]
    if plan is not None:
        tags.append(str(plan.gpu_name).replace("NVIDIA ", ""))
    return {
        "project": os.environ.get("WANDB_PROJECT") or "goodreads-da",
        "entity": os.environ.get("WANDB_ENTITY") or None,
        "id": run_id(ctx.run_name, stage, segment),
        "resume": "allow",
        "name": f"{ctx.run_name}-{stage}" + (f"-part{segment}" if segment else ""),
        "group": ctx.run_name,
        "job_type": stage,
        "tags": tags,
        "dir": os.environ.get("WANDB_DIR") or str(ctx.paths.scratch),
        "config": {"science": ctx.science(), "plan": plan.to_dict() if plan is not None else None,
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "resubmission": os.environ.get("GDA_RESUBMITS")},
    }


def start(ctx, stage: str, plan=None):
    """Open the W&B run for this stage (before trainer.train). Returns the run or None."""
    if not enabled(ctx):
        return None
    import wandb
    os.environ.setdefault("WANDB_LOG_MODEL", "false")      # never upload adapters/checkpoints
    kwargs = init_kwargs(ctx, stage, plan)
    os.makedirs(kwargs["dir"], exist_ok=True)
    run = wandb.init(**kwargs)
    print(f"[{stage}] W&B run {kwargs['name']} (id {kwargs['id']}, mode {os.environ.get('WANDB_MODE') or 'online'})")
    return run


def finish() -> None:
    """Close the stage's run so the next stage (same process on Colab) starts its own."""
    wandb = sys.modules.get("wandb")
    if wandb is not None and getattr(wandb, "run", None) is not None:
        wandb.finish()
