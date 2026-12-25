"""Choose how the fixed logical batches are split on the GPU that is actually present.

The recipe fixes logical sizes (SFT rows per step, GRPO completions per step and
per rollout). This module only picks micro-batch, accumulation and the vLLM
memory share. ``choose_plan`` is pure (testable without a GPU).
"""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass


@dataclass
class ExecutionPlan:
    gpu_name: str
    memory_gib: float
    compute_capability: tuple
    bf16: bool
    sft_micro: int
    sft_accum: int
    grpo_micro: int
    grpo_accum: int
    grpo_steps_per_rollout: int
    vllm_gpu_memory_utilization: float
    liger_sft: bool
    sft_gradient_checkpointing: bool
    grpo_gradient_checkpointing: bool
    deterministic_grpo: bool
    tf32: bool
    dataloader_workers: int
    speed: str = "standard"        # "standard" (default tiers) or "fast" (opt-in tiers for big/new GPUs)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["compute_capability"] = list(self.compute_capability)
        return d


def largest_divisor_at_most(n: int, cap: int) -> int:
    return max(d for d in range(1, n + 1) if n % d == 0 and d <= max(1, cap))


def choose_plan(*, gpu_name: str, memory_gib: float, capability: tuple, bf16: bool,
                recipe: dict, execution: dict, dataloader_workers: int = 2,
                liger_available: bool = True, allow_unsupported: bool = False) -> ExecutionPlan:
    req = execution["requirements"]
    problems = []
    if req.get("bf16") == "required" and not bf16:
        problems.append(f"{gpu_name} has no bf16 support (compute capability {capability[0]}.{capability[1]} < 8.0)")
    if memory_gib < float(req["min_gpu_memory_gb"]):
        problems.append(f"{gpu_name} has {memory_gib:.1f} GiB; the floor is {req['min_gpu_memory_gb']} GiB")
    if problems and not allow_unsupported:
        raise RuntimeError("Unsupported GPU for this recipe: " + "; ".join(problems) +
                           ". Use an L4/A10/A100/H100-class card (bf16, >= 22 GiB).")

    pb = execution["physical_batch"]
    speed = str(pb.get("speed", "standard"))
    if speed not in ("standard", "fast"):
        raise ValueError(f"execution.physical_batch.speed must be standard or fast, got {speed!r}")
    tiers = pb["fast_tiers"] if speed == "fast" else pb["tiers"]
    tier = next((t for t in tiers if memory_gib >= float(t["min_gb"])), tiers[-1])
    sft_rows = int(recipe["sft"]["batch_rows"])
    g = recipe["grpo"]
    per_step = int(g["completions_per_step"])
    rollout = int(g["books_per_rollout"]) * int(g["num_generations"])
    if rollout % per_step:
        raise ValueError(f"A rollout ({rollout} completions) must split into whole optimizer steps of {per_step}.")
    sft_guess = tier["sft_micro_rows"] if pb["sft_micro_rows"] == "auto" else int(pb["sft_micro_rows"])
    grpo_guess = tier["grpo_micro_completions"] if pb["grpo_micro_completions"] == "auto" else int(pb["grpo_micro_completions"])
    sft_micro = largest_divisor_at_most(sft_rows, int(sft_guess))
    grpo_micro = largest_divisor_at_most(per_step, int(grpo_guess))

    vmem = execution["vllm"]["memory"]
    if vmem != "auto":
        util = float(vmem)
    elif tier.get("vllm_target_gib"):        # big GPUs: a fixed amount, not a 30% floor (42 GiB on an H200)
        util = min(0.60, float(tier["vllm_target_gib"]) / memory_gib)
    else:
        util = min(0.60, max(0.30, float(execution["vllm"]["auto_target_gib"]) / memory_gib))
    default_ckpt = bool(execution["memory_savers"]["gradient_checkpointing"])
    ckpt = tier.get("gradient_checkpointing", {}) or {}
    liger_cfg = execution["memory_savers"]["liger_sft"]
    liger = liger_available if liger_cfg == "auto" else bool(liger_cfg)
    return ExecutionPlan(
        gpu_name=gpu_name, memory_gib=round(memory_gib, 1), compute_capability=tuple(capability), bf16=bf16,
        sft_micro=sft_micro, sft_accum=sft_rows // sft_micro,
        grpo_micro=grpo_micro, grpo_accum=per_step // grpo_micro,
        grpo_steps_per_rollout=rollout // per_step,
        vllm_gpu_memory_utilization=round(util, 3), liger_sft=liger,
        sft_gradient_checkpointing=bool(ckpt.get("sft", default_ckpt)),
        grpo_gradient_checkpointing=bool(ckpt.get("grpo", default_ckpt)),
        deterministic_grpo=bool(execution["precision"]["deterministic_grpo_kernels"]),
        tf32=bool(execution["precision"]["tf32"]), dataloader_workers=int(dataloader_workers), speed=speed,
    )


def plan_execution(ctx, allow_unsupported: bool = False) -> ExecutionPlan:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Training needs one bf16 GPU with >= 22 GiB.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU per run (CUDA_VISIBLE_DEVICES).")
    props = torch.cuda.get_device_properties(0)
    return choose_plan(
        gpu_name=props.name, memory_gib=props.total_memory / 2**30, capability=(props.major, props.minor),
        bf16=bool(torch.cuda.is_bf16_supported()), recipe=ctx.recipe, execution=ctx.execution,
        dataloader_workers=int(ctx.env.get("dataloader_workers", 2)),
        liger_available=importlib.util.find_spec("liger_kernel") is not None,
        allow_unsupported=allow_unsupported,
    )
