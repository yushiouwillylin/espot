"""Memory preflight: one forward + backward pass at the worst-case batch shape, before training.

Why: the batch split (micro-batch size, gradient checkpointing) is chosen from GPU memory tiers,
which are educated guesses. GRPO batches vary in length, so a split that is slightly too big can
run for hours and then hit out-of-memory on one long batch. Probing the longest possible shape
first turns that into a failure in the first minute, with a clear message.

The probe never changes training: random-number state is saved and restored around it, gradients
are cleared, and the optimizer does not exist yet. Turn it off with execution.memory_preflight: false.
"""
from __future__ import annotations


def sft_shape(plan, max_sequence_length: int) -> tuple[int, int]:
    """(rows, tokens) of the worst SFT micro-batch: every row as long as the longest example."""
    return int(plan.sft_micro), int(max_sequence_length)


def grpo_shape(plan, max_prompt_tokens: int, max_completion_tokens: int) -> tuple[int, int, int]:
    """(completions, prompt tokens, completion tokens) of the worst GRPO micro-batch."""
    return int(plan.grpo_micro), int(max_prompt_tokens), int(max_completion_tokens)


def advice(stage: str, plan) -> str:
    key = "sft_micro_rows" if stage == "sft" else "grpo_micro_completions"
    micro = plan.sft_micro if stage == "sft" else plan.grpo_micro
    lines = [f"Lower the micro-batch for this GPU: GDA_SET=\"execution.physical_batch.{key}={max(1, micro // 2)}\""]
    if getattr(plan, "speed", "standard") != "standard":
        lines.append("or go back to the default split with GDA_SPEED=standard")
    return " ".join(lines) + " (in site.env, before the run's first checkpoint). Neither changes the math."


def _report(stage: str, shape, torch) -> None:
    peak = torch.cuda.max_memory_allocated() / 2**30
    free, total = torch.cuda.mem_get_info()
    print(f"[{stage}] memory preflight passed at worst-case shape {shape}: peak allocated {peak:.1f} GiB, "
          f"{free / 2**30:.1f} of {total / 2**30:.1f} GiB free afterwards")


def _clear(model, torch) -> None:
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def run_sft(trainer, plan, max_sequence_length: int, token_id: int) -> None:
    import torch
    rows, length = sft_shape(plan, max_sequence_length)
    model = trainer.model
    was_training = model.training
    if plan.sft_gradient_checkpointing:   # the HF Trainer only switches it on inside train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.reset_peak_memory_stats()
    device = next(p for p in model.parameters() if p.requires_grad).device
    try:
        with torch.random.fork_rng(devices=[device]):
            model.train()
            ids = torch.full((rows, length), int(token_id), dtype=torch.long, device=device)
            labels = ids.clone()
            labels[:, : length // 2] = -100                   # prompt part masked, as in real rows
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
            loss.backward()
            del ids, labels, loss
    except torch.cuda.OutOfMemoryError as exc:
        _clear(model, torch)
        raise RuntimeError(f"[sft] memory preflight: out of memory at {rows} rows x {length} tokens "
                           f"(micro {plan.sft_micro} x accum {plan.sft_accum}). " + advice("sft", plan)) from exc
    finally:
        model.train(was_training)
    _report("sft", (rows, length), torch)
    _clear(model, torch)


def run_grpo(trainer, plan, max_prompt_tokens: int, max_completion_tokens: int, token_id: int) -> None:
    """Uses TRL's own per-token log-prob function, so the probe follows the real memory path
    (logits for completion tokens, temperature scaling, log-softmax, entropy)."""
    import torch
    n, prompt, completion = grpo_shape(plan, max_prompt_tokens, max_completion_tokens)
    model = trainer.model
    was_training = model.training
    torch.cuda.reset_peak_memory_stats()
    device = next(p for p in model.parameters() if p.requires_grad).device
    try:
        with torch.random.fork_rng(devices=[device]):
            model.train()
            ids = torch.full((n, prompt + completion), int(token_id), dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            logps, _ = trainer._get_per_token_logps_and_entropies(model, ids, mask, completion, compute_entropy=True)
            (-logps.mean()).backward()
            del ids, mask, logps
    except torch.cuda.OutOfMemoryError as exc:
        _clear(model, torch)
        raise RuntimeError(f"[grpo] memory preflight: out of memory at {n} completions x ({prompt} prompt + "
                           f"{completion} completion) tokens (micro {plan.grpo_micro} x accum {plan.grpo_accum}, "
                           f"vLLM share {plan.vllm_gpu_memory_utilization}). " + advice("grpo", plan)) from exc
    finally:
        model.train(was_training)
    _report("grpo", (n, prompt + completion), torch)
    _clear(model, torch)
