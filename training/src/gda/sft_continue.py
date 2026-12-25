"""SFT-only ablation: continue SFT from a run's committed 1+0 adapter, one epoch at a time.

    1+0  = <run>/sft/final_adapter                          (the existing study run; never modified)
    2+0  = <run>/sft_continue/epoch_2/final_adapter         (1+0 plus one more SFT epoch)
    3+0  = <run>/sft_continue/epoch_3/final_adapter         (2+0 plus one more SFT epoch)

What stays identical to the run's own 1+0 stage (so k+0 is paired with 1+0 and 1+k):
  * the run itself: same study, arm, replicate, run folder, science.json (checked, never rewritten);
  * the data: the same training view (for full64, all 64 reviews of the 3,000 training books),
    the same prompts, the same masked targets (gda.sft.build_sft_rows);
  * the recipe's SFT settings: lr 1e-5, linear decay, no warmup, 48 rows per optimizer step,
    AdamW (fused) with the same betas/eps/weight decay, grad-norm clip 1.0, LoRA dropout 0.05,
    length-grouped batches, the same LoRA (loaded, not re-initialised);
  * the data-order stream: the replayable sampler is seeded with the run's own sft_data_order
    seed and the epoch index this epoch would have had in a longer run (epoch 2 -> index 1,
    epoch 3 -> index 2), i.e. exactly the row order a 2- or 3-epoch SFT run would have used.

What is necessarily new (stated in continuation.json and the paper's appendix):
  * the optimizer state is fresh (the 1+0 run kept only the LoRA weights) and the learning rate
    restarts at 1e-5 and decays linearly to 0 over the added epoch, as the ESPOT stage also
    starts from the 1+0 adapter with a fresh optimizer and its own schedule;
  * the LoRA-dropout masks use a seed derived from (sft_dropout seed, epoch), see dropout_seed().
"""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from gda.config import RunContext, stable_hash, write_json_atomic
from gda.study import SEED_MOD

CONT_ROOT = "sft_continue"
SAMPLER_EPOCH_STRIDE = 1_000_003            # must equal gda.sft.replayable_length_grouped_sampler


# ------------------------------------------------------------------ pure helpers (no torch)
def continuation_dir(run_dir: Path, epoch: int) -> Path:
    return Path(run_dir) / CONT_ROOT / f"epoch_{int(epoch)}"


def init_adapter_path(run_dir: Path, epoch: int) -> Path:
    """Where epoch `epoch` starts from: 2 <- the study's 1+0 adapter, k >= 3 <- (k-1)+0."""
    epoch = int(epoch)
    if epoch < 2:
        raise ValueError("Continuation epochs start at 2 (epoch 1 is the study's own SFT stage).")
    if epoch == 2:
        return Path(run_dir) / "sft" / "final_adapter"
    return continuation_dir(run_dir, epoch - 1) / "final_adapter"


def sampler_epoch_index(epoch: int) -> int:
    """0-based epoch index of total SFT epoch `epoch` in a longer run (epoch 1 -> 0)."""
    return int(epoch) - 1


def sampler_generator_seed(data_order_seed: int, index: int) -> int:
    """The torch.Generator seed gda.sft's replayable sampler uses for epoch index `index`."""
    return (int(data_order_seed) + SAMPLER_EPOCH_STRIDE * int(index)) % (2**63 - 1)


def dropout_seed(sft_dropout_seed: int, epoch: int) -> int:
    """Independent 31-bit seed for the LoRA-dropout / Trainer RNG of continuation epoch `epoch`."""
    digest = hashlib.sha256(f"gda-sft-continue|sft_dropout={int(sft_dropout_seed)}|epoch={int(epoch)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % SEED_MOD


def expected_steps(n_rows: int, batch_rows: int) -> int:
    """Optimizer steps in one SFT epoch (Trainer: ceil over logical batches)."""
    return -(-int(n_rows) // int(batch_rows))


def init_step_problem(marker: dict, steps_per_epoch: int, *, real_run: bool = True) -> str | None:
    """The starting adapter must be the END of a complete one-epoch stage over this same view."""
    step, last = marker.get("global_step"), marker.get("max_steps")
    if last is not None and int(step) != int(last):
        return f"committed at step {step} of {last}: not a finished stage"
    if real_run and int(step) != int(steps_per_epoch):
        return (f"committed at step {step}, but one SFT epoch over this training view is {steps_per_epoch} "
                "steps: it was not trained on this data (or not for one full epoch)")
    return None


def resume_split(checkpoint: Path | None, logical_rows: int, micro: int, accum: int) -> tuple[int, int, str]:
    """Micro-batch split to use, so a resumed epoch keeps the split its checkpoint was made with.

    Transformers restores the micro-batch size from a checkpoint's trainer_state.json but takes
    gradient accumulation from the new arguments. If the job resumes on a GPU model that would pick
    another split (e.g. L40S 16x3 -> H200 48x1), the logical batch would silently change (16x1).
    Returns (micro, accum, note); the logical batch is always `logical_rows`.
    """
    if checkpoint is None:
        return micro, accum, ""
    state_path = Path(checkpoint) / "trainer_state.json"
    if not state_path.is_file():
        return micro, accum, ""
    saved = json.loads(state_path.read_text()).get("train_batch_size")
    if not saved or int(saved) == int(micro):
        return micro, accum, ""
    saved = int(saved)
    if logical_rows % saved:
        raise RuntimeError(f"{checkpoint} was made with micro-batch {saved}, which does not divide the logical batch "
                           f"{logical_rows}; delete this epoch's checkpoint-* folders to restart the epoch.")
    return saved, logical_rows // saved, (f"resuming with the checkpoint's split {saved}x{logical_rows // saved} "
                                          f"instead of this GPU's {micro}x{accum} (same logical batch {logical_rows})")


def adapter_problems(path: Path, recipe: dict, *, verify_hashes: bool = True) -> list[str]:
    """Why `path` is not a usable, committed LoRA adapter of this recipe ([] = fine). No torch."""
    from gda.records import ADAPTER_MARKER, adapter_complete, file_sha256
    path = Path(path)
    if not path.is_dir():
        return [f"{path} does not exist"]
    if not adapter_complete(path):
        return [f"{path} has no valid {ADAPTER_MARKER} (not committed, or files changed size)"]
    out = []
    marker = json.loads((path / ADAPTER_MARKER).read_text())
    if verify_hashes:
        for name, meta in marker.get("files", {}).items():
            if meta.get("sha256") and file_sha256(path / name) != meta["sha256"]:
                out.append(f"{path / name}: sha256 differs from the commit marker")
    cfg = json.loads((path / "adapter_config.json").read_text())
    lora = recipe["lora"]
    checks = {"r": int(lora["r"]), "lora_alpha": int(lora["alpha"]), "lora_dropout": float(lora["dropout"])}
    for key, want in checks.items():
        if cfg.get(key) != want:
            out.append(f"adapter_config {key}={cfg.get(key)!r}, recipe says {want!r}")
    if sorted(cfg.get("target_modules") or []) != sorted(lora["target_modules"]):
        out.append(f"adapter_config target_modules={cfg.get('target_modules')}, recipe says {lora['target_modules']}")
    return out


def adapter_digest(path: Path) -> str:
    """sha256 of the committed weights file, as recorded in the commit marker."""
    from gda.records import ADAPTER_MARKER
    files = json.loads((Path(path) / ADAPTER_MARKER).read_text())["files"]
    name = next(n for n in ("adapter_model.safetensors", "adapter_model.bin") if n in files)
    return files[name]["sha256"]


def check_run_identity(ctx: RunContext) -> list[str]:
    """The run folder must already belong to this exact run (science.json written by the study)."""
    path = ctx.run_dir / "science.json"
    if not path.is_file():
        return [f"{path} is missing: copy the whole 1+0 run folder (science.json, run_contract.json, "
                "sft/final_adapter, tokenizer/), not only the adapter"]
    old = json.loads(path.read_text())
    new = json.loads(json.dumps(ctx.science(), default=str))
    if stable_hash(old, 64) != stable_hash(new, 64):
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        return [f"{path} differs from this code's run definition in {diff}: wrong code/config version "
                "or wrong folder"]
    return []


@dataclass
class ContinuationStatus:
    epoch: int
    init: Path
    out: Path
    done: bool
    init_problems: list

    def line(self, run_name: str) -> str:
        state = "done" if self.done else ("ready" if not self.init_problems else "blocked")
        why = "" if self.done or not self.init_problems else f"  ({self.init_problems[0]})"
        return f"{run_name:52s} {self.epoch}+0 {state}{why}"


def status(ctx: RunContext, epoch: int, *, verify_hashes: bool = False) -> ContinuationStatus:
    from gda.records import adapter_complete
    out = continuation_dir(ctx.run_dir, epoch)
    init = init_adapter_path(ctx.run_dir, epoch)
    return ContinuationStatus(epoch, init, out, adapter_complete(out / "final_adapter"),
                              adapter_problems(init, ctx.recipe, verify_hashes=verify_hashes))


# ------------------------------------------------------------------------ data order wrapper
class EpochOffsetSamplerMixin:
    """Wrap gda.sft's replayable sampler so this process's epoch 0 is epoch index `offset`."""

    def __init__(self, inner, offset: int):
        self.inner, self.offset = inner, int(offset)
        self.inner.epoch = self.offset

    def set_epoch(self, epoch):
        self.inner.epoch = self.offset + int(epoch)

    def __iter__(self):
        return iter(self.inner)

    def __len__(self):
        return len(self.inner)


def _offset_sampler(lengths, batch_size: int, seed: int, offset: int):
    from torch.utils.data import Sampler
    from gda.sft import replayable_length_grouped_sampler

    class EpochOffsetSampler(EpochOffsetSamplerMixin, Sampler):
        pass

    return EpochOffsetSampler(replayable_length_grouped_sampler(lengths, batch_size, seed), offset)


def _continuation_trainer_class():
    from transformers import Trainer

    class ContinuationSFTTrainer(Trainer):
        def __init__(self, *args, data_order_seed: int, epoch_offset: int, **kwargs):
            self._gda_seed, self._gda_offset = int(data_order_seed), int(epoch_offset)
            super().__init__(*args, **kwargs)

        def _get_train_sampler(self, train_dataset=None):
            ds = self.train_dataset if train_dataset is None else train_dataset
            lengths = list(ds[self.args.length_column_name])
            logical = self.args.train_batch_size * self.args.gradient_accumulation_steps
            return _offset_sampler(lengths, logical, self._gda_seed, self._gda_offset)

    return ContinuationSFTTrainer


# ------------------------------------------------------------------------------ preparation
@dataclass
class ContPrep:
    ctx: RunContext
    schema: object
    view: object
    tokenizer: object
    policy_path: Path
    book_prompt: dict
    plan: object


def prepare_continuation(ctx: RunContext, *, allow_unsupported_gpu: bool = False) -> ContPrep:
    """Like gda.pipeline.prepare, but read-only on the run folder: the 1+0 run's records
    (science.json, execution.json, run_contract.json) are checked, never rewritten."""
    from gda.data import load_panel
    from gda.gpu import plan_execution
    from gda.models import load_tokenizer, resolve_model
    from gda.pipeline import build_training_view
    from gda.prompts import render_book_prompt, schema

    problems = check_run_identity(ctx)
    if problems:
        raise RuntimeError("; ".join(problems))
    rs = schema(ctx.recipe["format"]["rating_mode"])
    print(f"[sft-continue] run {ctx.run_name}\n[sft-continue] run folder {ctx.run_dir}")
    panel = load_panel(ctx, True)
    view = build_training_view(ctx, panel, rs)
    print(f"[sft-continue] view {view.arm}: {len(view.records)} training records, "
          f"{int(view.records['trace_observed'].sum())} with text; selection {view.selection.get('source')}")
    policy_path = resolve_model(ctx, ctx.recipe["model"]["id"], ctx.recipe["model"]["revision"])
    tok = load_tokenizer(policy_path)
    book_prompt = {str(i): render_book_prompt(tok, gp, rs)
                   for i, gp in zip(panel.prompts["item_key"], panel.prompts["generation_prompt"])}
    lengths = [len(x) for x in tok(list(book_prompt.values()), add_special_tokens=False)["input_ids"]]
    if max(lengths) > int(ctx.recipe["format"]["prompt_max_tokens"]):
        raise RuntimeError(f"A prompt has {max(lengths)} tokens > prompt_max_tokens; nothing is truncated.")
    plan = plan_execution(ctx, allow_unsupported=allow_unsupported_gpu)
    print(f"[sft-continue] GPU {plan.gpu_name} {plan.memory_gib} GiB -> SFT {plan.sft_micro}x{plan.sft_accum}, "
          f"Liger {plan.liger_sft}")
    return ContPrep(ctx, rs, view, tok, policy_path, book_prompt, plan)


# ----------------------------------------------------------------------------------- stage
def run_continuation(prep: ContPrep, epoch: int) -> Path:
    """Train total SFT epoch `epoch` (2 or 3, ...) from the previous epoch's committed adapter."""
    import pandas as pd
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import TrainingArguments

    from gda.callbacks import ProgressCallback
    from gda.models import load_policy_base
    from gda.records import adapter_complete, commit_adapter, runtime_fingerprint, save_lora
    from gda.sft import MaskedSFTCollator, build_sft_rows, latest_checkpoint, seed_everything, sft_runtime

    ctx, plan, tok, rs = prep.ctx, prep.plan, prep.tokenizer, prep.schema
    out_dir = continuation_dir(ctx.run_dir, epoch)
    final = out_dir / "final_adapter"
    if adapter_complete(final):
        print(f"[sft-continue] {epoch}+0 already committed: {final}")
        return final
    init = init_adapter_path(ctx.run_dir, epoch)
    problems = adapter_problems(init, ctx.recipe)
    if problems:
        raise RuntimeError(f"Cannot start {epoch}+0 from {init}: " + "; ".join(problems))
    init_sha = adapter_digest(init)

    r, seeds, ex = ctx.recipe, ctx.seeds, ctx.execution
    s = r["sft"]
    tracking_cfg = ex.get("tracking") or {}
    max_steps = int(((ex.get("limits") or {}).get("max_steps") or {}).get("sft") or -1)
    if max_steps > 0:
        print(f"[sft-continue] TEST PROFILE: stopping after {max_steps} optimizer steps")
    cap = int(r["format"]["review_text_max_tokens"]) + int(r["format"]["json_overhead_tokens"])
    prompt_ids = {item: ids for item, ids in zip(
        prep.book_prompt, tok(list(prep.book_prompt.values()), add_special_tokens=False)["input_ids"])}
    rows = build_sft_rows(prep.view.records, prompt_ids,
                          lambda texts: tok(texts, add_special_tokens=False)["input_ids"],
                          rs, tok.eos_token_id, int(s["max_length"]), cap)
    dataset = Dataset.from_dict(rows)
    steps = expected_steps(len(dataset), int(s["batch_rows"]))

    # The 1+0 adapter must come from an SFT stage over exactly these rows (same step count).
    from gda.records import ADAPTER_MARKER
    init_marker = json.loads((init / ADAPTER_MARKER).read_text())
    problem = init_step_problem(init_marker, steps, real_run=max_steps <= 0)
    if problem:
        raise RuntimeError(f"{init}: {problem}")

    order_index = sampler_epoch_index(epoch)
    drop_seed = dropout_seed(seeds["sft_dropout"], epoch)
    resume = latest_checkpoint(out_dir)
    micro, accum, split_note = resume_split(resume, int(s["batch_rows"]), plan.sft_micro, plan.sft_accum)
    if split_note:
        print(f"[sft-continue] {split_note}")
    import datetime as _dt
    segment = {"started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "gpu": plan.gpu_name,
               "memory_gib": plan.memory_gib, "micro": micro, "accum": accum,
               "resumed_from": str(resume) if resume else None, "note": split_note}
    old_path = out_dir / "continuation.json"
    segments = (json.loads(old_path.read_text()).get("segments", []) if old_path.is_file() else []) + [segment]
    record = {
        "what": f"{epoch}+0: SFT epoch {epoch} continued from the committed {epoch - 1}+0 adapter",
        "run_name": ctx.run_name, "arm": ctx.run.arm, "replicate": ctx.run.replicate, "profile": ctx.profile,
        "total_sft_epochs": epoch,
        "init_adapter": str(init), "init_adapter_sha256": init_sha,
        "init_adapter_global_step": init_marker.get("global_step"),
        "rows": len(dataset), "complete_rows": int(sum(rows["trace_observed"])), "steps_this_epoch": steps,
        "seeds": {"sft_data_order": int(seeds["sft_data_order"]), "sampler_epoch_index": order_index,
                  "sampler_generator_seed": sampler_generator_seed(seeds["sft_data_order"], order_index),
                  "trainer_and_dropout_seed": drop_seed, "derived_from_sft_dropout": int(seeds["sft_dropout"])},
        "optimizer": "fresh " + s["optimizer"], "lr_schedule": f"{s['lr_schedule']} from {s['learning_rate']} "
                     f"to 0 over this epoch, warmup_ratio {s['warmup_ratio']}",
        "recipe_sft": s, "lora": r["lora"], "plan": plan.to_dict(), "overrides": ctx.overrides,
        "segments": segments,
    }
    try:
        record["runtime"] = runtime_fingerprint()
    except Exception as exc:                       # never block training on a fingerprint
        record["runtime"] = {"error": repr(exc)}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(record, out_dir / "continuation.json")
    print(f"[sft-continue] {epoch}+0 from {init} (sha256 {init_sha[:12]}); {len(dataset)} rows, {steps} steps; "
          f"data order = epoch index {order_index} of seed {seeds['sft_data_order']}; micro {micro} "
          f"x accum {accum} on {plan.gpu_name}")

    tok.padding_side = "right"
    with sft_runtime():
        seed_everything(drop_seed)
        base = load_policy_base(prep.policy_path, r["model"]["dtype"])
        model = PeftModel.from_pretrained(base, str(init), is_trainable=True)
        model.enable_input_require_grads()
        model.print_trainable_parameters()
        ck = ex["checkpointing"]
        args = TrainingArguments(
            output_dir=str(out_dir), run_name=f"{ctx.run_name}-sft{epoch}",
            num_train_epochs=1.0, learning_rate=float(s["learning_rate"]),
            per_device_train_batch_size=micro, gradient_accumulation_steps=accum,
            lr_scheduler_type=s["lr_schedule"], warmup_ratio=float(s["warmup_ratio"]),
            optim=s["optimizer"], adam_beta1=float(s["adam_beta1"]), adam_beta2=float(s["adam_beta2"]),
            adam_epsilon=float(s["adam_epsilon"]), weight_decay=float(s["weight_decay"]),
            max_grad_norm=float(s["max_grad_norm"]),
            bf16=r["model"]["dtype"] == "bfloat16", fp16=r["model"]["dtype"] == "float16", tf32=plan.tf32,
            gradient_checkpointing=plan.sft_gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if plan.sft_gradient_checkpointing else None,
            group_by_length=bool(s["group_by_length"]), length_column_name="sequence_length",
            dataloader_num_workers=plan.dataloader_workers, dataloader_pin_memory=True,
            dataloader_persistent_workers=plan.dataloader_workers > 0,
            logging_steps=int(ck["logging_steps"]), logging_first_step=True,
            save_strategy="steps", save_steps=int(ck["rolling_every_steps"]), save_total_limit=int(ck["keep_last"]),
            report_to=tracking_cfg.get("report_to", "none"), remove_unused_columns=False,
            max_steps=max_steps, seed=drop_seed, data_seed=int(seeds["sft_data_order"]),
            use_liger_kernel=plan.liger_sft,
            liger_kernel_config=dict(ex["memory_savers"]["liger_kernel_config"]) if plan.liger_sft else None,
        )
        stage = f"sft{epoch}"
        trainer = _continuation_trainer_class()(
            model=model, args=args, train_dataset=dataset,
            data_collator=MaskedSFTCollator(tok.pad_token_id), processing_class=tok,
            callbacks=[ProgressCallback(stage, ctx.run_dir / "progress", tracking_cfg.get("progress_every_steps", 10),
                                        {"run": ctx.run_name, "arm": ctx.run.arm, "replicate": ctx.run.replicate,
                                         "profile": ctx.profile, "plan": f"{micro}x{accum}",
                                         "gpu": plan.gpu_name})],
            data_order_seed=int(seeds["sft_data_order"]), epoch_offset=order_index,
        )
        if resume:
            print(f"[sft-continue] resuming from {resume}")
        from gda import tracking
        tracking.start(ctx, stage, plan)
        try:
            output = trainer.train(resume_from_checkpoint=resume)
        finally:
            tracking.finish()
        trainer.save_state()
        final.mkdir(parents=True, exist_ok=True)
        save_lora(trainer.model, final)
        commit_adapter(final, "sft_continue", "final", trainer.state.global_step,
                       {"total_sft_epochs": epoch, "max_steps": trainer.state.max_steps,
                        "init_adapter": str(init), "init_adapter_sha256": init_sha})
        pd.DataFrame(trainer.state.log_history).to_csv(out_dir / f"logs_sft{epoch}.csv", index=False)
        print(f"[sft-continue] {epoch}+0 done: {output.metrics}")
        del trainer, model, base
    gc.collect()
    torch.cuda.empty_cache()
    if max_steps <= 0:                             # finished: drop this epoch's rolling checkpoints only
        for ck_dir in sorted(out_dir.glob("checkpoint-*")):
            if ck_dir.is_dir() and ck_dir.parent == out_dir:
                shutil.rmtree(ck_dir)
    return final
