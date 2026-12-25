"""Masked SFT on the training view (ported from 02 Sections 5-7)."""
from __future__ import annotations

import contextlib
import gc
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from gda.prompts import RatingSchema, full_target, rating_only_target_prefix


def seed_everything(seed: int) -> None:
    import torch
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


# ---------------------------------------------------------------- features
def build_sft_rows(records: pd.DataFrame, prompt_ids: dict, tokenize, rs: RatingSchema, eos_id: int,
                   max_length: int, completion_cap: int, batch: int = 2048) -> dict:
    """Prompt tokens are masked (-100). Complete rows end in EOS; rating-only rows stop after the opening quote.

    ``tokenize(list[str]) -> list[list[int]]`` without special tokens. Pure apart from the tokenizer.
    """
    src = records.sort_values(["item_key", "canonical_row_idx"]).reset_index(drop=True)
    out = {"input_ids": [], "labels": [], "sequence_length": [], "trace_observed": [], "item_key": []}
    for start in range(0, len(src), batch):
        rows = list(src.iloc[start:start + batch].itertuples(index=False))
        targets = [full_target(rs, r.rating, r.review_text) if bool(r.trace_observed)
                   else rating_only_target_prefix(rs, r.rating) for r in rows]
        for row, target_ids in zip(rows, tokenize(targets)):
            target_ids = [int(t) for t in target_ids]
            if bool(row.trace_observed):
                if len(target_ids) > completion_cap:
                    raise RuntimeError(f"Human JSON completion of {len(target_ids)} tokens exceeds the "
                                       f"{completion_cap}-token container (book {row.item_key}).")
                target_ids.append(int(eos_id))
            prefix = [int(t) for t in prompt_ids[str(row.item_key)]]
            seq = prefix + target_ids
            if len(seq) > max_length:
                raise RuntimeError(f"Sequence of {len(seq)} tokens exceeds sft.max_length={max_length}; nothing is truncated.")
            out["input_ids"].append(seq)
            out["labels"].append([-100] * len(prefix) + target_ids)
            out["sequence_length"].append(len(seq))
            out["trace_observed"].append(bool(row.trace_observed))
            out["item_key"].append(str(row.item_key))
    return out


class MaskedSFTCollator:
    def __init__(self, pad_token_id: int, multiple: int = 8):
        self.pad, self.multiple = int(pad_token_id), int(multiple)

    def __call__(self, features):
        import torch
        longest = max(len(f["input_ids"]) for f in features)
        longest = int(math.ceil(longest / self.multiple) * self.multiple)
        ids, mask, labels = [], [], []
        for f in features:
            n, pad = len(f["input_ids"]), longest - len(f["input_ids"])
            ids.append(list(f["input_ids"]) + [self.pad] * pad)
            mask.append([1] * n + [0] * pad)
            labels.append(list(f["labels"]) + [-100] * pad)
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}


# ----------------------------------------------------------------- sampler
_SAMPLER_CLASS = None


def replayable_length_grouped_sampler(lengths, batch_size: int, seed: int):
    """Transformers' length grouping over the LOGICAL batch, with its own seed stream.

    Each epoch's order is a pure function of (seed, epoch), so a resumed process
    replays the same order regardless of micro-batch size.
    """
    global _SAMPLER_CLASS
    if _SAMPLER_CLASS is None:
        import torch
        from torch.utils.data import Sampler
        from transformers.trainer_pt_utils import get_length_grouped_indices

        class ReplayableLengthGroupedSampler(Sampler):
            def __init__(self, lengths, batch_size, seed):
                self.lengths, self.batch_size, self.seed, self.epoch = list(lengths), int(batch_size), int(seed), 0

            def set_epoch(self, epoch):
                epoch = int(epoch)
                if epoch == 0 and self.epoch > 0:   # Accelerate re-sends 0 after Trainer set the resumed epoch
                    return
                self.epoch = epoch

            def __iter__(self):
                generator = torch.Generator()
                generator.manual_seed((self.seed + 1_000_003 * self.epoch) % (2**63 - 1))
                return iter(get_length_grouped_indices(self.lengths, self.batch_size, generator=generator))

            def __len__(self):
                return len(self.lengths)

        _SAMPLER_CLASS = ReplayableLengthGroupedSampler
    return _SAMPLER_CLASS(lengths, batch_size, seed)


def _seeded_trainer_class():
    from transformers import Trainer

    class SeededSFTTrainer(Trainer):
        def __init__(self, *args, data_order_seed: int, **kwargs):
            self._gda_data_order_seed = int(data_order_seed)
            super().__init__(*args, **kwargs)

        def _get_train_sampler(self, train_dataset=None):
            ds = self.train_dataset if train_dataset is None else train_dataset
            lengths = list(ds[self.args.length_column_name])
            logical = self.args.train_batch_size * self.args.gradient_accumulation_steps
            return replayable_length_grouped_sampler(lengths, logical, self._gda_data_order_seed)

    return SeededSFTTrainer


@contextlib.contextmanager
def sft_runtime():
    """Allow non-deterministic SFT kernels and undo Liger's global Qwen2 patches afterwards."""
    import torch
    from transformers.models.qwen2 import modeling_qwen2
    symbols = ("apply_rotary_pos_emb", "Qwen2RMSNorm", "Qwen2MLP")
    original = {name: getattr(modeling_qwen2, name) for name in symbols}
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        yield
    finally:
        for name, value in original.items():
            setattr(modeling_qwen2, name, value)
        torch.use_deterministic_algorithms(deterministic)


def latest_checkpoint(stage_dir: Path):
    found = sorted((int(p.name.split("-")[1]), p) for p in Path(stage_dir).glob("checkpoint-*")
                   if p.is_dir() and p.name.split("-")[1].isdigit() and (p / "trainer_state.json").is_file())
    return str(found[-1][1]) if found else None


# ------------------------------------------------------------------- stage
def run_sft(prep) -> Path:
    import torch
    from datasets import Dataset
    from peft import get_peft_model
    from transformers import TrainingArguments

    from gda.callbacks import MilestoneAdapterCallback, ProgressCallback
    from gda.models import load_policy_base, lora_config
    from gda.records import adapter_complete, commit_adapter, save_lora

    ctx, plan, tok, rs = prep.ctx, prep.plan, prep.tokenizer, prep.schema
    sft_dir = ctx.run_dir / "sft"
    final = sft_dir / "final_adapter"
    if adapter_complete(final):
        print(f"[sft] final adapter already committed: {final}")
        return final
    r, seeds, ex = ctx.recipe, ctx.seeds, ctx.execution
    tracking = ex.get("tracking") or {}
    max_steps = int(((ex.get("limits") or {}).get("max_steps") or {}).get("sft") or -1)
    if max_steps > 0:
        print(f"[sft] TEST PROFILE: stopping after {max_steps} optimizer steps")
    cap = int(r["format"]["review_text_max_tokens"]) + int(r["format"]["json_overhead_tokens"])
    prompt_ids = {item: ids for item, ids in zip(
        prep.book_prompt, tok(list(prep.book_prompt.values()), add_special_tokens=False)["input_ids"])}
    rows = build_sft_rows(prep.view.records, prompt_ids,
                          lambda texts: tok(texts, add_special_tokens=False)["input_ids"],
                          rs, tok.eos_token_id, int(r["sft"]["max_length"]), cap)
    dataset = Dataset.from_dict(rows)
    print(f"[sft] {len(dataset)} rows ({sum(rows['trace_observed'])} complete), "
          f"longest {max(rows['sequence_length'])} tokens; micro {plan.sft_micro} x accum {plan.sft_accum}")

    tok.padding_side = "right"
    with sft_runtime():
        seed_everything(seeds["lora_init"])
        model = get_peft_model(load_policy_base(prep.policy_path, r["model"]["dtype"]), lora_config(r))
        model.enable_input_require_grads()
        model.print_trainable_parameters()
        s = r["sft"]
        ck = ex["checkpointing"]
        args = TrainingArguments(
            output_dir=str(sft_dir), run_name=f"{ctx.run_name}-sft",
            num_train_epochs=float(s["epochs"]), learning_rate=float(s["learning_rate"]),
            per_device_train_batch_size=plan.sft_micro, gradient_accumulation_steps=plan.sft_accum,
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
            report_to=tracking.get("report_to", "none"), remove_unused_columns=False,
            max_steps=max_steps,
            seed=int(seeds["sft_dropout"]), data_seed=int(seeds["sft_data_order"]),
            use_liger_kernel=plan.liger_sft,
            liger_kernel_config=dict(ex["memory_savers"]["liger_kernel_config"]) if plan.liger_sft else None,
        )
        trainer = _seeded_trainer_class()(
            model=model, args=args, train_dataset=dataset,
            data_collator=MaskedSFTCollator(tok.pad_token_id), processing_class=tok,
            callbacks=[MilestoneAdapterCallback("sft", float(s["epochs"]), float(s["milestone_every_epochs"]),
                                                ctx.run_dir / "permanent_epoch_adapters"),
                       ProgressCallback("sft", ctx.run_dir / "progress", tracking.get("progress_every_steps", 10),
                                        {"run": ctx.run_name, "arm": ctx.run.arm, "replicate": ctx.run.replicate,
                                         "profile": ctx.profile, "plan": f"{plan.sft_micro}x{plan.sft_accum}",
                                         "gpu": plan.gpu_name})],
            data_order_seed=int(seeds["sft_data_order"]),
        )
        if ex.get("memory_preflight", True):
            from gda import preflight
            preflight.run_sft(trainer, plan, max(rows["sequence_length"]), tok.eos_token_id)
        resume = latest_checkpoint(sft_dir)
        if resume:
            print(f"[sft] resuming from {resume}")
        from gda import tracking
        tracking.start(ctx, "sft", plan)
        try:
            output = trainer.train(resume_from_checkpoint=resume)
        finally:
            tracking.finish()
        trainer.save_state()
        final.mkdir(parents=True, exist_ok=True)
        save_lora(trainer.model, final)              # LoRA weights only; tokenizer is in <run>/tokenizer/
        commit_adapter(final, "sft", "final", trainer.state.global_step, {"max_steps": trainer.state.max_steps})
        pd.DataFrame(trainer.state.log_history).to_csv(ctx.run_dir / "logs_sft.csv", index=False)
        print(f"[sft] done: {output.metrics}")
        del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return final
