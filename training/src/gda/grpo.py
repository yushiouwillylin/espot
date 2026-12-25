"""Joint-output GRPO with TRL 0.21 and colocated vLLM (ported from 02 Sections 6, 9-12).

Kept from the notebooks: out-of-place LoRA -> vLLM weight sync (no lossy bf16
merge/unmerge), replayable book sampler, per-request vLLM seeds, RNG isolation
around vLLM, rollout-boundary checkpoints.
Changed: seeds are keyed by the logical rollout (gda.seeding), so any
micro-batch / accumulation split draws the same rollouts.

Note (TRL 0.21, grpo_trainer.py:1281): each 64-completion rollout is SHUFFLED
with the global torch RNG before it is cut into optimizer steps, so a step's 16
completions come from the rollout's 4 books. Advantages are computed per book
BEFORE the shuffle. The global RNG is seeded from the grpo_step_shuffle stream.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from gda.seeding import SCHEMA, call_seed, rollout_request_seeds


@contextlib.contextmanager
def preserve_process_rng(seed: int):
    """Make vLLM's incidental RNG use deterministic without advancing the trainer's RNG."""
    import torch
    python_state = random.getstate()
    numpy_state = copy.deepcopy(np.random.get_state())
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def seeded_generate(raw_generate, prompts, sampling_params, *, rollout_seed, rollout_index, group_size,
                    expected_count, sink=None, **kwargs):
    from vllm import SamplingParams
    if isinstance(prompts, (str, dict)) or not isinstance(prompts, Sequence):
        raise TypeError("TRL 0.21 must pass one ordered prompt list to colocated vLLM.")
    prompts = list(prompts)
    if len(prompts) != int(expected_count):
        raise RuntimeError(f"Unexpected rollout size {len(prompts)} (expected {expected_count}).")
    if not isinstance(sampling_params, SamplingParams):
        raise TypeError("Expected one vLLM SamplingParams template.")
    if int(sampling_params.n) != 1 or sampling_params.seed is not None:
        raise RuntimeError("TRL must request one unseeded output per repeated prompt.")
    seeds = rollout_request_seeds(prompts, rollout_seed, rollout_index, group_size)
    request_params = []
    for seed in seeds:
        params = sampling_params.clone()
        params.seed = seed
        params.__dict__.pop("sampling_type", None)   # cached_property that depends on seed
        request_params.append(params)
    with preserve_process_rng(call_seed(rollout_seed, rollout_index)):
        outputs = raw_generate(prompts, sampling_params=request_params, **kwargs)
    if len(outputs) != len(prompts) or any(len(o.outputs) != 1 for o in outputs):
        raise RuntimeError("vLLM returned an unexpected number of completions.")
    if sink is not None:
        sink({"rollout_index": int(rollout_index), "requests": len(seeds), "first_seed": seeds[0]})
    return outputs


def vanilla_lora_merged_weight_for_vllm(module, base_weight, adapter_name):
    """Return base + delta for vLLM without ever modifying the policy's frozen base tensor."""
    import torch
    from peft.tuners.lora.layer import LoraLayer
    with torch.no_grad():
        if not isinstance(module, LoraLayer):
            raise TypeError("Expected a PEFT LoraLayer.")
        if module.merged or module.disable_adapters:
            raise RuntimeError("The vLLM sync requires an active, unmerged LoRA layer.")
        if list(module.active_adapters) != [adapter_name]:
            raise RuntimeError("The vLLM sync supports exactly one active adapter.")
        if adapter_name in getattr(module, "lora_variant", {}):
            raise RuntimeError("DoRA and other LoRA variants are outside this sync.")
        if bool(getattr(module, "lora_bias", {}).get(adapter_name, False)):
            raise RuntimeError("LoRA bias is outside this sync.")
        delta = module.get_delta_weight(adapter_name)
        if delta.shape != base_weight.shape or delta.device != base_weight.device:
            raise RuntimeError("The LoRA delta does not match its base weight.")
        before = int(base_weight._version)
        merged = base_weight.detach().clone(memory_format=torch.preserve_format)
        merged.add_(delta)   # identical dtype promotion/rounding to PEFT's own merge
        if int(base_weight._version) != before:
            raise RuntimeError("Building the vLLM weight mutated the policy base tensor.")
        return merged


_SAMPLER_CLASS = None


def replayable_repeat_sampler(data_source, mini_repeat_count, batch_size=1, repeat_count=1, shuffle=True, seed=0):
    """TRL 0.21 RepeatSampler order, made stateless across epoch restarts (ported verbatim)."""
    global _SAMPLER_CLASS
    if _SAMPLER_CLASS is None:
        import torch
        from torch.utils.data import Sampler

        class ReplayableRepeatSampler(Sampler):
            def __init__(self, data_source, mini_repeat_count, batch_size, repeat_count, shuffle, seed):
                self.data_source, self.num_samples = data_source, len(data_source)
                self.mini_repeat_count, self.batch_size = int(mini_repeat_count), int(batch_size)
                self.repeat_count, self.shuffle, self.seed, self.epoch = int(repeat_count), bool(shuffle), int(seed), 0

            def set_epoch(self, epoch):
                epoch = int(epoch)
                if epoch == 0 and self.epoch > 0:   # Accelerate 1.10 re-sends 0 after a resumed epoch
                    return
                if epoch < self.epoch:
                    raise RuntimeError(f"Sampler epoch rewind {self.epoch}->{epoch}")
                self.epoch = epoch

            def __iter__(self):
                if self.shuffle:
                    generator = torch.Generator().manual_seed(self.seed)
                    for _ in range(self.epoch + 1):   # replay epoch+1 draws, as stock TRL would have made
                        indexes = torch.randperm(self.num_samples, generator=generator).tolist()
                else:
                    indexes = list(range(self.num_samples))
                for start in range(0, len(indexes), self.batch_size):
                    chunk = indexes[start:start + self.batch_size]
                    if len(chunk) != self.batch_size:
                        continue
                    for _ in range(self.repeat_count):
                        for index in chunk:
                            for _ in range(self.mini_repeat_count):
                                yield index

            def __len__(self):
                return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count

        _SAMPLER_CLASS = ReplayableRepeatSampler
    return _SAMPLER_CLASS(data_source, mini_repeat_count, batch_size, repeat_count, shuffle, seed)


def _trainer_class():
    import torch
    from peft import PeftModel
    from peft.tuners.lora.layer import LoraLayer
    from trl import GRPOTrainer

    class SeededGRPOTrainer(GRPOTrainer):
        def __init__(self, *args, rollout_seed: int, book_order_seed: int, policy_dtype, **kwargs):
            self._gda_rollout_seed = int(rollout_seed)
            self._gda_book_order_seed = int(book_order_seed)
            self._gda_policy_dtype = policy_dtype
            self._gda_last_rollout = None
            super().__init__(*args, **kwargs)

        def _record_rollout(self, info):
            self._gda_last_rollout = info

        def _get_train_sampler(self, dataset=None):
            dataset = self.train_dataset if dataset is None else dataset
            return replayable_repeat_sampler(
                dataset, mini_repeat_count=self.num_generations,
                batch_size=self.args.generation_batch_size // self.num_generations,
                repeat_count=self.num_iterations * self.args.steps_per_generation,
                shuffle=self.shuffle_dataset, seed=self._gda_book_order_seed)

        def _generate_and_score_completions(self, inputs):
            if not self.use_vllm or not self.model.training:
                return super()._generate_and_score_completions(inputs)
            every = int(self.args.steps_per_generation) * int(self.num_iterations)
            if self._step % every:
                raise RuntimeError(f"vLLM generation off a rollout boundary (micro-step {self._step}, every {every}).")
            rollout_index = self._step // every
            llm = self.llm
            sentinel = object()
            prior = vars(llm).get("generate", sentinel)
            raw = llm.generate

            def wrapped(prompts, sampling_params=None, **kw):
                return seeded_generate(raw, prompts, sampling_params, rollout_seed=self._gda_rollout_seed,
                                       rollout_index=rollout_index, group_size=self.num_generations,
                                       expected_count=int(self.args.generation_batch_size),
                                       sink=self._record_rollout, **kw)

            llm.generate = wrapped
            try:
                return super()._generate_and_score_completions(inputs)
            finally:
                if prior is sentinel:
                    delattr(llm, "generate")
                else:
                    llm.generate = prior

        def _move_model_to_vllm(self):
            """Sync a vanilla LoRA policy without TRL's lossy bf16 merge/unmerge (ported from 02)."""
            if self.vllm_mode != "colocate" or self.is_fsdp_enabled or self.accelerator.state.deepspeed_plugin:
                raise RuntimeError("This sync requires single-process colocated vLLM without FSDP/DeepSpeed.")
            model = self.model
            if not isinstance(model, PeftModel):
                raise RuntimeError("Expected a PEFT policy.")
            adapter_name = list(model.active_adapters)[0]
            peft_config = model.peft_config[adapter_name]
            targets = set(peft_config.target_modules or [])
            if peft_config.bias != "none" or peft_config.modules_to_save:
                raise RuntimeError("LoRA bias / modules_to_save are outside this sync.")
            lora_by_weight_id, names = {}, {}
            for module_name, module in model.named_modules():
                if not isinstance(module, LoraLayer):
                    continue
                if module_name.rsplit(".", 1)[-1] not in targets:
                    raise RuntimeError(f"Unexpected LoRA target {module_name}")
                base = module.get_base_layer()
                if (not isinstance(base, torch.nn.Linear) or base.weight.requires_grad
                        or base.weight.device.type != "cuda" or base.weight.dtype != self._gda_policy_dtype):
                    raise RuntimeError("Expected a frozen CUDA Linear base in the policy dtype.")
                lora_by_weight_id[id(base.weight)] = module
                names[id(base.weight)] = module_name
            expected = int(model.config.num_hidden_layers) * len(targets)
            if len(lora_by_weight_id) != expected:
                raise RuntimeError(f"Expected {expected} LoRA targets, found {len(lora_by_weight_id)}.")
            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            loaded, seen = set(), set()
            with torch.no_grad():
                for raw_name, parameter in model.named_parameters():
                    name = raw_name.removeprefix("base_model.model.").replace(".base_layer", "")
                    if model.prefix in name or "original_module" in name:
                        continue
                    name = self._fix_param_name_to_vllm(name, extra_prefixes=["modules_to_save.default."])
                    if name in seen:
                        raise RuntimeError(f"Duplicate vLLM weight name {name}")
                    seen.add(name)
                    layer = lora_by_weight_id.get(id(parameter))
                    if layer is None:
                        llm_model.load_weights([(name, parameter.data)])
                        continue
                    merged = vanilla_lora_merged_weight_for_vllm(layer, parameter, adapter_name)
                    llm_model.load_weights([(name, merged)])
                    loaded.add(id(parameter))
                    del merged
            if loaded != set(lora_by_weight_id):
                missing = [names[k] for k in set(lora_by_weight_id) - loaded]
                raise RuntimeError(f"Not every LoRA target reached vLLM: {missing[:5]}")
            self.llm.reset_prefix_cache()

    return SeededGRPOTrainer


def run_grpo(prep) -> Path:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from trl import GRPOConfig

    from gda.callbacks import MilestoneAdapterCallback, ProgressCallback, RolloutCursorCallback
    from gda.models import load_policy_base
    from gda.records import adapter_complete, commit_adapter, save_lora
    from gda.reward import JointReward, RewardEncoder
    from gda.schedule import aligned_save_steps
    from gda.sft import latest_checkpoint, seed_everything

    ctx, plan, tok, view = prep.ctx, prep.plan, prep.tokenizer, prep.view
    grpo_dir = ctx.run_dir / "grpo"
    final = grpo_dir / "final_adapter"
    if adapter_complete(final):
        print(f"[grpo] final adapter already committed: {final}")
        return final
    sft_final = ctx.run_dir / "sft" / "final_adapter"
    if not adapter_complete(sft_final):
        raise FileNotFoundError(f"GRPO starts from this run's committed SFT adapter; missing {sft_final}.")
    r, g, seeds, ex = ctx.recipe, ctx.recipe["grpo"], ctx.seeds, ctx.execution
    G, per_step = int(g["num_generations"]), int(g["completions_per_step"])
    rollout = int(g["books_per_rollout"]) * G
    if len(view.items) % int(g["books_per_rollout"]):
        raise ValueError(f"{len(view.items)} books do not split into rollouts of {g['books_per_rollout']}.")
    steps_per_rollout = rollout // per_step
    tracking = ex.get("tracking") or {}
    max_steps = int(((ex.get("limits") or {}).get("max_steps") or {}).get("grpo") or -1)
    if max_steps > 0:
        if max_steps % steps_per_rollout:
            raise ValueError(f"limits.max_steps.grpo={max_steps} must be a multiple of {steps_per_rollout} (one rollout).")
        print(f"[grpo] TEST PROFILE: stopping after {max_steps} optimizer steps")
    save_steps = aligned_save_steps(ex["checkpointing"]["rolling_every_steps"], steps_per_rollout)
    policy_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[r["model"]["dtype"]]
    torch.use_deterministic_algorithms(bool(plan.deterministic_grpo))

    enc_cfg = r["reward"]["encoder"]
    encoder = RewardEncoder(prep.reward_model_path, dim=int(enc_cfg["dim"]), max_tokens=int(enc_cfg["max_tokens"]),
                            dtype_name=enc_cfg["dtype"], batch_size=int(ex["reward_encoder"]["batch"]))
    human = np.load(prep.panel.embeddings_path, mmap_mode="r")

    def human_vectors(item, key):
        rows = view.text_rows_by_cell.get((item, key))
        return None if rows is None else np.asarray(human[rows], dtype=np.float32)

    def review_lengths(texts):
        return [len(ids) for ids in tok(list(texts), add_special_tokens=False)["input_ids"]]

    from gda.data import panel_reference
    ref_probs, ref_rows = panel_reference(prep.panel.reviews, view.items, prep.schema)

    def reference_vectors(item, key):
        rows = ref_rows.get((item, key))
        return None if rows is None else np.asarray(human[rows], dtype=np.float32)

    reward = JointReward(schema=prep.schema, rating_probs=view.rating_probs, text_rows_by_cell=view.text_rows_by_cell,
                         reference_rating_probs=ref_probs, reference_vectors=reference_vectors,
                         embed=encoder, human_vectors=human_vectors, review_token_lengths=review_lengths,
                         reward_cfg=r["reward"], num_generations=G,
                         max_review_tokens=int(r["format"]["review_text_max_tokens"]),
                         log_path=grpo_dir / "reward_summary.jsonl")
    dataset = Dataset.from_dict({"item_key": list(view.items), "prompt": [prep.book_prompt[i] for i in view.items]})

    tok.padding_side = "left"
    base = load_policy_base(prep.policy_path, r["model"]["dtype"])
    model = PeftModel.from_pretrained(base, str(sft_final), is_trainable=True)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    ck, samp = ex["checkpointing"], g["sampling"]
    args = GRPOConfig(
        output_dir=str(grpo_dir), run_name=f"{ctx.run_name}-grpo",
        num_train_epochs=float(g["epochs"]), learning_rate=float(g["learning_rate"]),
        lr_scheduler_type=g["lr_schedule"], warmup_ratio=float(g["warmup_ratio"]),
        optim=g["optimizer"], adam_beta1=float(g["adam_beta1"]), adam_beta2=float(g["adam_beta2"]),
        adam_epsilon=float(g["adam_epsilon"]), weight_decay=float(g["weight_decay"]),
        max_grad_norm=float(g["max_grad_norm"]),
        per_device_train_batch_size=plan.grpo_micro, gradient_accumulation_steps=plan.grpo_accum,
        generation_batch_size=rollout, num_generations=G, num_iterations=int(g["num_iterations"]),
        beta=float(g["beta"]), epsilon=float(g["epsilon"]),
        importance_sampling_level=g["importance_sampling_level"], scale_rewards=bool(g["scale_rewards"]),
        loss_type=g["loss_type"], mask_truncated_completions=bool(g["mask_truncated_completions"]),
        disable_dropout=bool(g["disable_dropout"]), shuffle_dataset=bool(g["shuffle_books"]),
        temperature=float(samp["temperature"]), top_p=float(samp["top_p"]), top_k=samp["top_k"],
        min_p=samp["min_p"], repetition_penalty=float(samp["repetition_penalty"]),
        max_prompt_length=int(r["format"]["prompt_max_tokens"]),
        max_completion_length=int(r["format"]["review_text_max_tokens"]) + int(r["format"]["json_overhead_tokens"]),
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=plan.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=1, vllm_model_impl="vllm",
        bf16=r["model"]["dtype"] == "bfloat16", fp16=r["model"]["dtype"] == "float16", tf32=plan.tf32,
        gradient_checkpointing=plan.grpo_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if plan.grpo_gradient_checkpointing else None,
        dataloader_num_workers=0, logging_steps=int(ck["logging_steps"]), logging_first_step=True,
        save_strategy="steps", save_steps=save_steps, save_total_limit=int(ck["keep_last"]),
        report_to=tracking.get("report_to", "none"), remove_unused_columns=False,
        max_steps=max_steps,
        seed=int(seeds["grpo_step_shuffle"]), data_seed=int(seeds["grpo_book_order"]),
    )
    if int(args.steps_per_generation) != rollout // plan.grpo_micro:
        raise RuntimeError(f"TRL resolved steps_per_generation={args.steps_per_generation}; expected {rollout // plan.grpo_micro}.")
    cursor = RolloutCursorCallback()
    trainer = _trainer_class()(
        model=model, args=args, train_dataset=dataset, reward_funcs=reward, processing_class=tok,
        callbacks=[MilestoneAdapterCallback("grpo", float(g["epochs"]), float(g["milestone_every_epochs"]),
                                            ctx.run_dir / "permanent_epoch_adapters", boundary=steps_per_rollout),
                   cursor,
                   ProgressCallback("grpo", ctx.run_dir / "progress", tracking.get("progress_every_steps", 10),
                                    {"run": ctx.run_name, "arm": ctx.run.arm, "replicate": ctx.run.replicate,
                                     "profile": ctx.profile, "plan": f"{plan.grpo_micro}x{plan.grpo_accum}",
                                     "gpu": plan.gpu_name})],
        rollout_seed=int(seeds["grpo_rollout"]), book_order_seed=int(seeds["grpo_book_order"]),
        policy_dtype=policy_dtype,
    )
    cursor.trainer = trainer
    if ex.get("memory_preflight", True):     # vLLM and the reward encoder already hold their memory here
        from gda import preflight
        longest_prompt = max(len(ids) for ids in tok([prep.book_prompt[i] for i in view.items],
                                                     add_special_tokens=False)["input_ids"])
        preflight.run_grpo(trainer, plan, longest_prompt, int(args.max_completion_length), tok.eos_token_id)
    # vLLM start-up touches the global RNGs; restore a known state (a checkpoint's RNG wins on resume).
    seed_everything(int(seeds["grpo_step_shuffle"]))
    print(f"[grpo] {len(view.items)} books; rollout {rollout} completions = {steps_per_rollout} steps of {per_step}; "
          f"micro {plan.grpo_micro} x accum {plan.grpo_accum}; vLLM memory {plan.vllm_gpu_memory_utilization}; "
          f"seed schema {SCHEMA}; save every {save_steps} steps")
    resume = latest_checkpoint(grpo_dir)
    if resume:
        print(f"[grpo] resuming from {resume}")
    from gda import tracking
    tracking.start(ctx, "grpo", plan)
    try:
        output = trainer.train(resume_from_checkpoint=resume)
    finally:
        tracking.finish()
    reward.flush(force=True)
    trainer.save_state()
    final.mkdir(parents=True, exist_ok=True)
    save_lora(trainer.model, final)              # LoRA weights only; tokenizer is in <run>/tokenizer/
    commit_adapter(final, "grpo", "final", trainer.state.global_step, {"max_steps": trainer.state.max_steps})
    pd.DataFrame(trainer.state.log_history).to_csv(ctx.run_dir / "logs_grpo.csv", index=False)
    print(f"[grpo] done: {output.metrics}")
    del trainer, model, base, encoder
    gc.collect()
    torch.cuda.empty_cache()
    return final
