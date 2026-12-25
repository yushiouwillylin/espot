"""Trainer callbacks shared by SFT and GRPO."""
from __future__ import annotations

from pathlib import Path

from transformers import TrainerCallback

from gda.records import adapter_complete, commit_adapter, save_lora
from gda.schedule import epoch_label, milestone_steps


class MilestoneAdapterCallback(TrainerCallback):
    """Save permanent adapters at every 0.5 epoch to permanent_epoch_adapters/<stage>/ (read by notebook 03).

    Only the LoRA weights and adapter_config.json are written; the (unchanged) tokenizer is saved once
    per run in <run>/tokenizer/ and is identical to the base model's."""

    def __init__(self, stage: str, total_epochs: float, every: float, root: Path, boundary: int = 1):
        self.stage, self.total_epochs, self.every = stage, float(total_epochs), float(every)
        self.root, self.boundary = Path(root), int(boundary)
        self.targets: dict = {}

    def on_train_begin(self, args, state, control, **kwargs):
        self.targets = milestone_steps(self.total_epochs, self.every, int(state.max_steps), self.boundary)
        print(f"[{self.stage}] milestone adapters at steps {self.targets}")
        return control

    def on_step_end(self, args, state, control, model=None, **kwargs):
        value = self.targets.get(int(state.global_step))
        if value is None or model is None or not state.is_world_process_zero:
            return control
        dest = self.root / self.stage / epoch_label(value)
        if not adapter_complete(dest):
            dest.mkdir(parents=True, exist_ok=True)
            save_lora(model, dest)
            commit_adapter(dest, self.stage, "milestone", state.global_step,
                           {"nominal_epoch": value, "trainer_epoch": float(state.epoch or 0.0)})
            print(f"[{self.stage}] saved milestone adapter {dest.name} at step {state.global_step}")
        if int(state.global_step) < int(state.max_steps):
            control.should_save = True   # a resumable checkpoint at the same step
        return control


class RolloutCursorCallback(TrainerCallback):
    """After a resume, put TRL's micro-step cursor back on the rollout boundary it was saved at."""

    def __init__(self):
        self.trainer = None

    def on_train_begin(self, args, state, control, **kwargs):
        t = self.trainer
        micro = int(state.global_step) * int(args.gradient_accumulation_steps)
        generate_every = int(args.steps_per_generation) * int(t.num_iterations)
        if micro % generate_every:
            raise RuntimeError(f"Resumed at step {state.global_step}, inside a rollout buffer. "
                               "Resume from a checkpoint saved on a rollout boundary.")
        t._step = micro
        t._buffered_inputs = None
        return control


class ProgressCallback(TrainerCallback):
    """Live, network-free progress: <run>/progress/<stage>.jsonl (history) and
    <stage>_latest.json (one record that `gda progress` reads).

    Each record: step / max_steps, epoch, seconds per step over this process's segment,
    ETA, the trainer's latest logged metrics (loss, reward, kl, grad_norm, lr ...),
    GPU memory in use and peak, SLURM job id and host. Steps measured since this
    process started, so a resumed run's speed is not inflated by the earlier segment.
    """

    def __init__(self, stage: str, root: Path, every: int = 10, extra: dict | None = None):
        self.stage, self.root, self.every = stage, Path(root), max(1, int(every))
        self.extra = dict(extra or {})
        self.metrics: dict = {}
        self.t0 = self.step0 = None

    def _record(self, state, status: str) -> dict:
        import os
        import socket
        import time
        now = time.time()
        step, max_steps = int(state.global_step), int(state.max_steps or 0)
        done = step - (self.step0 or 0)
        sec = (now - self.t0) / done if done > 0 and self.t0 else None
        rec = {"stage": self.stage, "status": status, "time": now, "step": step, "max_steps": max_steps,
               "fraction": round(step / max_steps, 4) if max_steps else None,
               "epoch": round(float(state.epoch or 0.0), 4), "segment_start_step": self.step0,
               "sec_per_step": round(sec, 3) if sec else None,
               "eta_sec": round(sec * (max_steps - step)) if sec and max_steps else None,
               "metrics": self.metrics, "job": os.environ.get("SLURM_JOB_ID"),
               "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "host": socket.gethostname(), **self.extra}
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                rec["gpu_used_gib"] = round((total - free) / 2**30, 2)
                rec["gpu_peak_torch_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except Exception:
            pass
        return rec

    def _write(self, rec: dict) -> None:
        import json
        from gda.config import write_json_atomic
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / f"{self.stage}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        write_json_atomic(rec, self.root / f"{self.stage}_latest.json")

    def on_train_begin(self, args, state, control, **kwargs):
        import time
        self.t0, self.step0 = time.time(), int(state.global_step)
        if state.is_world_process_zero:
            self._write(self._record(state, "started" if self.step0 == 0 else "resumed"))
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.metrics = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in logs.items()}
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and int(state.global_step) % self.every == 0:
            self._write(self._record(state, "running"))
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._write(self._record(state, "finished"))
        return control
