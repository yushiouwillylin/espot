"""Pure step arithmetic: milestones, save cadence, rollout boundaries."""
from __future__ import annotations

import math


def epoch_label(value: float) -> str:
    return f"epoch_{float(value):.2f}".replace(".", "p")


def milestone_steps(total_epochs: float, every: float, max_steps: int, boundary: int = 1) -> dict:
    """{optimizer step: nominal epoch}. Intermediate milestones round up to a resumable boundary."""
    count = int(round(float(total_epochs) / float(every)))
    targets = {}
    for i in range(1, count + 1):
        value = round(every * i, 10)
        if abs(value - total_epochs) < 1e-9:
            step = int(max_steps)
        else:
            raw = max(1, math.ceil(value * max_steps / total_epochs - 1e-12))
            step = min(int(max_steps), math.ceil(raw / boundary) * boundary)
        if step in targets:
            raise RuntimeError(f"Milestones {targets[step]} and {value} map to the same step {step}.")
        targets[step] = value
    return targets


def aligned_save_steps(requested: int, boundary: int) -> int:
    """Rolling checkpoints only on rollout boundaries, where TRL's buffer is empty."""
    return max(int(boundary), int(math.ceil(int(requested) / int(boundary))) * int(boundary))


def grpo_steps_per_epoch(n_books: int, num_generations: int, completions_per_step: int) -> int:
    return n_books * num_generations // completions_per_step
