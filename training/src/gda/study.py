"""Expand a study YAML into the concrete list of training runs.

One run = (arm, replicate). An arm is a training condition at a budget:
``complete8`` trains on 8 complete reviews per book; ``incomplete8`` adds the
56 rating-only records. Conditions are switched on or off in the study file.

Every random stream gets its own seed, derived from (study, replicate, stream),
so a replicate changes all streams together while each stream stays
independent of the others and can be pinned on its own.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

FULL_PANEL = 64

TRAINING_STREAMS = (
    "lora_init",          # LoRA A-matrix initialisation (B starts at zero)
    "sft_data_order",     # length-grouped shuffling of SFT rows
    "sft_dropout",        # LoRA dropout masks during SFT (p = 0.05)
    "grpo_book_order",    # book order in each GRPO epoch
    "grpo_rollout",       # vLLM per-request sampling seeds
    "grpo_step_shuffle",  # TRL's shuffle of each rollout's completions into optimizer steps
)
SELECTION_STREAM = "selection"  # which n of the 64 reviews (nested family)


SEED_MOD = 2**31 - 1   # every consumer accepts it: numpy's legacy seed (< 2**32, used by
                       # transformers.set_seed), torch, Python, TRL and accelerate


def stream_seed(study: str, replicate: int, stream: str) -> int:
    """Independent 31-bit seed for one random stream of one replicate."""
    digest = hashlib.sha256(f"{study}|replicate={replicate}|stream={stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % SEED_MOD


@dataclass(frozen=True)
class RunSpec:
    study: str
    arm: str
    condition: str            # "complete" | "incomplete"
    complete_k: int
    rating_only: str          # "none" | "all"
    replicate: int
    seeds: dict = field(default_factory=dict)
    block: str = "main"       # "main" | "decomposition"
    recipe: str = ""          # recipe and data names enter the run identity, so changing
    panel: str = ""           # either one gives every run a new folder
    recipe_hash: str = ""     # hash of the resolved recipe content (set by gda.config)

    @property
    def run_name(self) -> str:
        identity = {k: v for k, v in asdict(self).items() if k != "block"}
        tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.study}_{self.arm}_rep{self.replicate:02d}_{tag}"


def _arms(cfg: dict) -> list[tuple[str, str, int, str]]:
    """(arm name, condition, complete_k, rating_only), with n = 64 trained once."""
    arms, seen_full = [], False
    for condition, spec in cfg["conditions"].items():
        if not spec.get("enabled", False):
            continue
        for k in cfg["budgets"]:
            k = int(k)
            if not 0 < k <= FULL_PANEL:
                raise ValueError(f"budget {k} outside 1..{FULL_PANEL}")
            if k == FULL_PANEL:            # no rating-only records exist at n = 64
                if not seen_full:
                    arms.append(("full64", "complete", k, "none"))
                    seen_full = True
                continue
            arms.append((f"{condition}{k}", condition, k, spec["rating_only"]))
    if not arms:
        raise ValueError("No condition is enabled; switch on 'complete' or 'incomplete'.")
    return arms


def _seeds(cfg: dict, replicate: int, pinned: tuple[str, ...] = ()) -> dict:
    study, rep_cfg = cfg["study"], cfg["replicates"]
    vary = rep_cfg.get("vary", {})
    base = 1  # pinned or non-varying streams take replicate 1's value
    seeds = {}
    for stream in TRAINING_STREAMS:
        r = replicate if vary.get("training", True) and "training" not in pinned else base
        seeds[stream] = stream_seed(study, r, stream)
    r_sel = replicate if vary.get("selection", True) and "selection" not in pinned else base
    seeds[SELECTION_STREAM] = (
        int(rep_cfg["selection_seed_replicate_1"]) if r_sel == 1
        else stream_seed(study, r_sel, SELECTION_STREAM)
    )
    return seeds


def expand(cfg: dict, recipe_hash: str = "") -> list[RunSpec]:
    arms = _arms(cfg)
    data_name = cfg.get("data", cfg.get("panel", ""))
    common = dict(recipe=cfg["recipe"], panel=data_name, recipe_hash=recipe_hash)
    runs = []
    for r in range(1, int(cfg["replicates"]["count"]) + 1):
        seeds = _seeds(cfg, r)
        for arm, condition, k, rating_only in arms:
            # At n = 64 every review is used, so the selection seed is irrelevant.
            s = dict(seeds, selection=None) if k == FULL_PANEL else seeds
            runs.append(RunSpec(cfg["study"], arm, condition, k, rating_only, r, s, **common))
    dec = cfg.get("decomposition", {})
    if dec.get("enabled"):
        lookup = {a[0]: a for a in arms}
        if dec["arm"] not in lookup:
            raise ValueError(f"decomposition arm {dec['arm']} is not an enabled arm")
        arm, condition, k, rating_only = lookup[dec["arm"]]
        for r in dec["extra_replicates"]:
            seeds = _seeds(cfg, int(r), pinned=tuple(dec.get("pin", ())))
            runs.append(RunSpec(cfg["study"], arm, condition, k, rating_only, int(r), seeds,
                                "decomposition", **common))
    return runs


def load(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def write_grid(runs: list[RunSpec], path: str | Path) -> None:
    """One '<arm> <replicate>' line per run, in submission order, for a SLURM array."""
    lines = [f"{run.arm} {run.replicate}" for run in runs]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
