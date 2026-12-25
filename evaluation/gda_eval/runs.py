"""Discover training runs from their run_contract.json (written by gda / notebook 02)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .common import json_load, log, write_csv
from .models import adapter_complete


def _arm_budget(arm):
    match = re.search(r"(\d+)$", str(arm or ""))
    return int(match.group(1)) if match else None


def resolve_checkpoints(cfg, run_dir):
    found = {}
    for label, candidates in cfg["checkpoints"].items():
        found[label] = None
        for rel in candidates:
            path = Path(run_dir) / rel
            if adapter_complete(path):
                found[label] = str(path)
                break
    return found


def describe_run(cfg, run_dir):
    run_dir = Path(run_dir)
    contract = json_load(run_dir / "run_contract.json", {}) or {}
    exp = contract.get("experiment_config", {})
    mat = exp.get("materialization", {})
    arm = exp.get("arm")
    replicate = exp.get("replicate")
    if arm is None or replicate is None:  # older runs: parse the folder name
        match = re.search(r"(complete|incomplete|full)(\d+)_rep(\d+)", run_dir.name)
        if match:
            arm, replicate = f"{match.group(1)}{match.group(2)}", int(match.group(3))
    ckpts = resolve_checkpoints(cfg, run_dir)
    # The training repo commits grpo/final_adapter last; until then the run may still be writing.
    committed = not (run_dir / "grpo").is_dir() or adapter_complete(run_dir / "grpo" / "final_adapter")
    return {
        "run_name": run_dir.name, "run_dir": str(run_dir), "study": exp.get("study"),
        "arm": arm, "budget": _arm_budget(arm), "replicate": replicate,
        "condition": ("incomplete" if str(arm).startswith("incomplete") else "complete"),
        "visible_texts_per_book": mat.get("visible_texts_per_book"),
        "rating_mode": exp.get("rating_target", {}).get("mode"),
        "model_id": exp.get("model_id"), "model_revision": exp.get("model_revision"),
        "dataset_fingerprint": contract.get("dataset", {}).get("canonical_review_fingerprint"),
        "has_contract": bool(contract),
        **{f"ckpt_{label}": path for label, path in ckpts.items()},
        "training_committed": committed,
        "complete": all(ckpts.values()) and committed,
    }


def discover_runs(cfg, write=True):
    runs_dir = cfg.dir("runs_dir")
    pattern = cfg["study"].get("run_glob", "*")
    exclude = cfg["study"].get("exclude_regex")
    rows = []
    for run_dir in sorted(runs_dir.glob(pattern)):
        if not run_dir.is_dir() or (exclude and re.search(exclude, run_dir.name)):
            continue
        row = describe_run(cfg, run_dir)
        if cfg["study"].get("name") and row["study"] not in (None, cfg["study"]["name"]):
            continue
        rows.append(row)
    frame = pd.DataFrame(rows)
    if write and len(frame):
        write_csv(frame, cfg.eval_root / "runs_registry.csv")
    log(f"runs: {len(frame)} found under {runs_dir} ({int(frame['complete'].sum()) if len(frame) else 0} with all checkpoints)")
    return frame


def panel_accepts(cfg, panel_name, run):
    """A panel scores a run when its `budgets` (and optional `arms`) lists include the run."""
    panel_cfg = cfg["panels"][panel_name]
    budgets, arms = panel_cfg.get("budgets", "all"), panel_cfg.get("arms", "all")
    ok = True
    if budgets != "all":
        budget = run.get("budget")
        ok &= budget is not None and not pd.isna(budget) and int(budget) in {int(b) for b in budgets}
    if arms != "all":
        ok &= run.get("arm") in list(arms)
    return bool(ok)


def runs_for_panel(cfg, registry, panel_name):
    frame = registry[registry["complete"]] if len(registry) else registry
    if len(frame):
        frame = frame[[panel_accepts(cfg, panel_name, row) for row in frame.to_dict("records")]]
    return frame


def base_run(cfg):
    return {"run_name": "base", "run_dir": "", "study": cfg["study"].get("name"), "arm": "base",
            "budget": 0, "replicate": 0, "condition": "base", "checkpoints": {"base": None}}


def run_record(row, cfg):
    if row.get("run_name") == "base":
        return base_run(cfg)
    record = {k: row[k] for k in ["run_name", "run_dir", "study", "arm", "budget", "replicate", "condition",
                                  "rating_mode", "model_revision", "dataset_fingerprint"] if k in row}
    record["checkpoints"] = {label: row.get(f"ckpt_{label}") for label in cfg["checkpoints"]}
    return record
