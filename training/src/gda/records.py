"""Run-folder records: science/execution contracts, runtime segments, adapter commit markers.

``run_contract.json`` keeps the fields notebook 03 reads (materialization,
model id/revision, rating mode, dataset fingerprints), so 03 runs unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

from gda.config import RunContext, stable_hash, write_json_atomic

ADAPTER_MARKER = "_ADAPTER_COMPLETE.json"


def file_sha256(path, chunk=8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def adapter_complete(path) -> bool:
    path = Path(path)
    marker = path / ADAPTER_MARKER
    if not marker.is_file():
        return False
    info = json.loads(marker.read_text())
    return all((path / name).is_file() and (path / name).stat().st_size == meta["bytes"]
               for name, meta in info.get("files", {}).items())


def commit_adapter(path, stage: str, kind: str, step: int, extra: dict | None = None) -> dict:
    """Write the commit marker LAST, after every adapter file exists."""
    path = Path(path)
    weights = next((p for p in (path / "adapter_model.safetensors", path / "adapter_model.bin") if p.is_file()), None)
    if weights is None or not (path / "adapter_config.json").is_file():
        raise RuntimeError(f"Adapter files missing in {path}")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
             for p in sorted(path.iterdir()) if p.is_file() and p.name != ADAPTER_MARKER}
    payload = {"stage": stage, "kind": kind, "global_step": int(step), "files": files,
               "committed_at": datetime.now(timezone.utc).isoformat(), **(extra or {})}
    write_json_atomic(payload, path / ADAPTER_MARKER)
    return payload


def code_fingerprint() -> dict:
    """Hash of the package source and configs that produced a run (and the git commit, if any)."""
    from gda.config import REPO_ROOT
    files = sorted([*(REPO_ROOT / "src" / "gda").glob("*.py"), *(REPO_ROOT / "configs").rglob("*.yaml")])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(REPO_ROOT).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    out = {"code_sha256": h.hexdigest()[:16], "files": len(files)}
    head = REPO_ROOT / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        out["git_commit"] = (REPO_ROOT / ".git" / ref[5:]).read_text().strip() if ref.startswith("ref: ") else ref
    except Exception:
        pass
    return out


def runtime_fingerprint() -> dict:
    import torch
    out = {"python": platform.python_version(), "platform": platform.platform(), "code": code_fingerprint(),
           "torch": torch.__version__, "cuda": torch.version.cuda}
    for name in ("transformers", "trl", "peft", "accelerate", "datasets", "vllm", "liger_kernel"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["gpu"] = {"name": props.name, "memory_gib": round(props.total_memory / 2**30, 1),
                      "capability": [props.major, props.minor]}
    return out


def stages_to_resume(run_dir: Path) -> list[str]:
    """Stages with rolling checkpoints but no committed final adapter: their next start is a resume.
    Only these need the old execution plan; a stage that never saved (e.g. out of memory at step 1)
    may restart with a different batch split."""
    out = []
    for stage in ("sft", "grpo"):
        d = Path(run_dir) / stage
        if not adapter_complete(d / "final_adapter") and any(p.is_dir() for p in d.glob("checkpoint-*")):
            out.append(stage)
    return out


def save_lora(model, dest) -> None:
    """Write only adapter_config.json + adapter_model.safetensors (no tokenizer, no optimizer)."""
    unwrapped = getattr(model, "module", model)          # tolerate a DDP/accelerate wrapper
    Path(dest).mkdir(parents=True, exist_ok=True)
    unwrapped.save_pretrained(str(dest))


def save_run_tokenizer(run_dir: Path, tokenizer) -> Path:
    """One tokenizer copy per run (<run>/tokenizer/), identical to the base model's. Adapters don't
    carry their own: evaluation (notebook 03) and vLLM load the base model's tokenizer anyway."""
    import shutil
    dest = Path(run_dir) / "tokenizer"
    if (dest / "tokenizer_config.json").is_file():
        return dest
    tmp = dest.with_name(".tokenizer.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tokenizer.save_pretrained(str(tmp))
    shutil.rmtree(dest, ignore_errors=True)               # a half-written copy from a killed job
    os.replace(tmp, dest)
    return dest


def write_run_records(ctx: RunContext, panel, view, plan) -> None:
    """science.json (identity), execution.json (how), runtime_segments.jsonl, run_contract.json (03)."""
    run_dir = ctx.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    science = ctx.science()
    science_path = run_dir / "science.json"
    if science_path.is_file():
        old = json.loads(science_path.read_text())
        if stable_hash(old, 64) != stable_hash(json.loads(json.dumps(science, default=str)), 64):
            raise RuntimeError(f"{run_dir} belongs to a different experiment (science.json differs). "
                               "Use a different study/replicate, or move that folder away.")
    else:
        write_json_atomic(science, science_path)

    execution = {"plan": plan.to_dict() if plan else None, "execution_config": ctx.execution,
                 "env": ctx.env_name, "overrides": ctx.overrides}
    exec_path = run_dir / "execution.json"
    resuming = stages_to_resume(run_dir)
    if exec_path.is_file() and ctx.execution.get("resume") == "strict" and plan is not None and resuming:
        old = json.loads(exec_path.read_text())
        if old.get("plan") and old["plan"] != execution["plan"]:
            raise RuntimeError(f"Stage(s) {resuming} would resume from checkpoints made under a different "
                               f"execution plan (old {old['plan']}, new {execution['plan']}). Run on the same "
                               "GPU model and settings, or set execution.resume=same_execution deliberately.")
    if not exec_path.is_file() or plan is not None:
        write_json_atomic(execution, exec_path)
    try:
        segment = {"at": datetime.now(timezone.utc).isoformat(), **runtime_fingerprint()}
        with (run_dir / "runtime_segments.jsonl").open("a") as fh:
            fh.write(json.dumps(segment) + "\n")
    except ImportError:
        pass

    m = panel.manifest
    write_json_atomic({
        "contract_version": "gda_v1",
        "dataset": {
            "manifest": str(panel.manifest_path),
            "config_signature": m.get("config_signature"),
            "canonical_review_fingerprint": m.get("canonical_review_fingerprint"),
            "selected_items_fingerprint": stable_hash(panel.items, 32),
            "test_book_identity_fingerprint": panel.test_items_fingerprint,
        },
        "experiment_config": {
            "model_id": ctx.recipe["model"]["id"],
            "model_revision": ctx.recipe["model"]["revision"],
            "rating_target": {"mode": ctx.recipe["format"]["rating_mode"]},
            "max_review_text_policy_tokens": ctx.recipe["format"]["review_text_max_tokens"],
            "seed": ctx.seeds,
            "materialization": {
                "complete_reviews_only": view.rating_only == "none",
                "visible_texts_per_book": view.complete_k,
                "sft_records_per_book": int(view.records.groupby("item_key").size().iloc[0]),
                "rating_only_records_per_book": (64 - view.complete_k) if view.rating_only == "all" else 0,
                "selected_books": len(view.items),
                "visibility_selection": {
                    "complete_reviews_only": view.rating_only == "none",
                    "visible_reviews_per_book": view.complete_k,
                    "selection_policy": "uniform_nested",
                    "review_selection_seed": view.selection.get("selection_seed"),
                    "nested_family_fingerprint": view.selection.get("fingerprint"),
                },
            },
            "study": ctx.study["study"], "arm": ctx.run.arm, "replicate": ctx.run.replicate,
            "recipe": ctx.recipe,
        },
    }, run_dir / "run_contract.json")


def write_final_summary(ctx: RunContext, view, extra: dict) -> None:
    write_json_atomic({
        "run_name": ctx.run_name, "run_dir": str(ctx.run_dir),
        "rating_target_mode": ctx.recipe["format"]["rating_mode"],
        "training_view": "complete_only" if view.rating_only == "none" else "incomplete_trace_full_rating_panel",
        "visible_texts_per_book": view.complete_k, "n_training_books": len(view.items),
        "study": ctx.study["study"], "arm": ctx.run.arm, "replicate": ctx.run.replicate,
        "seeds": ctx.seeds, **extra,
    }, ctx.run_dir / "final_training_summary.json")
