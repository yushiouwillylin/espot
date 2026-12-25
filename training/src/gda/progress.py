"""Read-only views of runs on disk: live progress, time projections, cleanup, data bundle.

Everything here is cheap and CPU-only, so it is safe on a login node.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

STAGES = ("sft", "grpo")
STALE_AFTER_SEC = 45 * 60      # a running stage with no progress line for this long is suspicious


# ---------------------------------------------------------------- progress
def read_latest(run_dir: Path, stage: str) -> dict | None:
    path = Path(run_dir) / "progress" / f"{stage}_latest.json"
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def read_history(run_dir: Path, stage: str) -> list[dict]:
    path = Path(run_dir) / "progress" / f"{stage}.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass                                   # a line cut off by a kill
    return out


def steady_sec_per_step(history: list[dict]) -> float | None:
    """Seconds per step from the latest process segment, skipping its first quarter (warm-up:
    model load, vLLM start-up, compilation)."""
    if not history:
        return None
    start = max(i for i, r in enumerate(history) if r.get("status") in ("started", "resumed")) \
        if any(r.get("status") in ("started", "resumed") for r in history) else 0
    seg = [r for r in history[start:] if r.get("step") is not None]
    if len(seg) < 3:
        return None
    first, last = seg[0]["step"], seg[-1]["step"]
    if last - first < 4:
        return None
    cut = first + (last - first) / 4
    a = next(r for r in seg if r["step"] >= cut)
    b = seg[-1]
    if b["step"] <= a["step"]:
        return None
    return (b["time"] - a["time"]) / (b["step"] - a["step"])


def stage_state(run_dir: Path, stage: str, committed: bool, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    rec = read_latest(run_dir, stage)
    if committed:
        state = "done"
    elif rec is None:
        state = "-"
    elif rec.get("status") == "finished":
        state = "finishing"
    else:
        state = "STALE?" if now - float(rec.get("time", now)) > STALE_AFTER_SEC else "running"
    out = {"state": state}
    if rec:
        m = rec.get("metrics") or {}
        out.update(step=rec.get("step"), max_steps=rec.get("max_steps"), sec_per_step=rec.get("sec_per_step"),
                   eta_sec=rec.get("eta_sec") if state == "running" else None,
                   age_min=round((now - float(rec.get("time", now))) / 60, 1), job=rec.get("job"),
                   gpu=rec.get("gpu"), gpu_used_gib=rec.get("gpu_used_gib"),
                   loss=m.get("loss"), reward=m.get("reward"), reward_std=m.get("reward_std"),
                   completion_len=m.get("completions/mean_length"), grad_norm=m.get("grad_norm"),
                   lr=m.get("learning_rate"))
    return out


def fmt_duration(sec) -> str:
    if sec is None:
        return "-"
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def progress_line(run_name: str, states: dict) -> str:
    parts = [f"{run_name[-44:]:44s}"]
    for stage in STAGES:
        s = states[stage]
        if s.get("step") is not None and s["state"] != "done":
            pct = 100 * s["step"] / s["max_steps"] if s.get("max_steps") else 0
            cell = f"{s['state']} {s['step']}/{s['max_steps']} ({pct:.0f}%) eta {fmt_duration(s.get('eta_sec'))}"
        else:
            cell = s["state"]
        parts.append(f"{stage}: {cell:34s}")
    g = states["grpo"] if states["grpo"].get("step") is not None else states["sft"]
    metric = []
    if g.get("loss") is not None:
        metric.append(f"loss {g['loss']:.4g}")
    if g.get("reward") is not None:
        metric.append(f"reward {g['reward']:.3g}")
    if g.get("age_min") is not None and g["state"] not in ("done",):
        metric.append(f"updated {g['age_min']}m ago")
    if g.get("job"):
        metric.append(f"job {g['job']}")
    return "  ".join(parts) + "  " + ", ".join(metric)


# --------------------------------------------------------------- projection
def full_run_steps(study: dict, recipe: dict, data: dict, arm_k: int, rating_only: str) -> dict:
    """Optimizer steps of a full (non-test) run of one arm, from the configs alone."""
    books = int(data["expected"]["train_books"])
    per_book = 64 if rating_only == "all" else int(arm_k)
    rows = books * per_book
    sft = math.ceil(rows / int(recipe["sft"]["batch_rows"])) * int(math.ceil(float(recipe["sft"]["epochs"])))
    g = recipe["grpo"]
    grpo = int(books * float(g["epochs"]) * int(g["num_generations"]) / int(g["completions_per_step"]))
    return {"sft": sft, "grpo": grpo}


def project(sec_per_step: dict, steps_by_arm: dict, overhead_min: float = 6.0, walltime_h: float = 12.0,
            margin_min: float = 20.0) -> list[dict]:
    """Hours per arm from measured seconds per step; jobs needed under the wall-time limit."""
    usable = walltime_h * 3600 - margin_min * 60
    out = []
    for arm, steps in steps_by_arm.items():
        row = {"arm": arm, **{f"{s}_steps": steps[s] for s in STAGES}}
        total = 0.0
        for s in STAGES:
            sec = sec_per_step.get(s)
            row[f"{s}_hours"] = None if sec is None else round((steps[s] * sec + overhead_min * 60) / 3600, 2)
            total += 0 if sec is None else steps[s] * sec + overhead_min * 60
        row["total_hours"] = round(total / 3600, 2) if all(sec_per_step.get(s) for s in STAGES) else None
        row["jobs_of_12h"] = math.ceil(total / usable) if row["total_hours"] else None
        out.append(row)
    return out


# ------------------------------------------------------------------ cleanup
def cleanable(run_dir: Path, committed: dict) -> list[Path]:
    """Rolling checkpoints of stages whose final adapter is committed. Never anything else."""
    out = []
    for stage in STAGES:
        if committed.get(stage):
            out += sorted(p for p in (Path(run_dir) / stage).glob("checkpoint-*") if p.is_dir())
    return out


def du_bytes(path: Path) -> int:
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def remove(paths: list[Path], project_root: Path) -> None:
    root = Path(project_root).resolve()
    for p in paths:
        rp = Path(p).resolve()
        if root not in rp.parents:                 # belt and braces: only inside the project
            raise RuntimeError(f"Refusing to delete outside the project root: {rp}")
        shutil.rmtree(rp) if rp.is_dir() else rp.unlink()


# ------------------------------------------------------------------- bundle
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_bundle(files: list[Path], project_root: Path, out: Path) -> dict:
    """Uncompressed tar of exactly the panel files training reads, with project-relative paths and
    a sha256sum-format checksum file. Extract on the cluster with: tar -xf <out> -C $GDA_PROJECT_ROOT
    then check with: cd $GDA_PROJECT_ROOT && sha256sum -c GDA_BUNDLE_SHA256SUMS"""
    import tarfile
    root = Path(project_root)
    rels = []
    for f in files:
        f = Path(f)
        if not f.is_relative_to(root):
            raise RuntimeError(f"{f} is outside the project root {root}")
        rels.append(f.relative_to(root))
    rels = sorted(set(rels))
    sums = "".join(f"{sha256_file(root / r)}  {r.as_posix()}\n" for r in rels)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    sums_path = tmp.with_name("GDA_BUNDLE_SHA256SUMS")
    sums_path.write_text(sums)
    with tarfile.open(tmp, "w") as tar:
        for r in rels:
            tar.add(root / r, arcname=r.as_posix())
        tar.add(sums_path, arcname="GDA_BUNDLE_SHA256SUMS")
    sums_path.unlink()
    tmp.replace(out)
    return {"out": str(out), "files": [r.as_posix() for r in rels],
            "bytes": sum((root / r).stat().st_size for r in rels)}
