"""Collect the committed LoRA adapters of finished runs into one Hugging Face model-repo layout.

    <arm>/rep<NN>/<checkpoint>/{adapter_config.json, adapter_model.safetensors, provenance.json}

Checkpoint names use the paper's "SFT epochs + ESPOT epochs" notation:
    sft1_espot0  <- sft/final_adapter
    sft1_espot1  <- permanent_epoch_adapters/grpo/epoch_1p00
    sft1_espot2  <- grpo/final_adapter
    sft2_espot0  <- sft_continue/epoch_2/final_adapter
    sft3_espot0  <- sft_continue/epoch_3/final_adapter
Only committed adapters (valid _ADAPTER_COMPLETE.json) are taken. Pure apart from file reads.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

CHECKPOINTS = {
    "sft1_espot0": "sft/final_adapter",
    "sft1_espot1": "permanent_epoch_adapters/grpo/epoch_1p00",
    "sft1_espot2": "grpo/final_adapter",
    "sft2_espot0": "sft_continue/epoch_2/final_adapter",
    "sft3_espot0": "sft_continue/epoch_3/final_adapter",
}
RUN_RE = re.compile(r"^(?P<study>.+)_(?P<arm>full64|complete\d+|incomplete\d+)_rep(?P<rep>\d{2})_[0-9a-f]{8}$")
WEIGHT_FILES = ("adapter_config.json", "adapter_model.safetensors")


def plan_uploads(runs_dir: Path, arms=("full64",)) -> list[dict]:
    """One entry per committed adapter: source folder, repo path, provenance."""
    from gda.records import ADAPTER_MARKER, adapter_complete
    out = []
    for run in sorted(Path(runs_dir).iterdir()):
        m = RUN_RE.match(run.name)
        if not run.is_dir() or not m or m["arm"] not in arms:
            continue
        science = json.loads((run / "science.json").read_text()) if (run / "science.json").is_file() else {}
        for name, rel in CHECKPOINTS.items():
            src = run / rel
            if not adapter_complete(src):
                continue
            marker = json.loads((src / ADAPTER_MARKER).read_text())
            prov = {"run": run.name, "study": m["study"], "arm": m["arm"], "replicate": int(m["rep"]),
                    "checkpoint": name, "source_path": rel, "commit_marker": marker,
                    "seeds": science.get("seeds"), "base_model": (science.get("recipe") or {}).get("model"),
                    "lora": (science.get("recipe") or {}).get("lora")}
            cont = src.parent / "continuation.json"
            if cont.is_file():
                c = json.loads(cont.read_text())
                prov["continuation"] = {k: c.get(k) for k in ("init_adapter_sha256", "seeds", "optimizer", "lr_schedule")}
            out.append({"src": src, "dest": f"{m['arm']}/rep{int(m['rep']):02d}/{name}", "provenance": prov})
    return out


def stage(plan: list[dict], out_dir: Path) -> Path:
    """Copy adapters (weights + config only) and provenance.json into a folder ready for upload_folder."""
    out_dir = Path(out_dir)
    for item in plan:
        dest = out_dir / item["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        for name in WEIGHT_FILES:
            shutil.copy2(item["src"] / name, dest / name)
        (dest / "provenance.json").write_text(json.dumps(item["provenance"], indent=2, default=str) + "\n")
    return out_dir
