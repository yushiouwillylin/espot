"""Pinned model snapshots: reuse <project>/base_models/<id>__<rev12>/ (the 02 layout), else download."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from gda.config import RunContext, write_json_atomic

MODEL_MARKER = "_MODEL_COMPLETE.json"


def safe_name(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(value)).strip("._")


def _model_files(path: Path):
    return sorted(p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts and p.name != MODEL_MARKER)


def model_ready(path: Path, model_id: str, revision: str) -> bool:
    marker = path / MODEL_MARKER
    if not marker.is_file():
        return False
    try:
        info = json.loads(marker.read_text())
        if info.get("model_id") != model_id or info.get("revision") != revision:
            return False
        if not all((path / rel).is_file() and (path / rel).stat().st_size == int(size)
                   for rel, size in info.get("files", {}).items()):
            return False
        return (path / "config.json").is_file() and any(path.glob("*.safetensors"))
    except Exception:
        return False


def resolve_model(ctx: RunContext, model_id: str, revision: str, *, stage: bool = True) -> Path:
    if not revision or len(str(revision)) < 12:
        raise ValueError(f"An immutable revision is required for {model_id}.")
    name = f"{safe_name(model_id)}__{safe_name(str(revision)[:12])}"
    store = ctx.paths.project_root / ctx.env.get("base_models_dir", "base_models") / name
    if not model_ready(store, model_id, revision):
        from huggingface_hub import snapshot_download
        store.mkdir(parents=True, exist_ok=True)
        (store / MODEL_MARKER).unlink(missing_ok=True)
        print(f"[models] downloading {model_id}@{revision[:12]} to {store}")
        snapshot_download(repo_id=model_id, revision=revision, local_dir=str(store))
        files = {str(p.relative_to(store)): p.stat().st_size for p in _model_files(store)}
        write_json_atomic({"model_id": model_id, "revision": revision, "files": files}, store / MODEL_MARKER)
    if not (stage and ctx.paths.stage_models):
        return store
    local = ctx.paths.scratch / "models" / name
    if not model_ready(local, model_id, revision):
        if local.exists():
            shutil.rmtree(local)
        print(f"[models] staging {name} to local disk")
        shutil.copytree(store, local)
    return local


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_policy_base(path: Path, dtype_name: str = "bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(str(path), trust_remote_code=True, dtype=dtype,
                                                 low_cpu_mem_usage=True, attn_implementation="sdpa")
    model.config.use_cache = False
    return model.to("cuda")


def lora_config(recipe: dict):
    from peft import LoraConfig
    lora = recipe["lora"]
    return LoraConfig(r=int(lora["r"]), lora_alpha=int(lora["alpha"]), lora_dropout=float(lora["dropout"]),
                      bias=lora["bias"], task_type="CAUSAL_LM", target_modules=list(lora["target_modules"]))
