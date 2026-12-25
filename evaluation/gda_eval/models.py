"""Locate model folders and fingerprint weights (cached by size/mtime)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import json_dump, json_load, log, safe_model_name


def missing_weight_files(path) -> list:
    path = Path(path)
    if not (path / "config.json").exists():
        return ["config.json"]
    for index_name in ["model.safetensors.index.json", "pytorch_model.bin.index.json"]:
        index_path = path / index_name
        if index_path.exists():
            required = set(json.loads(index_path.read_text()).get("weight_map", {}).values())
            return [name for name in required if not (path / name).exists()]
    has = any((path / name).exists() for name in ["model.safetensors", "pytorch_model.bin"])
    return [] if has else ["model weights"]


def model_candidates(cfg, model_id: str, local_dir=None, revision=None) -> list:
    """Folders that may hold a model, in order of preference.

    Accepts the Drive/Colab layout (base_models/<org>__<name>) and the training repo's cluster
    layout (base_models/<org>__<name>__<revision[:12]>, written by `gda prefetch` and by
    `gda_eval.cli prefetch`).
    """
    models_dir = cfg.dir("models_dir")
    safe = safe_model_name(model_id)
    candidates = []
    if local_dir:
        candidates.append(cfg.path(local_dir))
    if revision:
        candidates.append(models_dir / f"{safe}__{safe_model_name(str(revision)[:12])}")
    candidates.append(models_dir / safe)
    if not revision and models_dir.is_dir():
        candidates += sorted(models_dir.glob(f"{safe}__*"))
    if str(model_id) == "gpt2-large":
        candidates.append(models_dir / safe_model_name("openai-community/gpt2-large"))
    return candidates


def resolve_model_path(cfg, model_id: str, local_dir=None, revision=None) -> Path:
    """Use the project's saved model folders; download only if explicitly allowed."""
    candidates = model_candidates(cfg, model_id, local_dir, revision)
    complete = [c for c in candidates if c.is_dir() and not missing_weight_files(c)]
    revisioned = [c for c in complete if c.name.startswith(safe_model_name(model_id) + "__")]
    if not revision and len(revisioned) > 1 and complete[0] in revisioned:
        raise RuntimeError(f"Several revisions of {model_id} found ({[c.name for c in revisioned]}); "
                           "set its `revision` in configs/eval.yaml.")
    if complete:
        return complete[0].resolve()
    if cfg.get("allow_model_download"):
        from huggingface_hub import snapshot_download
        target = cfg.dir("models_dir") / safe_model_name(model_id)
        log(f"Downloading {model_id}@{revision or 'main'} -> {target}")
        snapshot_download(repo_id=model_id, revision=revision, local_dir=str(target))
        if not missing_weight_files(target):
            return target.resolve()
    raise FileNotFoundError(
        f"No complete local copy of {model_id}. Checked:\n  " + "\n  ".join(map(str, candidates))
        + "\nOn the cluster run `python -m gda_eval.cli prefetch` on the login node."
    )


def prefetch_models(cfg, dry_run=False):
    """Download missing models at a fixed revision into base_models/<org>__<name>__<rev12>/.

    Login node only (network, no GPU, no torch import). Skips ONNX/TF/Flax/OpenVINO copies and
    keeps only one weight format, so the four evaluators take ~5 GB.
    """
    import os
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    wanted = [(cfg["base_model"]["id"], cfg["base_model"].get("local_dir"), cfg["base_model"].get("revision"))]
    for group in ("encoders", "classifiers"):
        for spec in cfg["features"].get(group, {}).values():
            wanted.append((spec["model_id"], spec.get("local_dir"), spec.get("revision")))
    report = []
    for model_id, local_dir, revision in wanted:
        try:
            path = resolve_model_path(cfg, model_id, local_dir, revision)
            report.append((model_id, "present", str(path)))
            continue
        except (FileNotFoundError, RuntimeError):
            pass
        info = api.model_info(model_id, revision=revision or "main", files_metadata=False)
        sha = info.sha
        files = [s.rfilename for s in (info.siblings or [])]
        ignore = ["onnx/*", "*.onnx", "openvino/*", "*.xml", "*.h5", "tf_model*", "flax_model*", "*.msgpack",
                  "rust_model*", "*.ot", "coreml/*", "*.mlmodel", "pytorch_model*.bin.index.json.bak"]
        if any(f.endswith(".safetensors") for f in files):
            ignore += ["pytorch_model*.bin", "*.pt"]
        target = cfg.dir("models_dir") / f"{safe_model_name(model_id)}__{sha[:12]}"
        if dry_run:
            report.append((model_id, "would download", f"{target} (revision {sha[:12]})"))
            continue
        log(f"prefetch: {model_id}@{sha[:12]} -> {target}")
        snapshot_download(repo_id=model_id, revision=sha, local_dir=str(target), ignore_patterns=ignore)
        missing = missing_weight_files(target)
        if missing:
            raise RuntimeError(f"{model_id}: download incomplete, missing {missing}")
        json_dump({"model_id": model_id, "revision": sha}, target / ".gda_eval_model.json")
        report.append((model_id, "downloaded", str(target)))
    for row in report:
        print(f"{row[1]:<15} {row[0]:<52} {row[2]}")
    return report


def adapter_complete(path) -> bool:
    path = Path(path)
    return (path / "adapter_config.json").is_file() and any(path.glob("adapter_model*"))


def weights_sha256(path, adapter=False, cache_file=None) -> str:
    """sha256 over config + weight files. Cached by (name, size, mtime) signature."""
    path = Path(path)
    config = path / ("adapter_config.json" if adapter else "config.json")
    weights = sorted(path.glob("adapter_model*")) if adapter else (
        sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin")))
    weights = [p for p in weights if p.is_file()]
    if not config.is_file() or not weights:
        raise FileNotFoundError(f"Model configuration/weights missing: {path}")
    files = [config] + weights + ([] if adapter else sorted(path.glob("*.index.json")))
    signature = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]
    cache = json_load(cache_file, {}) if cache_file else {}
    key = str(path.resolve())
    if cache.get(key, {}).get("signature") == signature:
        return cache[key]["sha256"]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
    value = digest.hexdigest()
    if cache_file:
        cache[key] = {"signature": signature, "sha256": value}
        try:
            json_dump(cache, cache_file)
        except OSError:
            pass
    return value


def adapter_rank(path) -> int:
    payload = json.loads((Path(path) / "adapter_config.json").read_text())
    return int(payload.get("r", 8))
