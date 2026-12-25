"""Process-level environment that must be set BEFORE torch, vLLM or HF libraries load.

Call ``apply(env_cfg)`` first thing in a CLI process or a notebook kernel.
"""
from __future__ import annotations

import os
import sys

HEAVY_MODULES = ("torch", "vllm", "transformers", "huggingface_hub")


def apply(env_cfg: dict | None = None) -> dict:
    env_cfg = env_cfg or {}
    already = [m for m in HEAVY_MODULES if m in sys.modules]
    settings = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",        # deterministic cuBLAS for GRPO
        "VLLM_USE_V1": "1",                          # the seeded-generation path is written for v1
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",       # in-process engine: weight sync + RNG control
        "VLLM_LOGGING_LEVEL": "WARNING",
        "USE_TF": "0",                               # never let transformers import TensorFlow (Colab ships it)
        "USE_FLAX": "0",
    }
    if env_cfg.get("hf_home"):
        settings["HF_HOME"] = str(env_cfg["hf_home"])
    if env_cfg.get("hf_offline"):
        settings["HF_HUB_OFFLINE"] = "1"
        settings["TRANSFORMERS_OFFLINE"] = "1"
    # Compiler caches (vLLM / torch.compile / Triton) go to scratch, never to a small $HOME.
    scratch = env_cfg.get("scratch")
    if scratch:
        for key, sub in (("VLLM_CACHE_ROOT", "vllm_cache"), ("TRITON_CACHE_DIR", "triton_cache"),
                         ("TORCHINDUCTOR_CACHE_DIR", "inductor_cache")):
            settings[key] = os.environ.get(key) or os.path.join(str(scratch), sub)
    for key, value in settings.items():
        os.environ[key] = value
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    if already:
        print(f"[gda] warning: {already} were imported before runtime_env.apply(); "
              "HF_HOME and vLLM settings may not take effect. Restart the kernel/process.")
    return settings
