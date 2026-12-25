"""Load the YAML layers, apply overrides, and resolve one run into a RunContext.

Layers (later wins): study -> recipe -> execution -> data -> env -> profile overlay
(configs/smoke.yaml or configs/pilot.yaml)
-> command-line ``--set layer.key=value`` overrides. Only recipe and data enter
the run identity; execution and env never do.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gda.study import RunSpec, expand

REPO_ROOT = Path(os.environ.get("GDA_REPO", Path(__file__).resolve().parents[2]))
CONFIG_ROOT = REPO_ROOT / "configs"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
LEGACY_ANCHOR = ("Distributional_Alignment", "Openended_Text_Exploration")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


# --------------------------------------------------------------------- helpers
def stable_hash(value: Any, n: int = 20) -> str:
    """Identical to the 02 notebooks' stable_hash, so fingerprints stay comparable."""
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:n]


def load_yaml(name: str | Path) -> dict:
    path = Path(name)
    if not path.is_absolute():
        path = CONFIG_ROOT / (str(name) if path.suffix else f"{name}.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text()) or {}


def deep_merge(base: dict, update: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node:
            raise KeyError(f"Unknown config key '{dotted}' (no '{key}').")
        node = node[key]
        if not isinstance(node, dict):
            raise KeyError(f"Config key '{dotted}' passes through a non-mapping at '{key}'.")
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key '{dotted}'. Typos would silently change nothing, so this is an error.")
    node[keys[-1]] = value


def parse_overrides(items) -> list[tuple[str, Any]]:
    out = []
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override must look like layer.key=value: {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        if isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
            value = float(value)          # YAML 1.1 reads "2e-5" (no dot) as a string
        out.append((key.strip(), value))
    return out


def expand_env(value):
    """Replace ${VAR} and ${VAR:-default} with environment values."""
    if isinstance(value, str):
        def sub(match):
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"Environment variable {name} is not set (needed by {value!r}).")
        return _ENV_PATTERN.sub(sub, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def detect_env() -> str:
    if os.environ.get("GDA_ENV"):
        return os.environ["GDA_ENV"]
    if "COLAB_RELEASE_TAG" in os.environ or importlib.util.find_spec("google.colab") is not None:
        return "colab"
    if "SLURM_JOB_ID" in os.environ:
        return "cluster"
    return "local"


def write_json_atomic(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------- paths
class Paths:
    """Resolve project-relative and legacy absolute paths; stage inputs to local disk."""

    def __init__(self, env: dict):
        self.project_root = Path(env["project_root"]).expanduser()
        self.scratch = Path(env["scratch"]).expanduser()
        self.stage_data = bool(env.get("stage_data_to_scratch", True))
        self.stage_models = bool(env.get("stage_models_to_scratch", True))
        self.aliases = []
        for alias in env.get("path_aliases", []) or []:
            target = alias.get("to")
            dst = self.project_root if target in (None, "@project_root") else Path(target).expanduser()
            self.aliases.append((Path(alias["from"]), dst))

    def resolve(self, value) -> Path:
        path = Path(str(value)).expanduser()
        if ".." in path.parts:
            raise ValueError(f"Refusing a path with '..': {path}")
        if not path.is_absolute():
            return self.project_root / path
        if path.is_relative_to(self.project_root):
            return path
        for src, dst in self.aliases:
            if path.is_relative_to(src):
                return dst / path.relative_to(src)
        parts = path.parts
        hits = [i for i in range(len(parts) - 1) if parts[i:i + 2] == LEGACY_ANCHOR]
        if len(hits) == 1:   # same relocation rule as the 02 notebooks
            return self.project_root.joinpath(*parts[hits[0] + 2:])
        return path

    def stage(self, source, category: str = "data") -> Path:
        """Copy a read-only input to local scratch once (keyed by path, size, mtime)."""
        source = self.resolve(source)
        if not source.exists():
            raise FileNotFoundError(source)
        if not self.stage_data or source.is_relative_to(self.scratch):
            return source
        stat = source.stat()
        tag = stable_hash([str(source), stat.st_size, stat.st_mtime_ns], 12)
        dest = self.scratch / "staged" / category / f"{source.stem}_{tag}{source.suffix}"
        if not dest.exists() or dest.stat().st_size != stat.st_size:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
            shutil.copy2(source, tmp)
            os.replace(tmp, dest)
        return dest


# --------------------------------------------------------------------- context
PROFILES = {"": None, "smoke": "smoke", "pilot": "pilot"}   # profile -> overlay file in configs/
@dataclass
class RunContext:
    study: dict
    recipe: dict
    execution: dict
    data: dict
    env: dict
    run: RunSpec
    profile: str                      # "" (real run) | "smoke" | "pilot"
    paths: Paths
    env_name: str
    overrides: list = field(default_factory=list)

    @property
    def smoke(self) -> bool:
        """True for any test profile (smoke or pilot): never mix these runs with real ones."""
        return bool(self.profile)

    @property
    def run_name(self) -> str:
        return self.run.run_name + (f"_{self.profile.upper()}" if self.profile else "")

    @property
    def run_dir(self) -> Path:
        return self.paths.project_root / "runs" / self.run_name

    @property
    def seeds(self) -> dict:
        return dict(self.run.seeds)

    def science(self) -> dict:
        """Everything that defines the experiment (and nothing about the machine)."""
        return {
            "study": self.study["study"], "arm": self.run.arm, "condition": self.run.condition,
            "complete_k": self.run.complete_k, "rating_only": self.run.rating_only,
            "replicate": self.run.replicate, "seeds": self.seeds, "smoke": self.profile or False,
            "recipe": self.recipe, "data": science_data(self.data),
        }


def science_data(data: dict) -> dict:
    keys = ("source", "dataset_manifest", "trace_condition", "expected", "selection",
            "train_books_limit", "smoke_book_seed")
    return {k: data[k] for k in keys if k in data}


def build_context(study: str, arm: str, replicate: int, *, env: str | None = None,
                  overrides=(), smoke: bool = False, profile: str | None = None) -> RunContext:
    """profile: None/"" for a real run, "smoke" (8 books, toy sizes) or "pilot" (real recipe,
    all books, capped steps). ``smoke=True`` is shorthand for profile="smoke"."""
    profile = profile or ("smoke" if smoke else "")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}, got {profile!r}")
    study_cfg = load_yaml(study if "/" in str(study) else f"study/{study}")
    recipe = load_yaml(study_cfg["recipe"])
    execution = load_yaml(study_cfg["execution"])
    data = load_yaml(study_cfg["data"])
    env_name = env or detect_env()
    env_cfg = load_yaml(f"env/{env_name}")
    if profile:
        overlay = load_yaml(PROFILES[profile])
        recipe = deep_merge(recipe, overlay.get("recipe"))
        execution = deep_merge(execution, overlay.get("execution"))
        data = deep_merge(data, overlay.get("data"))
    layers = {"study": study_cfg, "recipe": recipe, "execution": execution, "data": data, "env": env_cfg}
    parsed = parse_overrides(overrides)
    for key, value in parsed:
        layer, _, rest = key.partition(".")
        if layer not in layers or not rest:
            raise KeyError(f"Override must start with one of {sorted(layers)}: {key}")
        set_dotted(layers[layer], rest, value)
    env_cfg = expand_env(env_cfg)
    limits = (execution.get("limits") or {}).get("max_steps") or {}
    if any(v for v in limits.values()) and not profile:
        raise ValueError("execution.limits.max_steps truncates training; it is allowed only with "
                         "--profile smoke/pilot, never on a real run.")

    recipe_hash = stable_hash({"recipe": recipe, "data": science_data(data), "smoke": profile or False}, 16)
    runs = [r for r in expand(study_cfg, recipe_hash=recipe_hash)
            if r.arm == arm and r.replicate == int(replicate)]
    if not runs:
        arms = sorted({r.arm for r in expand(study_cfg)})
        raise KeyError(f"No run ({arm}, replicate {replicate}) in {study_cfg['study']}. Enabled arms: {arms}")
    return RunContext(study_cfg, recipe, execution, data, env_cfg, runs[0], profile,
                      Paths(env_cfg), env_name, [f"{k}={v}" for k, v in parsed])
