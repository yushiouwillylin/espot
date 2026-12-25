"""Configuration: one YAML file (configs/eval.yaml) plus optional --set overrides.

Relative paths are resolved against `project_root`. `project_root` itself may use
${ENV:-default} syntax so the same file works on Colab and on a cluster.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "eval.yaml"

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value, scalars=None):
    """${NAME}: environment variable first, then a top-level scalar config key."""
    scalars = scalars or {}

    def lookup(match):
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if name in scalars:
            return str(scalars[name])
        return default or ""

    if isinstance(value, str):
        return _ENV_RE.sub(lookup, value)
    if isinstance(value, dict):
        return {k: _expand(v, scalars) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, scalars) for v in value]
    return value


def _deep_update(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _parse_override(text):
    key, _, raw = text.partition("=")
    if not key or not _:
        raise ValueError(f"--set expects key.path=value, got {text!r}")
    value = yaml.safe_load(raw)
    # YAML reads 2e-5 as a string; keep numeric-looking strings numeric.
    if isinstance(value, str):
        try:
            value = float(value) if any(c in value for c in ".eE") else int(value)
        except ValueError:
            pass
    node = {}
    cursor = node
    parts = key.split(".")
    for part in parts[:-1]:
        cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value
    return node


class Config(dict):
    """A dict with path helpers. Access sections as cfg['generation'][...]."""

    @property
    def project_root(self) -> Path:
        return Path(self["project_root"]).expanduser()

    def path(self, value) -> Path:
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else self.project_root / path

    def dir(self, key) -> Path:
        return self.path(self["paths"][key])

    @property
    def eval_root(self) -> Path:
        root = self.dir("eval_root")
        return root / "_smoke" if self.get("smoke") else root

    @property
    def panels_dir(self) -> Path:
        root = self.dir("panels_dir")
        return root / "_smoke" if self.get("smoke") else root

    @property
    def scratch_dir(self) -> Path:
        value = self["paths"].get("scratch_dir")
        if value:
            return self.path(value)
        base = os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or "/tmp"
        return Path(base) / "gda_eval_scratch"


def load_config(path=None, overrides=()) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    for text in overrides or ():
        _deep_update(data, _parse_override(text))
    scalars = {k: v for k, v in data.items() if isinstance(v, (str, int, float))}
    scalars = _expand(scalars)
    data = _expand(data, scalars)
    cfg = Config(copy.deepcopy(data))
    cfg["_config_path"] = str(path)
    if cfg.get("smoke"):
        _deep_update(cfg, cfg.get("smoke_overrides", {}))
    return cfg
