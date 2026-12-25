"""Small shared utilities: text cleaning, hashing, atomic files, table IO."""

from __future__ import annotations

import errno
import hashlib
import html
import io
import json
import os
import pickle
import re
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Text cleaning: identical to notebook 03 / the training encoder's text_cleaning
# ("html_unescape, <br> -> space, strip tags, collapse whitespace").
# ---------------------------------------------------------------------------
TAG_RE = re.compile(r"<[^>]+>")
BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def clean_text(value) -> str:
    text = html.unescape(str(value or ""))
    text = BR_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def safe_name(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-") or "unnamed"


def safe_model_name(value) -> str:
    return safe_name(str(value).replace("/", "__"))


def stable_hash(value, n: int = 24) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:n]


def deterministic_uint64(*parts) -> int:
    raw = "||".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Atomic writes (Drive/FUSE friendly: fsync is best effort).
# ---------------------------------------------------------------------------
def _flush(handle):
    handle.flush()
    try:
        os.fsync(handle.fileno())
    except OSError as exc:  # some FUSE mounts do not implement fsync
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.ENOTSUP, errno.ENOSYS):
            raise


def atomic_write_bytes(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            _flush(handle)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def json_dump(value, path):
    data = json.dumps(value, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    atomic_write_bytes(path, data)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def json_load(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Tables. Parquet in production. Local tests without pyarrow can set
# GDA_EVAL_TABLE_FALLBACK=pickle; read_table detects either format by content.
# ---------------------------------------------------------------------------
_PICKLE_MAGIC = b"\x80"


def _parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def write_table(frame: pd.DataFrame, path):
    path = Path(path)
    buffer = io.BytesIO()
    if _parquet_available():
        frame.to_parquet(buffer, index=False)
    elif os.environ.get("GDA_EVAL_TABLE_FALLBACK") == "pickle":
        pickle.dump(frame.reset_index(drop=True), buffer, protocol=4)
    else:
        raise RuntimeError("pyarrow is required to write parquet tables (pip install pyarrow).")
    atomic_write_bytes(path, buffer.getvalue())


def read_table(path, columns=None) -> pd.DataFrame:
    path = Path(path)
    with path.open("rb") as handle:
        head = handle.read(1)
    if head == _PICKLE_MAGIC:
        frame = pd.read_pickle(path)
        return frame[columns] if columns else frame
    return pd.read_parquet(path, columns=columns)


def write_csv(frame: pd.DataFrame, path):
    atomic_write_bytes(path, frame.to_csv(index=False).encode("utf-8"))


def save_npy(array: np.ndarray, path):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    atomic_write_bytes(path, buffer.getvalue())


def load_npy(path) -> np.ndarray:
    return np.load(Path(path), allow_pickle=False)


# ---------------------------------------------------------------------------
# Stage markers: a stage is complete only when its marker lists sha256 for
# every output file and those files still match.
# ---------------------------------------------------------------------------
def write_marker(path, files, extra=None):
    path = Path(path)
    root = path.parent
    payload = {"files": {}, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for file in files:
        file = Path(file)
        payload["files"][str(file.relative_to(root))] = file_sha256(file)
    if extra:
        payload.update(extra)
    json_dump(payload, path)


def marker_valid(path, verify_hashes: bool = True) -> bool:
    path = Path(path)
    payload = json_load(path)
    if not payload:
        return False
    for rel, digest in payload.get("files", {}).items():
        file = path.parent / rel
        if not file.is_file():
            return False
        if verify_hashes and file_sha256(file) != digest:
            return False
    return True


class Timer:
    def __init__(self):
        self.records = {}
        self._start = {}

    def start(self, name):
        self._start[name] = time.time()

    def stop(self, name):
        self.records[name] = round(time.time() - self._start.pop(name), 2)
        return self.records[name]


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)
