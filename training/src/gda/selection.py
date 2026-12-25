"""Nested review selections: which n of each book's 64 reviews a training run sees.

``build_uniform_nested_rows`` is a line-for-line port of the sampler in the
nested complete-only 02 notebook. Rebuilding seed 20260926 must reproduce the
saved family file exactly; ``verify_legacy_family`` checks that.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gda.config import RunContext, stable_hash, write_json_atomic

ALGORITHM = "uniform_nested_child_sample_pcg64_v1"


def normalize_nested_identity(identity_table: pd.DataFrame) -> pd.DataFrame:
    identity = identity_table[["canonical_row_idx", "item_key", "review_id"]].copy()
    if identity.empty or identity.isna().any().any():
        raise RuntimeError("The source review identities are empty or contain missing values.")
    identity["canonical_row_idx"] = identity["canonical_row_idx"].astype(np.int64)
    identity["item_key"] = identity["item_key"].astype(str)
    identity["review_id"] = identity["review_id"].astype(str)
    if identity["canonical_row_idx"].duplicated().any():
        raise RuntimeError("Duplicate canonical review rows in the sampling source.")
    if identity.duplicated(["item_key", "review_id"]).any():
        raise RuntimeError("Duplicate review IDs within a training book.")
    # Stable ID order only: no saved visibility rank or rating is consulted.
    return identity.sort_values(["item_key", "review_id"]).reset_index(drop=True)


def build_uniform_nested_rows(identity_table: pd.DataFrame, budgets, selection_seed: int):
    """Sample each child without replacement from its parent; never read ratings."""
    budgets = tuple(int(k) for k in budgets)
    if any(k <= 0 for k in budgets) or any(a <= b for a, b in zip(budgets, budgets[1:])):
        raise ValueError("budgets must be positive and strictly descending.")
    identity = normalize_nested_identity(identity_table)
    selections = {str(k): [] for k in budgets}
    for item, group in identity.groupby("item_key", sort=True):
        parent = group["canonical_row_idx"].to_numpy(dtype=np.int64)
        if len(parent) < budgets[0]:
            raise RuntimeError(f"{item}: only {len(parent)} source reviews for budget {budgets[0]}.")
        for k in budgets:
            stage_seed = int(stable_hash([ALGORITHM, int(selection_seed), str(item), int(len(parent)), int(k)], 64), 16)
            rng = np.random.Generator(np.random.PCG64(stage_seed))
            positions = np.sort(rng.choice(len(parent), size=k, replace=False))
            child = parent[positions]
            selections[str(k)].extend(int(row) for row in child)
            parent = child  # the next budget samples from THIS selected parent
    return identity, {key: sorted(rows) for key, rows in selections.items()}


def audit_nested_rows(identity: pd.DataFrame, selections: dict, budgets) -> None:
    """Fail on wrong per-book counts, duplicates, foreign rows, or non-nesting."""
    if set(selections) != {str(k) for k in budgets}:
        raise RuntimeError("The selection family has the wrong budget keys.")
    items = sorted(identity["item_key"].unique().tolist())
    parent = set(identity["canonical_row_idx"].astype(int))
    for k in budgets:
        rows = selections[str(k)]
        selected = set(rows)
        if len(rows) != len(selected) or not selected.issubset(parent):
            raise RuntimeError(f"Nested selection failed for budget {k}.")
        counts = identity.loc[identity["canonical_row_idx"].isin(selected)].groupby("item_key").size()
        if counts.reindex(items, fill_value=0).ne(int(k)).any():
            raise RuntimeError(f"Not every book has exactly {k} distinct reviews at budget {k}.")
        parent = selected


def restrict(selections: dict, identity: pd.DataFrame) -> dict:
    """Keep only rows of books in ``identity`` (used for smoke subsets)."""
    keep = set(identity["canonical_row_idx"].astype(int))
    return {k: sorted(r for r in rows if r in keep) for k, rows in selections.items()}


def load_legacy_family(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    unsigned = {k: v for k, v in payload.items() if k != "nested_family_fingerprint"}
    if payload.get("nested_family_fingerprint") != stable_hash(unsigned, 64):
        raise RuntimeError(f"Checksum mismatch in {path}; restore the original file.")
    return payload


def verify_legacy_family(ctx: RunContext, reviews: pd.DataFrame) -> dict:
    """Rebuild the legacy seed on the FULL training panel and compare with the saved file."""
    sel = ctx.data["selection"]
    path = ctx.paths.resolve(Path(sel["root"]) / sel["legacy_family_file"])
    payload = load_legacy_family(path)
    budgets = tuple(int(k) for k in sel["budgets"])
    identity, rebuilt = build_uniform_nested_rows(reviews, budgets, int(sel["legacy_seed"]))
    saved = {k: sorted(map(int, v)) for k, v in payload["selected_canonical_rows_by_budget"].items()}
    contract = payload.get("selection_contract", {})
    report = {
        "file": str(path),
        "identity_hash_matches": contract.get("source_review_identities_sha256")
        == stable_hash(identity.values.tolist(), 64),
        "rows_match_by_budget": {k: rebuilt[k] == saved.get(k) for k in rebuilt},
    }
    report["port_reproduces_saved_family"] = all(report["rows_match_by_budget"].values())
    return report


def family_for_seed(ctx: RunContext, reviews: pd.DataFrame, seed: int, *, full_reviews: pd.DataFrame | None = None):
    """Return (rows_by_budget restricted to ``reviews``' books, info dict).

    The legacy seed loads the saved file; any other seed is built with the same
    algorithm on the full panel and cached under <project>/selections/.
    """
    sel = ctx.data["selection"]
    budgets = tuple(int(k) for k in sel["budgets"])
    full = reviews if full_reviews is None else full_reviews
    identity_scope = normalize_nested_identity(reviews)
    if int(seed) == int(sel["legacy_seed"]):
        path = ctx.paths.resolve(Path(sel["root"]) / sel["legacy_family_file"])
        payload = load_legacy_family(path)
        rows = {k: list(map(int, v)) for k, v in payload["selected_canonical_rows_by_budget"].items()}
        fingerprint = payload["nested_family_fingerprint"]
        source = f"saved legacy file {path}"
    else:
        cache = ctx.paths.project_root / sel["new_family_dir"] / f"uniform_nested_seed{int(seed)}.json"
        full_identity = normalize_nested_identity(full)
        identity_hash = stable_hash(full_identity.values.tolist(), 64)
        payload = json.loads(cache.read_text()) if cache.is_file() else None
        if payload is not None and payload.get("source_review_identities_sha256") != identity_hash:
            raise RuntimeError(f"{cache} was built from a different panel; delete it or use another dir.")
        if payload is None:
            _, rows = build_uniform_nested_rows(full, budgets, int(seed))
            payload = {
                "schema": "gda_uniform_nested_family_v1", "algorithm": ALGORITHM,
                "selection_seed": int(seed), "budgets_descending": list(budgets),
                "source_review_identities_sha256": identity_hash,
                "selected_canonical_rows_by_budget": rows,
            }
            payload["fingerprint"] = stable_hash(payload, 64)
            if len(full_identity) == len(identity_scope):   # never cache a smoke subset
                write_json_atomic(payload, cache)
        rows = payload["selected_canonical_rows_by_budget"]
        fingerprint = payload["fingerprint"]
        source = f"built with seed {seed}" + (f", cached at {cache}" if cache.is_file() else "")
    rows = restrict(rows, identity_scope)
    audit_nested_rows(identity_scope, rows, budgets)
    return rows, {"selection_seed": int(seed), "fingerprint": fingerprint, "source": source,
                  "budgets": list(budgets)}
