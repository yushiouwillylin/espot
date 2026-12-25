import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from conftest import notebook_functions, synthetic_panel
from gda.config import stable_hash
from gda.selection import audit_nested_rows, build_uniform_nested_rows, restrict

BUDGETS = (32, 16, 8, 4)


def notebook_stable_hash(value, n=20):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:n]


def test_stable_hash_matches_notebook_definition():
    for value in [["a", 1, 2.5], {"b": [1, 2], "a": "x"}, ["uniform_nested_child_sample_pcg64_v1", 20260926, "k", 64, 32]]:
        assert stable_hash(value, 64) == notebook_stable_hash(value, 64)


def test_port_equals_notebook_sampler():
    """Exec the sampler straight out of the nested complete-only 02 notebook and compare."""
    fns = notebook_functions(
        "02_goodreads_stratified_nested_complete_SFT_then_GRPO.ipynb",
        "def build_uniform_nested_rows",
        ["normalize_nested_identity", "build_uniform_nested_rows"],
        {"np": np, "pd": pd, "stable_hash": notebook_stable_hash},
    )
    if not fns:
        pytest.skip("uploaded notebook not available")
    panel = synthetic_panel(n_books=6)
    for seed in (20260926, 7, 123456789):
        _, theirs = fns["build_uniform_nested_rows"](panel, BUDGETS, seed)
        _, ours = build_uniform_nested_rows(panel, BUDGETS, seed)
        assert ours == theirs


def test_nesting_counts_and_determinism():
    panel = synthetic_panel(n_books=5)
    identity, rows = build_uniform_nested_rows(panel, BUDGETS, 11)
    audit_nested_rows(identity, rows, BUDGETS)
    for a, b in zip(BUDGETS, BUDGETS[1:]):
        assert set(rows[str(b)]) <= set(rows[str(a)])
    _, again = build_uniform_nested_rows(panel.sample(frac=1, random_state=3), BUDGETS, 11)
    assert again == rows                       # input row order is irrelevant
    _, other = build_uniform_nested_rows(panel, BUDGETS, 12)
    assert other != rows


def test_subset_of_books_gives_the_same_rows_per_book():
    """Smoke runs restrict the full family to 8 books; per-book seeding makes that exact."""
    panel = synthetic_panel(n_books=5)
    _, full = build_uniform_nested_rows(panel, BUDGETS, 99)
    keep = panel[panel["item_key"].isin(sorted(panel["item_key"].unique())[:2])]
    identity, sub = build_uniform_nested_rows(keep, BUDGETS, 99)
    assert restrict(full, identity) == sub


def test_audit_rejects_broken_families():
    panel = synthetic_panel(n_books=3)
    identity, rows = build_uniform_nested_rows(panel, BUDGETS, 5)
    broken = dict(rows, **{"4": rows["4"][:-1]})
    with pytest.raises(RuntimeError):
        audit_nested_rows(identity, broken, BUDGETS)
    not_nested = dict(rows, **{"8": sorted(set(panel["canonical_row_idx"]) - set(rows["16"]))[:24]})
    with pytest.raises(RuntimeError):
        audit_nested_rows(identity, not_nested, BUDGETS)


def test_study_replicates_draw_independent_nested_selections():
    """The 10 study replicates each get their own nested family; at n = 4 two
    replicates share about 4 * 4 / 64 = 0.25 reviews per book, as independent
    draws should, and within every replicate 4 ⊂ 8 ⊂ 16 ⊂ 32."""
    from pathlib import Path
    from gda.study import expand, load
    cfg = load(Path(__file__).resolve().parents[1] / "configs/study/nested_reps10.yaml")
    seeds = sorted({r.seeds["selection"] for r in expand(cfg) if r.seeds["selection"] is not None})
    assert len(seeds) == 10
    panel = synthetic_panel(n_books=40)
    book_of = dict(zip(panel["canonical_row_idx"], panel["item_key"]))
    families = []
    for seed in seeds:
        identity, rows = build_uniform_nested_rows(panel, BUDGETS, seed)
        audit_nested_rows(identity, rows, BUDGETS)
        for a, b in zip(BUDGETS, BUDGETS[1:]):
            assert set(rows[str(b)]) <= set(rows[str(a)])
        families.append(set(rows["4"]))
    shared = [len(x & y) / 40 for i, x in enumerate(families) for y in families[i + 1:]]
    assert all(s < 1.5 for s in shared) and 0.1 < np.mean(shared) < 0.45
    assert all(len({book_of[r] for r in f}) == 40 for f in families)   # every book gets 4
