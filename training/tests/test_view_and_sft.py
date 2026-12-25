import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_panel
from gda.data import attach_texts, build_view
from gda.prompts import GROUPED_3, full_target, metadata_only, rating_only_target_prefix
from gda.selection import build_uniform_nested_rows
from gda.sft import build_sft_rows

BUDGETS = (32, 16, 8, 4)


@pytest.fixture
def panel():
    return synthetic_panel(n_books=4)


def view_for(panel, k, rating_only):
    items = sorted(panel["item_key"].unique())
    _, fam = build_uniform_nested_rows(panel, BUDGETS, 20260926)
    rows = None if k == 64 else fam[str(k)]
    return build_view(panel, items, rows, k, rating_only, GROUPED_3, arm=f"x{k}"), fam


def test_complete_view(panel):
    view, fam = view_for(panel, 4, "none")
    assert len(view.records) == 4 * 4 and view.records["trace_observed"].all()
    assert set(view.records["canonical_row_idx"]) == set(fam["4"])
    for item, probs in view.rating_probs.items():          # rating target = the 4 selected ratings
        sel = view.records[view.records["item_key"] == item]["rating"].map(GROUPED_3.key)
        for label, p in probs.items():
            assert p == pytest.approx((sel == label).mean())
    assert sum(len(v) for v in view.text_rows_by_cell.values()) == 16


def test_incomplete_view_keeps_all_ratings_but_only_selected_text(panel):
    view, fam = view_for(panel, 8, "all")
    assert len(view.records) == 4 * 64
    assert int(view.records["trace_observed"].sum()) == 4 * 8
    for item, probs in view.rating_probs.items():          # rating target = all 64 ratings
        allr = panel[panel["item_key"] == item]["rating"].map(GROUPED_3.key)
        for label, p in probs.items():
            assert p == pytest.approx((allr == label).mean())
    text_rows = {int(r) for rows in view.text_rows_by_cell.values() for r in rows}
    assert text_rows == set(fam["8"])


def test_full64_uses_every_review(panel):
    view, _ = view_for(panel, 64, "none")
    assert len(view.records) == 4 * 64 and view.records["trace_observed"].all()


def test_attach_texts_reads_only_selected_rows(panel, monkeypatch):
    texts = panel.assign(review_text=[f"review {i} text" for i in panel["canonical_row_idx"]])
    requested = {}

    def fake_read_parquet(path, columns=None, filters=None):
        rows = set(filters[0][2])
        requested["rows"] = rows
        return texts[texts["canonical_row_idx"].isin(rows)][columns]

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    view, fam = view_for(panel, 4, "all")
    view = attach_texts(view, "unused.parquet")
    assert requested["rows"] == set(fam["4"])               # hidden prose is never requested
    assert view.records.loc[~view.records["trace_observed"], "review_text"].isna().all()
    assert view.records.loc[view.records["trace_observed"], "review_text"].str.startswith("review").all()


def test_targets_match_notebook_format():
    assert full_target(GROUPED_3, 5, 'Loved it "a lot"') == '{"review_rating_group": "high", "review_text": "Loved it \\"a lot\\""}'
    assert rating_only_target_prefix(GROUPED_3, 2) == '{"review_rating_group": "low", "review_text": "'
    assert metadata_only("### Book\nTitle: X\n\n### Task\nDo it") == "### Book\nTitle: X"


def fake_tokenize(texts):
    return [[(hash(w) % 1000) + 10 for w in t.split()] for t in texts]


def test_sft_rows_mask_prompt_and_eos_only_on_complete(panel):
    view, _ = view_for(panel, 4, "all")
    records = view.records.assign(review_text=np.where(view.records["trace_observed"], "a short review", None))
    prompt_ids = {item: [1, 2, 3, 4, 5] for item in view.items}
    out = build_sft_rows(records, prompt_ids, fake_tokenize, GROUPED_3, eos_id=99, max_length=200, completion_cap=50)
    assert len(out["input_ids"]) == 4 * 64
    for ids, labels, seen in zip(out["input_ids"], out["labels"], out["trace_observed"]):
        assert labels[:5] == [-100] * 5 and ids[:5] == [1, 2, 3, 4, 5]
        assert (labels[-1] == 99) == seen                     # EOS supervised only for complete rows
    with pytest.raises(RuntimeError):
        build_sft_rows(records, prompt_ids, fake_tokenize, GROUPED_3, eos_id=99, max_length=8, completion_cap=50)
