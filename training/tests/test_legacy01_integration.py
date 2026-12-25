"""A miniature copy of notebook 01's output folder (same layout, same absolute Drive paths
inside the manifests) driven through load_panel -> selection -> training view -> run records.

No pyarrow here, so 'parquet' files are pickles and pd.read_parquet is patched to honor
columns= and filters= the way pyarrow does.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_panel
from gda.config import build_context, stable_hash
from gda.data import load_panel
from gda.pipeline import build_training_view
from gda.prompts import GROUPED_3
from gda.records import write_run_records
from gda.selection import build_uniform_nested_rows, normalize_nested_identity, verify_legacy_family

DRIVE = "/content/drive/MyDrive/Distributional_Alignment/Openended_Text_Exploration"
DS = "data/goodreads/processed/incomplete_trace_fixed_panel/stratified/K64_visible25_train3000_test750"
N_TRAIN, N_TEST = 6, 2


def fake_read_parquet(path, columns=None, filters=None):
    frame = pd.read_pickle(path)
    for col, op, val in filters or []:
        assert op == "in"
        frame = frame[frame[col].isin(set(val))]
    return frame[columns] if columns else frame


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    root = tmp_path / "project"
    ds = root / DS
    (ds / "prompts").mkdir(parents=True)
    cond = ds / "trace_conditions" / "full_trace"
    cond.mkdir(parents=True)
    emb = ds / "embeddings" / "text_only__qwen3_0p6b__dim1024"
    emb.mkdir(parents=True)
    drive = lambda p: f"{DRIVE}/{DS}/{p}"          # 01 stores absolute Colab paths

    panel = synthetic_panel(n_books=N_TRAIN + N_TEST, seed=4)
    items = sorted(panel["item_key"].unique())
    train_items, test_items = items[:N_TRAIN], items[N_TRAIN:]
    train = panel[panel["item_key"].isin(train_items)].copy()
    train["trace_observed"] = True
    train.to_pickle(cond / "train_trace_visibility.parquet")
    train.assign(review_text=[f"review number {i}" for i in train["canonical_row_idx"]]).to_pickle(
        cond / "train_visible_reviews.parquet")
    for name, keys in (("train", train_items), ("test", test_items)):
        with (ds / "prompts" / f"prompt_contexts_{name}.jsonl").open("w") as fh:
            for k in keys:
                fh.write(json.dumps({"item_key": k, "generation_prompt": f"### Book\nTitle: {k}\n\n### Task\nWrite."}) + "\n")
    np.save(emb / "embeddings.float16.npy", np.zeros((len(panel), 1024), dtype=np.float16))
    (emb / "manifest.json").write_text(json.dumps({
        "model_id": "Qwen/Qwen3-Embedding-0.6B", "model_revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "embedding_shape": [len(panel), 1024], "embeddings_path": drive(f"{emb.relative_to(ds)}/embeddings.float16.npy")}))
    (cond / "manifest.json").write_text(json.dumps({
        "panel_reviews_per_book": 64, "visible_reviews_per_book": 64, "max_review_text_policy_tokens": 512,
        "same_fixed_panel_for_sft_and_grpo": True,
        "train_trace_visibility_path": drive("trace_conditions/full_trace/train_trace_visibility.parquet"),
        "train_visible_reviews_path": drive("trace_conditions/full_trace/train_visible_reviews.parquet")}))
    (ds / "dataset_manifest.json").write_text(json.dumps({
        "stratified_sampling_design": {"x": 1}, "n_train_items": N_TRAIN, "ready_for_embedding_based_grpo": True,
        "config_signature": "sig", "canonical_review_fingerprint": "canon",
        "fixed_panel_design": {"max_review_text_policy_tokens": 512},
        "paths": {"prompt_train": drive("prompts/prompt_contexts_train.jsonl"),
                  "prompt_test": drive("prompts/prompt_contexts_test.jsonl"),
                  "trace_condition_manifests": {"full_trace": drive("trace_conditions/full_trace/manifest.json")},
                  "embedding_manifests": {"text_only": drive(f"{emb.relative_to(ds)}/manifest.json")}}}))

    # The legacy family file, signed the way the nested complete 02 notebook signs it.
    identity, rows = build_uniform_nested_rows(train, (32, 16, 8, 4), 20260926)
    unsigned = {"selection_contract": {"source_review_identities_sha256": stable_hash(identity.values.tolist(), 64)},
                "selected_canonical_rows_by_budget": rows,
                "master_identity_columns": ["canonical_row_idx", "item_key", "review_id"]}
    sel = root / "data/goodreads/processed/nested_complete_review_selections/stratified"
    sel.mkdir(parents=True)
    (sel / "stratified_K64_train3000_seed20260926_v1.json").write_text(
        json.dumps({**unsigned, "nested_family_fingerprint": stable_hash(unsigned, 64)}))
    return root, train


def ctx_for(root, arm="complete4", replicate=1, smoke=False):
    over = [f"env.project_root={root}", f"env.scratch={root.parent / 'scratch'}", f"data.expected.train_books={N_TRAIN}"]
    if smoke:
        over.append("data.train_books_limit=3")
    return build_context("nested_reps10", arm, replicate, env="colab", overrides=over, smoke=smoke)


def test_load_select_view_and_records(project):
    root, train = project
    ctx = ctx_for(root)
    panel = load_panel(ctx, verbose=False)
    assert len(panel.items) == N_TRAIN and Path(panel.texts_path).is_relative_to(root.parent / "scratch")
    view = build_training_view(ctx, panel, GROUPED_3)
    assert view.selection["selection_seed"] == 20260926 and "legacy" in view.selection["source"]
    assert len(view.records) == N_TRAIN * 4 and view.records["review_text"].str.startswith("review").all()

    report = verify_legacy_family(ctx, panel.full_reviews)
    assert report["port_reproduces_saved_family"] and report["identity_hash_matches"]

    write_run_records(ctx, panel, view, plan=None)
    contract = json.loads((ctx.run_dir / "run_contract.json").read_text())
    material = contract["experiment_config"]["materialization"]          # the fields notebook 03 reads
    assert material["visible_texts_per_book"] == 4 and material["sft_records_per_book"] == 4
    assert material["visibility_selection"]["complete_reviews_only"] is True
    assert contract["dataset"]["selected_items_fingerprint"] == stable_hash(panel.items, 32)
    write_run_records(ctx, panel, view, plan=None)                       # same science: accepted again


def test_new_replicate_builds_and_caches_its_family(project):
    root, train = project
    ctx = ctx_for(root, replicate=2)
    panel = load_panel(ctx, verbose=False)
    view = build_training_view(ctx, panel, GROUPED_3)
    seed = ctx.seeds["selection"]
    assert seed != 20260926
    cache = root / "selections/stratified_K64_train3000" / f"uniform_nested_seed{seed}.json"
    assert cache.is_file()
    _, expected = build_uniform_nested_rows(train, (32, 16, 8, 4), seed)
    assert set(view.records["canonical_row_idx"]) == set(expected["4"])
    again = build_training_view(ctx, panel, GROUPED_3)                   # second call reads the cache
    assert again.selection["fingerprint"] == view.selection["fingerprint"]


def test_smoke_subset_and_incomplete_switch(project):
    root, _ = project
    ctx = ctx_for(root, smoke=True)
    panel = load_panel(ctx, verbose=False)
    assert len(panel.items) == 3 and len(panel.full_reviews) == N_TRAIN * 64
    view = build_training_view(ctx, panel, GROUPED_3)
    assert len(view.records) == 3 * 4
    on = build_context("nested_reps10", "incomplete4", 1, env="colab", overrides=[
        f"env.project_root={root}", f"env.scratch={root.parent / 'scratch'}",
        f"data.expected.train_books={N_TRAIN}", "study.conditions.incomplete.enabled=true"])
    inc = build_training_view(on, load_panel(on, verbose=False), GROUPED_3)
    assert len(inc.records) == N_TRAIN * 64 and int(inc.records["trace_observed"].sum()) == N_TRAIN * 4


def test_science_mismatch_protects_an_existing_run_folder(project):
    root, _ = project
    ctx = ctx_for(root)
    panel = load_panel(ctx, verbose=False)
    view = build_training_view(ctx, panel, GROUPED_3)
    write_run_records(ctx, panel, view, plan=None)
    science = json.loads((ctx.run_dir / "science.json").read_text())
    science["recipe"]["sft"]["learning_rate"] = 0.5
    (ctx.run_dir / "science.json").write_text(json.dumps(science))
    with pytest.raises(RuntimeError, match="different experiment"):
        write_run_records(ctx, panel, view, plan=None)


def test_identity_normalization_is_order_free(project):
    _, train = project
    a = normalize_nested_identity(train)
    b = normalize_nested_identity(train.sample(frac=1, random_state=1))
    assert a.equals(b)
