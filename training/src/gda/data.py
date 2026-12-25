"""Load the fixed panel from notebook 01's output folder and build one training view.

Files read (all under the 01 dataset folder named by data.dataset_manifest):
  dataset_manifest.json
  prompts/*_train.jsonl, prompts/*_test.jsonl             (item_key, generation_prompt)
  trace_conditions/full_trace/manifest.json
  trace_conditions/full_trace/train_trace_visibility.parquet   (ids + ratings, no text)
  trace_conditions/full_trace/train_visible_reviews.parquet    (text; read only for selected rows)
  embeddings/text_only__.../manifest.json + embeddings.float16.npy
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gda.config import RunContext, stable_hash
from gda.prompts import RatingSchema

FULL_PANEL = 64


def read_jsonl(path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass
class Panel:
    manifest_path: Path
    manifest: dict
    condition_manifest: dict
    embedding_manifest: dict
    prompts: pd.DataFrame          # item_key, generation_prompt (books in scope)
    reviews: pd.DataFrame          # canonical_row_idx, item_key, review_id, rating (books in scope)
    full_reviews: pd.DataFrame     # same, all training books (selection families are built on this)
    texts_path: Path               # staged parquet holding review_text
    embeddings_path: Path          # staged .npy, row i = canonical_row_idx i
    all_train_items: list
    items: list                    # books in scope (a subset in smoke mode)
    test_items_fingerprint: str
    files_read: dict = field(default_factory=dict)


def load_panel(ctx: RunContext, verbose: bool = True) -> Panel:
    d, paths = ctx.data, ctx.paths
    expected = d["expected"]
    manifest_path = paths.resolve(d["dataset_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected.get("stratified") and not manifest.get("stratified_sampling_design"):
        raise RuntimeError("The manifest is not the stratified dataset.")
    if int(manifest.get("n_train_items", -1)) != int(expected["train_books"]):
        raise RuntimeError(f"Expected {expected['train_books']} training books; manifest has {manifest.get('n_train_items')}.")
    if not manifest.get("ready_for_embedding_based_grpo", False):
        raise RuntimeError("01 did not finish the embedding stage (ready_for_embedding_based_grpo is false).")
    cond_path = paths.resolve(manifest["paths"]["trace_condition_manifests"][d["trace_condition"]])
    condition = json.loads(cond_path.read_text(encoding="utf-8"))
    if int(condition["panel_reviews_per_book"]) != FULL_PANEL or int(condition["visible_reviews_per_book"]) != FULL_PANEL:
        raise RuntimeError("Use the full_trace condition: all 64 panel texts must be available to select from.")
    cap = int(condition.get("max_review_text_policy_tokens",
                            manifest.get("fixed_panel_design", {}).get("max_review_text_policy_tokens", -1)))
    if cap != int(expected["review_token_cap"]):
        raise RuntimeError(f"Dataset review cap {cap} != expected {expected['review_token_cap']}.")
    emb_manifest_path = paths.resolve(manifest["paths"]["embedding_manifests"]["text_only"])
    emb_manifest = json.loads(emb_manifest_path.read_text(encoding="utf-8"))

    prompt_path = paths.stage(manifest["paths"]["prompt_train"], "dataset")
    test_path = paths.stage(manifest["paths"]["prompt_test"], "dataset")
    vis_path = paths.stage(condition["train_trace_visibility_path"], "dataset")
    texts_path = paths.stage(condition["train_visible_reviews_path"], "dataset")
    emb_path = paths.stage(emb_manifest["embeddings_path"], "embeddings")

    prompts = pd.DataFrame(read_jsonl(prompt_path))[["item_key", "generation_prompt"]]
    prompts["item_key"] = prompts["item_key"].astype(str)
    test_items = [str(r["item_key"]) for r in read_jsonl(test_path)]
    reviews = pd.read_parquet(vis_path, columns=["canonical_row_idx", "item_key", "review_id", "rating", "trace_observed"])
    reviews = reviews.astype({"canonical_row_idx": np.int64, "item_key": str, "review_id": str, "rating": int})
    validate_panel(prompts, test_items, reviews, int(expected["train_books"]))
    reviews = reviews.drop(columns=["trace_observed"])

    all_items = sorted(prompts["item_key"])
    items = all_items
    limit = d.get("train_books_limit")
    if limit:
        rng = np.random.default_rng(int(d.get("smoke_book_seed", 0)))
        items = sorted(rng.choice(all_items, size=int(limit), replace=False).tolist())
    scope = set(items)
    panel = Panel(
        manifest_path=manifest_path, manifest=manifest, condition_manifest=condition,
        embedding_manifest=emb_manifest,
        prompts=prompts[prompts["item_key"].isin(scope)].reset_index(drop=True),
        reviews=reviews[reviews["item_key"].isin(scope)].reset_index(drop=True),
        full_reviews=reviews, texts_path=texts_path, embeddings_path=emb_path,
        all_train_items=all_items, items=items,
        test_items_fingerprint=stable_hash(sorted(test_items), 64),
        files_read={"dataset_manifest": str(manifest_path), "condition_manifest": str(cond_path),
                    "embedding_manifest": str(emb_manifest_path), "prompts_train": str(prompt_path),
                    "prompts_test": str(test_path), "visibility": str(vis_path),
                    "texts": str(texts_path), "embeddings": str(emb_path)},
    )
    shape = tuple(map(int, emb_manifest["embedding_shape"]))
    if reviews["canonical_row_idx"].max() >= shape[0]:
        raise RuntimeError("A canonical row lies outside the human embedding matrix.")
    if verbose:
        print(f"[data] {len(all_items)} training books, {len(test_items)} test books; "
              f"{len(items)} in scope; {len(panel.reviews)} panel reviews in scope")
    return panel


def validate_panel(prompts, test_items, reviews, expected_books) -> None:
    """The checks from 02 Section 3 that still apply."""
    if len(prompts) != expected_books or prompts["item_key"].duplicated().any():
        raise RuntimeError("Prompt table has the wrong number of books or duplicates.")
    if set(prompts["item_key"]) & set(test_items):
        raise RuntimeError("Training and test books overlap.")
    if set(prompts["item_key"]) != set(reviews["item_key"]):
        raise RuntimeError("Prompt and panel tables cover different books.")
    if reviews["canonical_row_idx"].duplicated().any():
        raise RuntimeError("Duplicate canonical rows in the panel.")
    if not reviews["rating"].between(1, 5).all():
        raise RuntimeError("Ratings must be integers 1-5.")
    if not reviews.groupby("item_key").size().eq(FULL_PANEL).all():
        raise RuntimeError("Every training book must have exactly 64 panel reviews.")
    if "trace_observed" in reviews and not reviews["trace_observed"].astype(bool).all():
        raise RuntimeError("full_trace must expose all 64 texts.")


# ------------------------------------------------------------------ the view
@dataclass
class TrainingView:
    arm: str
    complete_k: int
    rating_only: str
    records: pd.DataFrame                    # canonical_row_idx, item_key, review_id, rating, trace_observed [, review_text]
    rating_probs: dict                       # item -> {label: probability}
    text_rows_by_cell: dict                  # (item, label) -> sorted canonical rows with text
    items: list
    selection: dict = field(default_factory=dict)

    def counts(self) -> pd.DataFrame:
        g = self.records.groupby("item_key")["trace_observed"]
        out = pd.DataFrame({"records": g.size(), "complete": g.sum()})
        out["rating_only"] = out["records"] - out["complete"]
        return out.groupby(list(out.columns)).size().rename("books").reset_index()

    def book(self, item_key: str) -> pd.DataFrame:
        return self.records[self.records["item_key"] == item_key].sort_values("canonical_row_idx")


def build_view(reviews: pd.DataFrame, items: list, complete_rows, complete_k: int, rating_only: str,
               rs: RatingSchema, arm: str = "", selection: dict | None = None) -> TrainingView:
    """Pure function: which records train, which carry text, and the GRPO targets.

    complete  (rating_only='none'): n complete records; rating target = those n ratings.
    incomplete(rating_only='all') : n complete + (64 - n) rating-only; rating target = all 64.
    """
    scope = reviews[reviews["item_key"].isin(set(items))].copy()
    if complete_k == FULL_PANEL:
        chosen = set(scope["canonical_row_idx"].astype(int))
    else:
        chosen = set(map(int, complete_rows))
    scope["trace_observed"] = scope["canonical_row_idx"].isin(chosen)
    if rating_only == "none":
        records = scope[scope["trace_observed"]].copy()
    elif rating_only == "all":
        records = scope.copy()
    else:
        raise ValueError(f"rating_only must be 'none' or 'all', got {rating_only!r}")
    per_book = records.groupby("item_key")["trace_observed"].agg(["size", "sum"])
    if per_book["sum"].ne(complete_k).any() or len(per_book) != len(items):
        raise RuntimeError(f"Every book must have exactly {complete_k} complete records.")
    expected_records = complete_k if rating_only == "none" else FULL_PANEL
    if per_book["size"].ne(expected_records).any():
        raise RuntimeError(f"Every book must have exactly {expected_records} training records.")

    records["rating_key"] = records["rating"].map(rs.key)
    counts = records.groupby(["item_key", "rating_key"]).size()
    rating_probs = {}
    for item in items:
        total = float(counts.loc[item].sum())
        rating_probs[item] = {str(lab): float(counts.get((item, str(lab)), 0)) / total for lab in rs.labels}
    text_rows = {}
    complete = records[records["trace_observed"]]
    for (item, key), group in complete.groupby(["item_key", "rating_key"]):
        text_rows[(str(item), str(key))] = np.sort(group["canonical_row_idx"].to_numpy(np.int64))
    records = records.drop(columns=["rating_key"]).sort_values(["item_key", "canonical_row_idx"]).reset_index(drop=True)
    return TrainingView(arm, int(complete_k), rating_only, records, rating_probs, text_rows, list(items), selection or {})


def attach_texts(view: TrainingView, texts_path: Path) -> TrainingView:
    """Read review text ONLY for complete records; rating-only rows never receive text."""
    rows = view.records.loc[view.records["trace_observed"], "canonical_row_idx"].astype(int).tolist()
    texts = pd.read_parquet(texts_path, columns=["canonical_row_idx", "item_key", "rating", "review_text"],
                            filters=[("canonical_row_idx", "in", rows)])
    texts = texts.astype({"canonical_row_idx": np.int64, "item_key": str, "rating": int})
    if set(texts["canonical_row_idx"]) != set(rows) or texts["canonical_row_idx"].duplicated().any():
        raise RuntimeError("Text table does not contain exactly the selected complete rows.")
    merged = view.records.merge(texts[["canonical_row_idx", "item_key", "rating", "review_text"]],
                                on="canonical_row_idx", how="left", suffixes=("", "_text"), validate="one_to_one")
    observed = merged["trace_observed"]
    if (merged.loc[observed, "item_key"] != merged.loc[observed, "item_key_text"]).any() or \
       (merged.loc[observed, "rating"] != merged.loc[observed, "rating_text"]).any():
        raise RuntimeError("Text table book/rating metadata disagree with the panel.")
    if not merged.loc[observed, "review_text"].map(lambda t: isinstance(t, str) and bool(t.strip())).all():
        raise RuntimeError("A selected review text is missing or empty.")
    if merged.loc[~observed, "review_text"].notna().any():
        raise RuntimeError("Hidden review text leaked into rating-only records.")
    view.records = merged.drop(columns=["item_key_text", "rating_text"])
    return view


def panel_source_files(ctx: RunContext) -> list[Path]:
    """The original (unstaged) files training reads: what `gda bundle` ships to a cluster."""
    d, paths = ctx.data, ctx.paths
    manifest_path = paths.resolve(d["dataset_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cond_path = paths.resolve(manifest["paths"]["trace_condition_manifests"][d["trace_condition"]])
    condition = json.loads(cond_path.read_text(encoding="utf-8"))
    emb_manifest_path = paths.resolve(manifest["paths"]["embedding_manifests"]["text_only"])
    emb_manifest = json.loads(emb_manifest_path.read_text(encoding="utf-8"))
    sel = d["selection"]
    files = [manifest_path, cond_path, emb_manifest_path,
             paths.resolve(manifest["paths"]["prompt_train"]), paths.resolve(manifest["paths"]["prompt_test"]),
             paths.resolve(condition["train_trace_visibility_path"]),
             paths.resolve(condition["train_visible_reviews_path"]),
             paths.resolve(emb_manifest["embeddings_path"]),
             paths.resolve(Path(sel["root"]) / sel["legacy_family_file"])]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"Panel files missing: {missing}")
    return files


def panel_reference(reviews: pd.DataFrame, items, rs: RatingSchema) -> tuple[dict, dict]:
    """Rating distribution and same-rating review rows of the FULL 64-review panel per book.

    Used only for training diagnostics: every arm is measured against the same reference, so
    the curves of full64 / complete32 / ... / complete4 are comparable (the reward itself uses
    each arm's own target)."""
    scope = reviews[reviews["item_key"].isin(set(map(str, items)))].copy()
    scope["rating_key"] = scope["rating"].map(rs.key)
    probs, rows = {}, {}
    for item, group in scope.groupby("item_key"):
        shares = group["rating_key"].value_counts(normalize=True)
        probs[str(item)] = {str(lab): float(shares.get(str(lab), 0.0)) for lab in rs.labels}
        for key, cell in group.groupby("rating_key"):
            rows[(str(item), str(key))] = np.sort(cell["canonical_row_idx"].to_numpy(np.int64))
    return probs, rows
