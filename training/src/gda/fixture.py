"""A small synthetic project folder for smoke tests: same layout as the real data, invented books and reviews.

The Goodreads reviews behind the paper cannot be redistributed, so smoke tests run on this fixture
instead. It writes the folder that the training package reads (the dataset manifest, prompts, review
panel, trace condition and human-review embeddings) and the files the evaluation package's panel
builder reads (canonical human reviews, prompts per split). Every number trained or scored on it is
meaningless: it only shows that the code runs end to end.

    python -m gda.fixture --out /content/espot_fixture                  # random unit embeddings (CPU)
    python -m gda.fixture --out /content/espot_fixture --encode         # real Qwen3-Embedding vectors (GPU)

Then train with  --env local  and  GDA_PROJECT_ROOT=/content/espot_fixture  plus
--set data.expected.train_books=<n_train>  (see examples/03_smoke_run.ipynb).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gda.config import stable_hash
from gda.selection import build_uniform_nested_rows

DATASET_REL = "data/goodreads/processed/incomplete_trace_fixed_panel/stratified/K64_visible25_train3000_test750"
SELECTION_REL = "data/goodreads/processed/nested_complete_review_selections/stratified"
FAMILY_FILE = "stratified_K64_train3000_seed20260926_v1.json"
LEGACY_SEED = 20260926
BUDGETS = (32, 16, 8, 4)
REVIEWS_PER_BOOK = 64
EMB_DIM = 1024
ENCODER_ID, ENCODER_REV = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

_ADJ = ["Quiet", "Hidden", "Last", "Silver", "Broken", "Northern", "Paper", "Winter", "Lost", "Distant", "Glass", "Iron"]
_NOUN = ["Lighthouse", "Orchard", "Archive", "River", "Garden", "Station", "Library", "Harbor", "Forest", "Bridge",
         "Observatory", "Kingdom"]
_GENRE = ["mystery", "fantasy", "history", "romance", "young adult", "poetry", "comics", "children"]
_OPEN = {1: ["I could not get into this one.", "This was a real disappointment.", "I gave up halfway."],
         2: ["Not for me, though I see the appeal.", "It had a few good moments.", "I expected more."],
         3: ["A decent read with some flaws.", "It was fine, nothing special.", "Mixed feelings about this one."],
         4: ["I really enjoyed this book.", "A thoughtful and engaging read.", "Better than I expected."],
         5: ["Absolutely loved it.", "One of the best books I read this year.", "I could not put it down."]}
_BODY = ["The characters felt {q} and the pacing was {p}.", "The writing is {q}, and the ending felt {p}.",
         "The setting of the {n} stayed with me; the plot was {p}.", "I found the dialogue {q} and the middle {p}.",
         "The author handles the {g} elements in a {q} way.", "Some chapters were {p}, others {q}."]
_Q = {1: ["flat", "unconvincing", "dull"], 2: ["uneven", "thin", "forced"], 3: ["solid", "average", "uneven"],
      4: ["vivid", "warm", "sharp"], 5: ["wonderful", "moving", "brilliant"]}
_P = {1: ["painfully slow", "confusing"], 2: ["slow", "rushed"], 3: ["steady", "a bit slow"],
      4: ["well judged", "gripping"], 5: ["perfect", "breathtaking"]}


def _book(rng, k):
    title = f"The {rng.choice(_ADJ)} {rng.choice(_NOUN)}"
    genre = str(rng.choice(_GENRE))
    return {"item_key": f"fixture::work:{100000 + k}", "book_id": f"fx{100000 + k}", "title": title, "genre": genre,
            "author": f"Author {chr(65 + k % 26)}. {['Rivera', 'Okafor', 'Lindqvist', 'Tanaka', 'Moreau'][k % 5]}",
            "year": int(rng.integers(1950, 2017))}


def _prompt(b):
    return (f"Title: {b['title']}\nAuthor(s): {b['author']}\nPublication year: {b['year']}\n"
            f"Publisher: Fixture Press\nDescription: An invented {b['genre']} novel about a {b['title'][4:].lower()}, "
            f"written for software tests only.\n\n### Task\nWrite one review.")


def _review(rng, b, rating):
    parts = [str(rng.choice(_OPEN[rating]))]
    for _ in range(int(rng.integers(1, 4))):
        parts.append(str(rng.choice(_BODY)).format(q=rng.choice(_Q[rating]), p=rng.choice(_P[rating]),
                                                   n=b["title"].split()[-1].lower(), g=b["genre"]))
    return " ".join(parts)


def _encode(texts, device="cuda"):
    from huggingface_hub import snapshot_download
    from gda.reward import RewardEncoder
    path = snapshot_download(ENCODER_ID, revision=ENCODER_REV)
    enc = RewardEncoder(path, dim=EMB_DIM, max_tokens=512, dtype_name="bfloat16", batch_size=64, device=device)
    return enc(list(texts)).astype(np.float16)


def make_fixture(out, n_train=24, n_test=8, seed=0, encode=False) -> dict:
    out = Path(out).resolve()
    ds = out / DATASET_REL
    if (ds / "dataset_manifest.json").exists():
        raise FileExistsError(f"{ds} already has a dataset; delete {out} first")
    rng = np.random.default_rng(seed)
    books = [_book(rng, k) for k in range(n_train + n_test)]
    train_books, test_books = books[:n_train], books[n_train:]

    rows, idx = [], 0
    for split, group in (("train", train_books), ("test", test_books)):
        for b in group:
            probs = rng.dirichlet([1, 1, 2, 4, 5])
            for r in range(REVIEWS_PER_BOOK):
                rating = int(rng.choice(5, p=probs)) + 1
                text = _review(rng, b, rating)
                rows.append({"canonical_row_idx": idx, "item_key": b["item_key"], "book_id": b["book_id"],
                             "split": split, "review_id": f"fx{idx:08d}", "rating": rating, "review_text": text,
                             "review_policy_tokens": int(len(text.split()) * 1.4) + 4, "title": b["title"]})
                idx += 1
    reviews = pd.DataFrame(rows)

    for sub in ("prompts", "canonical", "trace_conditions/full_trace", "embeddings/text_only__qwen3_0p6b__dim1024"):
        (ds / sub).mkdir(parents=True, exist_ok=True)
    cond, emb = ds / "trace_conditions" / "full_trace", ds / "embeddings" / "text_only__qwen3_0p6b__dim1024"

    # prompts: the training reads prompt_contexts_{train,test}; the evaluation reads prompt_{split} and prompt_all
    for split, group in (("train", train_books), ("test", test_books)):
        recs = [{"item_key": b["item_key"], "book_id": b["book_id"], "generation_prompt": _prompt(b)} for b in group]
        for name in (f"prompt_contexts_{split}.jsonl", f"prompt_{split}.jsonl"):
            (ds / "prompts" / name).write_text("".join(json.dumps(r) + "\n" for r in recs))
    with (ds / "prompts" / "prompt_all.jsonl").open("w") as fh:
        for b in books:
            fh.write(json.dumps({"item_key": b["item_key"], "book_id": b["book_id"], "generation_prompt": _prompt(b)}) + "\n")

    reviews.to_parquet(ds / "canonical" / "human_reviews.parquet", index=False)
    train = reviews[reviews["split"] == "train"]
    train.assign(trace_observed=True)[["canonical_row_idx", "item_key", "review_id", "rating", "trace_observed"]] \
        .to_parquet(cond / "train_trace_visibility.parquet", index=False)
    train[["canonical_row_idx", "item_key", "review_id", "rating", "review_text"]] \
        .to_parquet(cond / "train_visible_reviews.parquet", index=False)

    if encode:
        vectors = _encode(reviews["review_text"])
    else:
        v = rng.normal(size=(len(reviews), EMB_DIM))
        vectors = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)
    np.save(emb / "embeddings.float16.npy", vectors)

    (emb / "manifest.json").write_text(json.dumps({
        "model_id": ENCODER_ID, "model_revision": ENCODER_REV, "embedding_shape": list(vectors.shape),
        "embeddings_path": str(emb / "embeddings.float16.npy"), "fixture": True,
        "vectors": "Qwen3-Embedding-0.6B" if encode else "random unit vectors"}, indent=1))
    (cond / "manifest.json").write_text(json.dumps({
        "panel_reviews_per_book": REVIEWS_PER_BOOK, "visible_reviews_per_book": REVIEWS_PER_BOOK,
        "max_review_text_policy_tokens": 512, "same_fixed_panel_for_sft_and_grpo": True,
        "train_trace_visibility_path": str(cond / "train_trace_visibility.parquet"),
        "train_visible_reviews_path": str(cond / "train_visible_reviews.parquet")}, indent=1))
    manifest = {
        "scope_name": "stratified", "fixture": True,
        "stratified_sampling_design": {"fixture": True}, "n_train_items": n_train, "n_test_items": n_test,
        "ready_for_embedding_based_grpo": True, "config_signature": "fixture",
        "canonical_review_fingerprint": stable_hash(reviews[["canonical_row_idx", "review_id"]].values.tolist(), 32),
        "fixed_panel_design": {"max_review_text_policy_tokens": 512},
        "paths": {"dataset_root": str(ds),
                  "prompt_train": str(ds / "prompts" / "prompt_contexts_train.jsonl"),
                  "prompt_test": str(ds / "prompts" / "prompt_contexts_test.jsonl"),
                  "prompt_all": str(ds / "prompts" / "prompt_all.jsonl"),
                  "restricted_full_human_reviews": str(ds / "canonical" / "human_reviews.parquet"),
                  "trace_condition_manifests": {"full_trace": str(cond / "manifest.json")},
                  "embedding_manifests": {"text_only": str(emb / "manifest.json")}}}
    (ds / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1))

    # replicate 1 reads a saved nested review family; write one with the same algorithm and signature
    identity, family_rows = build_uniform_nested_rows(train, BUDGETS, LEGACY_SEED)
    unsigned = {"selection_contract": {"source_review_identities_sha256": stable_hash(identity.values.tolist(), 64)},
                "selected_canonical_rows_by_budget": family_rows,
                "master_identity_columns": ["canonical_row_idx", "item_key", "review_id"]}
    sel = out / SELECTION_REL
    sel.mkdir(parents=True, exist_ok=True)
    (sel / FAMILY_FILE).write_text(json.dumps({**unsigned, "nested_family_fingerprint": stable_hash(unsigned, 64)}))

    info = {"project_root": str(out), "dataset": str(ds), "train_books": n_train, "test_books": n_test,
            "reviews": len(reviews), "embeddings": "Qwen3-Embedding-0.6B" if encode else "random unit vectors"}
    (out / "FIXTURE.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="folder to create (the project root for --env local)")
    p.add_argument("--train-books", type=int, default=24)
    p.add_argument("--test-books", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encode", action="store_true", help="embed the reviews with Qwen3-Embedding-0.6B (needs a GPU)")
    a = p.parse_args(argv)
    info = make_fixture(a.out, a.train_books, a.test_books, a.seed, a.encode)
    print(json.dumps(info, indent=1))
    print(f"\nTrain on it:  export GDA_PROJECT_ROOT={info['project_root']}\n"
          f"  gda train --env local --smoke --arm complete4 --replicate 1 --stage all "
          f"--set data.expected.train_books={a.train_books}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
