"""Frozen evaluation panels: books + human reviews (+ human-side features).

`build_panel` (CPU) reads a notebook-01 dataset folder and writes a compact,
self-contained panel folder. `freeze_panel` (GPU) adds human-side features,
kernel bandwidths, a human split-half baseline and the Qwen consistency check.
A panel never changes after it is frozen; every scored run records its hash.
"""

from __future__ import annotations

import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .common import (clean_text, file_sha256, json_dump, json_load, log, read_jsonl, read_table,
                     stable_hash, write_table)
from .schema import get_schema, render_chat_prompt

HUMAN_COLUMNS = ["canonical_row_idx", "item_key", "split", "rating", "review_text", "review_policy_tokens"]
FEATURE_STACK = ("torch", "transformers")   # packages that change embedding values


# ------------------------------------------------------------ path handling
def _project_suffix(value):
    parts = Path(str(value)).parts
    for i in range(len(parts) - 1):
        if parts[i:i + 2] == ("data", "goodreads"):
            return Path(*parts[i:])
    for anchor in ("runs", "base_models", "eval_results", ".cache"):
        if anchor in parts:
            return Path(*parts[parts.index(anchor):])
    return None


def resolve_recorded(cfg, value, manifest_path, manifest):
    """Rebase a path recorded by notebook 01 (often /content/drive/MyDrive/...) to here."""
    path = Path(str(value))
    candidates = []
    root = Path(manifest_path).parent
    old_root = manifest.get("paths", {}).get("dataset_root")
    if path.is_absolute() and old_root and str(path).startswith(str(old_root)):
        candidates.append(root / Path(str(path)[len(str(old_root)):].lstrip("/")))
    tail = _project_suffix(path)
    if tail is not None:
        candidates.append(cfg.project_root / tail)
    if not path.is_absolute():
        candidates += [root / path, cfg.project_root / path]
    candidates.append(path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing file recorded in {manifest_path}: {value}\nTried: "
                            + ", ".join(map(str, candidates)))


def load_manifest(cfg, dataset_dir):
    folder = cfg.path(dataset_dir)
    path = folder / "dataset_manifest.json"
    if not path.is_file():
        pointer = folder / "latest_fixed_panel_dataset.json"
        if pointer.is_file():
            payload = json_load(pointer)
            path = resolve_recorded(cfg, payload["dataset_manifest"], pointer, {})
        else:
            raise FileNotFoundError(f"No dataset_manifest.json in {folder}")
    return path, json_load(path)


def review_token_cap(manifest):
    cap = (manifest.get("fixed_panel_design", {}).get("max_review_text_policy_tokens")
           or manifest.get("cleaning_and_scope", {}).get("max_review_text_policy_tokens")
           or manifest.get("config", {}).get("panel", {}).get("max_review_text_tokens"))
    if cap is None:
        raise RuntimeError("The dataset manifest does not record max_review_text_policy_tokens.")
    return int(cap)


# ------------------------------------------------------------ selection
def hash_subset(items, n, seed, genre, split):
    """notebook 03 `prepared_subset_v1`: stable hash order, independent of row order."""
    ordered = sorted(items, key=lambda item: (
        stable_hash(["prepared_subset_v1", int(seed), str(genre), str(split), item], n=64), item))
    return sorted(ordered[:int(n)])


def select_items(cfg, name, panel_cfg, eligible, split):
    """`split` is the pool label that enters the hash ("test" for the stratified fallback, as in 03)."""
    sel = dict(panel_cfg.get("selection", {"mode": "all"}))
    mode = sel.get("mode", "all")
    record = {"mode": mode}
    if mode in {"import", "import_glob"}:
        pattern = str(cfg.path(sel["path"]))
        matches = sorted(glob.glob(pattern)) if mode == "import_glob" else ([pattern] if Path(pattern).is_file() else [])
        if matches:
            lock = json_load(matches[0])
            items = [str(x) for x in lock["item_keys"]]
            missing = sorted(set(items) - set(eligible))
            if missing:
                raise RuntimeError(f"{name}: {len(missing)} imported books are not eligible in this dataset "
                                   f"(e.g. {missing[:3]}). Wrong dataset folder for this panel?")
            record.update(source=matches[0], source_sha256=file_sha256(matches[0]),
                          imported_hashes={k: lock.get(k) for k in
                                           ("selected_items_hash", "prompt_text_hash", "human_panel_hash")})
            return sorted(items), record
        fallback = sel.get("fallback")
        if not fallback:
            raise FileNotFoundError(f"{name}: no selected_books.json at {pattern} and no fallback.")
        log(f"{name}: no panel to import at {pattern}; using fallback {fallback}")
        record["import_missing"] = pattern
        sel, mode = dict(fallback), fallback.get("mode", "all")
        record["mode"] = mode
    if mode == "all":
        return sorted(eligible), record
    if mode == "hash_subset":
        n = int(sel["n"])
        if n > len(eligible) and not sel.get("allow_fewer"):
            raise ValueError(f"{name}: requested {n} books, only {len(eligible)} eligible "
                             "(set selection.allow_fewer: true to take them all).")
        take = min(n, len(eligible))
        record.update(n_requested=n, n=take, n_eligible=len(eligible), pool_short=take < n,
                      seed=int(sel.get("seed", 123)), genre_key=sel.get("genre_key", name), pool_label=split)
        if take < n:
            log(f"{name}: only {len(eligible)} eligible books (< {n}); the panel uses all of them")
        return hash_subset(eligible, take, record["seed"], record["genre_key"], split), record
    raise ValueError(f"Unknown selection mode {mode}")


# ------------------------------------------------------------ pools and training-set exclusion
def prompt_splits(manifest):
    return sorted(k[len("prompt_"):] for k, v in manifest.get("paths", {}).items()
                  if k.startswith("prompt_") and isinstance(v, str))


def resolve_pool_splits(manifest, pool_splits):
    """"all" = every prompt_<split> file except prompt_all (prompt_all only if it is the only one)."""
    available = prompt_splits(manifest)
    if pool_splits in (None, "all"):
        splits = [s for s in available if s != "all"] or (["all"] if "all" in available else [])
    else:
        splits = [pool_splits] if isinstance(pool_splits, str) else [str(s) for s in pool_splits]
    missing = [s for s in splits if s not in available]
    if not splits or missing:
        raise RuntimeError(f"prompt splits {missing or splits} not in the dataset manifest (has {available})")
    return splits


def read_prompts(cfg, manifest_path, manifest, splits):
    frames = []
    for split in splits:
        frame = pd.DataFrame(read_jsonl(resolve_recorded(cfg, manifest["paths"][f"prompt_{split}"],
                                                         manifest_path, manifest)))
        if frame.empty or not {"item_key", "generation_prompt"} <= set(frame):
            raise RuntimeError(f"{manifest_path}: prompt_{split} lacks item_key/generation_prompt")
        frame["item_key"] = frame["item_key"].astype(str)
        frame["pool_split"] = split
        frames.append(frame)
    pool = pd.concat(frames, ignore_index=True)
    dup = pool["item_key"].duplicated(keep=False)
    if dup.any():
        raise RuntimeError(f"{manifest_path}: {int(dup.sum())} prompt rows share an item_key across {splits}")
    # Pooled splits must use one prompt template (same section headers), or books would be
    # prompted differently depending on the split they came from.
    signatures = {split: prompt_signature(g["generation_prompt"]) for split, g in pool.groupby("pool_split")}
    if len(set(signatures.values())) > 1:
        raise RuntimeError(f"{manifest_path}: prompt templates differ between pooled splits: {signatures}")
    return pool


def prompt_signature(prompts, share=0.9):
    """Markdown header lines ('## Task' ...) present in at least `share` of a split's prompts.

    The threshold ignores occasional '#' lines inside quoted review text.
    """
    from collections import Counter
    counts, n = Counter(), 0
    for text in prompts:
        n += 1
        counts.update({line.strip() for line in str(text).splitlines()
                       if line.startswith("#") and line.lstrip("#").startswith(" ")})
    return tuple(sorted(h for h, c in counts.items() if c >= share * n))


def _ids(series):
    values = series.astype("string").str.strip()
    return values.where(~values.isin(["", "0", "nan", "None", "<NA>"]))


def overlap_mask(frame, ref):
    """True where a book matches the reference by item_key, book_id or work_id."""
    masks = {"item_key": frame["item_key"].astype(str).isin(set(ref["item_key"].astype(str))).to_numpy()}
    complete = {}
    for col in ("book_id", "work_id"):
        if col in frame and col in ref:
            target, source = _ids(frame[col]), _ids(ref[col])
            masks[col] = np.asarray(target.isin(set(source.dropna())).fillna(False), dtype=bool)
            complete[col] = bool(target.notna().all() and source.notna().all())
        else:
            complete[col] = False
    total = np.logical_or.reduce(list(masks.values()))
    return total, {k: int(v.sum()) for k, v in masks.items()}, complete


def reference_books(cfg, dataset, splits=None):
    """Books listed in `splits` (None = every prompt split) of a reference dataset."""
    path, manifest = load_manifest(cfg, dataset)
    names = [s for s in prompt_splits(manifest) if s != "all"] if splits is None else [str(s) for s in splits]
    frames = []
    for split in names:
        value = manifest.get("paths", {}).get(f"prompt_{split}")
        if not isinstance(value, str):
            raise RuntimeError(f"Cannot verify overlap: {path} has no prompt_{split}")
        frames.append(pd.DataFrame(read_jsonl(resolve_recorded(cfg, value, path, manifest))))
    frames = [f for f in frames if not f.empty and "item_key" in f]
    if not frames:
        raise RuntimeError(f"Cannot verify overlap: no reference prompts in {path} ({names})")
    ref = pd.concat(frames, ignore_index=True).drop_duplicates("item_key")
    ref["item_key"] = ref["item_key"].astype(str)
    return ref, path, names


def exclude_reference(cfg, frame, dataset, splits, label):
    ref, path, names = reference_books(cfg, dataset, splits)
    mask, by_key, complete = overlap_mask(frame, ref)
    audit = {"label": label, "reference_manifest": str(path), "reference_splits": names,
             "reference_books": int(len(ref)), "candidate_books": int(len(frame)),
             "excluded_books": int(mask.sum()), "matched_by": by_key, "id_columns_complete": complete}
    return frame.loc[~mask].copy(), audit, ref


def training_reference(cfg):
    ref = dict(cfg.get("training_reference") or {})
    if not ref:
        return None
    if "dataset" not in ref:
        ref["dataset"] = cfg["panels"][ref.get("panel", "stratified")]["dataset"]
    ref.setdefault("splits", ["train"])
    return ref


def in_domain_exclusion(cfg, prompt_df, in_domain_dataset):
    """Legacy notebook-03 rule: drop books found in ANY split of the in-domain dataset."""
    kept, audit, _ = exclude_reference(cfg, prompt_df, in_domain_dataset, None, "in_domain_all_splits")
    return kept, audit


# ------------------------------------------------------------ build
def policy_tokenizer(cfg):
    from transformers import AutoTokenizer

    from .models import resolve_model_path
    base = cfg["base_model"]
    path = resolve_model_path(cfg, base["id"], base.get("local_dir"), base.get("revision"))
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True,
                                        trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, path


def panel_dir(cfg, name) -> Path:
    return cfg.panels_dir / name


def build_panel(cfg, name, tokenizer=None, overwrite=False):
    panel_cfg = cfg["panels"][name]
    out = panel_dir(cfg, name)
    if (out / "panel.json").is_file() and not overwrite:
        log(f"{name}: panel exists ({out}); pass --overwrite to rebuild")
        return json_load(out / "panel.json")
    if tokenizer is None:
        tokenizer, _ = policy_tokenizer(cfg)
    manifest_path, manifest = load_manifest(cfg, panel_cfg["dataset"])
    splits = resolve_pool_splits(manifest, panel_cfg.get("pool_splits", panel_cfg.get("split", "test")))
    pool_label = "+".join(splits)
    scope = manifest.get("scope_name")
    rating_mode = cfg.get("rating_mode", "grouped_3")
    schema = get_schema(rating_mode)
    cap = review_token_cap(manifest)

    prompts = read_prompts(cfg, manifest_path, manifest, splits)
    pool_size = int(len(prompts))
    # Every panel excludes the books the policies were trained on (stratified train split),
    # matched by item_key, book_id and work_id. The selected books are re-checked below.
    train_ref = training_reference(cfg)
    train_audit, train_books = None, None
    if train_ref:
        prompts, train_audit, train_books = exclude_reference(cfg, prompts, train_ref["dataset"],
                                                              train_ref["splits"], "training_books")
    ood = None
    if panel_cfg.get("exclude_in_domain"):  # optional, stricter notebook-03 rule
        prompts, ood = in_domain_exclusion(cfg, prompts, cfg["panels"][panel_cfg["exclude_in_domain"]]["dataset"])
    items, selection = select_items(cfg, name, panel_cfg, prompts["item_key"].tolist(), pool_label)
    if cfg.get("smoke"):
        items = items[: int(cfg.get("smoke_books", 3))]
        selection["smoke_prefix"] = len(items)
    books = prompts.set_index("item_key", drop=False).loc[items].reset_index(drop=True)
    if train_books is not None:
        leaked = int(overlap_mask(books, train_books)[0].sum())
        if leaked:
            raise RuntimeError(f"{name}: {leaked} selected books overlap the training books")
        train_audit["selected_books_overlapping"] = 0

    human_path = resolve_recorded(cfg, manifest["paths"]["restricted_full_human_reviews"], manifest_path, manifest)
    human = read_table(human_path)
    human = human[human["item_key"].astype(str).isin(set(items))].copy()
    human = human[[c for c in HUMAN_COLUMNS if c in human] + [c for c in ("title",) if c in human]]
    human["item_key"] = human["item_key"].astype(str)
    split_mismatch = 0
    if "split" in human:
        book_split = dict(zip(books["item_key"], books["pool_split"]))
        split_mismatch = int((human["split"].astype(str) != human["item_key"].map(book_split)).sum())
        if split_mismatch and pool_label != "all":
            log(f"WARNING {name}: {split_mismatch} human rows carry a split label different from their prompt file")
    human["rating"] = human["rating"].astype(int)
    human["review_text"] = human["review_text"].map(clean_text)
    human["review_policy_tokens"] = human["review_policy_tokens"].astype(int)
    human["rating_target"] = human["rating"].map(schema.exact_rating_to_target_key)
    human = human.sort_values(["item_key", "canonical_row_idx"]).reset_index(drop=True)
    counts = human.groupby("item_key").size()
    expected = int(cfg.get("human_reviews_per_book", 64))
    if set(counts.index) != set(items) or not counts.eq(expected).all():
        raise RuntimeError(f"{name}: expected {expected} human reviews for every book; "
                           f"found {counts.min()}-{counts.max()} over {len(counts)}/{len(items)} books")
    if human["canonical_row_idx"].duplicated().any():
        raise RuntimeError(f"{name}: duplicate canonical rows")
    if int(human["review_policy_tokens"].max()) > cap:
        raise RuntimeError(f"{name}: human reviews exceed the {cap}-token support")

    books["chat_prompt"] = [render_chat_prompt(tokenizer, schema, p) for p in books["generation_prompt"]]
    books["prompt_tokens"] = [len(tokenizer.encode(p, add_special_tokens=False)) for p in books["chat_prompt"]]
    limit = int(cfg["vllm"]["max_model_len"]) - int(cfg["generation"]["max_new_tokens"])
    if int(books["prompt_tokens"].max()) > limit:
        raise RuntimeError(f"{name}: longest prompt {books['prompt_tokens'].max()} > {limit} tokens")
    keep = [c for c in ["item_key", "book_id", "work_id", "title", "genre", "pool_split", "generation_prompt",
                        "chat_prompt", "prompt_tokens"] if c in books]
    books = books[keep]

    hashes = {
        "selected_items_hash": stable_hash(sorted(items), n=32),
        "prompt_text_hash": stable_hash([(i, p) for i, p in sorted(zip(books["item_key"], books["chat_prompt"]))], n=32),
        "human_panel_hash": stable_hash(human.sort_values("canonical_row_idx")[[
            "canonical_row_idx", "item_key", "rating", "review_text", "review_policy_tokens"]].to_dict("records"), n=32),
    }
    if selection.get("imported_hashes"):
        selection["matches_import"] = {k: (v == hashes[k]) for k, v in selection["imported_hashes"].items() if v}
        for key, ok in selection["matches_import"].items():
            if not ok:
                log(f"WARNING {name}: {key} differs from the imported panel ({key} recomputed here).")
    out.mkdir(parents=True, exist_ok=True)
    write_table(books, out / "books.parquet")
    write_table(human, out / "human_reviews.parquet")
    ref_panel = (cfg.get("training_reference") or {}).get("panel", "stratified")
    payload = {
        "panel": name, "schema_version": "gda_eval_panel_v2", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_manifest": str(manifest_path), "dataset_scope": scope,
        "canonical_review_fingerprint": manifest.get("canonical_review_fingerprint"),
        "in_domain": name == ref_panel,
        "pool_splits": splits, "split": pool_label, "pool_books": pool_size, "eligible_books": int(len(prompts)),
        "selected_by_split": {str(k): int(v) for k, v in books["pool_split"].value_counts().sort_index().items()},
        "rating_mode": rating_mode, "max_review_text_tokens": cap,
        "n_books": len(items), "n_human_reviews": int(len(human)), "human_reviews_per_book": expected,
        "selection": selection, "training_overlap": train_audit, "ood_audit": ood,
        "human_split_label_mismatch": split_mismatch,
        "prompt_template_headers": list(prompt_signature(books["generation_prompt"])), **hashes,
        "max_prompt_tokens": int(books["prompt_tokens"].max()),
        "embedding_manifest_01": manifest.get("paths", {}).get("embedding_manifests", {}).get("text_only"),
        "smoke": bool(cfg.get("smoke")),
    }
    payload["panel_hash"] = stable_hash({k: payload[k] for k in ["selected_items_hash", "prompt_text_hash",
                                                                 "human_panel_hash", "rating_mode", "split"]}, n=16)
    json_dump(payload, out / "panel.json")
    log(f"{name}: {len(items)} books, {len(human)} human reviews -> {out}")
    return payload


# ------------------------------------------------------------ load
class Panel:
    def __init__(self, cfg, name):
        self.cfg, self.name = cfg, name
        self.dir = panel_dir(cfg, name)
        self.meta = json_load(self.dir / "panel.json")
        if self.meta is None:
            raise FileNotFoundError(f"Panel {name} not built: run `gda-eval panels build --panel {name}`")
        self.books = read_table(self.dir / "books.parquet")
        self.human = read_table(self.dir / "human_reviews.parquet")
        self.schema = get_schema(self.meta["rating_mode"])
        self.items = self.books["item_key"].astype(str).tolist()
        self.human_index = {item: idx.to_numpy() for item, idx in self.human.groupby("item_key").groups.items()}

    @property
    def frozen(self):
        return (self.dir / "features" / "FROZEN.json").is_file()

    def feature(self, name):
        from .common import load_npy
        return load_npy(self.dir / "features" / f"{name}.npy").astype(np.float32)

    def bandwidths(self):
        return {k: float(v["h0"]) for k, v in json_load(self.dir / "features" / "bandwidths.json")["encoders"].items()}


# ------------------------------------------------------------ freeze (GPU)
def freeze_panel(cfg, name, overwrite=False, encode_fn=None):
    """encode_fn(populations, out_paths) replaces GPU inference in tests."""
    from .common import load_npy
    from .features import encode_all, feature_specs

    panel = Panel(cfg, name)
    fdir = panel.dir / "features"
    if (fdir / "FROZEN.json").is_file() and not overwrite:
        log(f"{name}: already frozen")
        return json_load(fdir / "FROZEN.json")
    fdir.mkdir(parents=True, exist_ok=True)
    texts = panel.human["review_text"].tolist()
    paths = {(n, "human"): fdir / f"{n}.npy" for n, _, _ in feature_specs(cfg)}
    from .score import _gpu_name, _versions, check_env_lock
    if encode_fn is None:
        # Human-side features must come from the same software stack as the generated-side
        # features, so freezing is bound to the study's environment lock like any GPU stage.
        check_env_lock(cfg, "features")
        encode_all(cfg, {"human": texts}, paths, skip_existing=not overwrite)
    else:
        encode_fn({"human": texts}, paths)

    # Kernel bandwidths: human-only calibration (or frozen from another panel).
    freeze_from = cfg["metrics"]["bandwidth"].get("freeze_from")
    records = {}
    for enc, spec, kind in feature_specs(cfg):
        if kind != "embedding":
            continue
        if freeze_from:
            other = json_load(panel_dir(cfg, freeze_from) / "features" / "bandwidths.json")
            records[enc] = {**other["encoders"][enc], "frozen_from": freeze_from}
            continue
        vectors = load_npy(fdir / f"{enc}.npy").astype(np.float32)
        by_book = {item: vectors[idx] for item, idx in panel.human_index.items()}
        bw = cfg["metrics"]["bandwidth"]
        h0, n_dist, n_books = M.calibrate_bandwidth(by_book, bw["seed"], bw["max_books"], bw["max_texts"])
        records[enc] = {"h0": h0, "n_distances": n_dist, "n_books": n_books, "encoder_spec": spec}
    json_dump({"rule": "median positive within-book human distance", "encoders": records},
              fdir / "bandwidths.json")

    baseline = human_split_half(cfg, panel, {k: v["h0"] for k, v in records.items()})
    write_table(baseline, fdir / "human_split_half.parquet")
    consistency = qwen_consistency(cfg, panel)
    json_dump(consistency, fdir / "qwen_consistency_vs_01.json")
    specs = {n: {"spec": s, "kind": k} for n, s, k in feature_specs(cfg)}
    frozen = {"panel_hash": panel.meta["panel_hash"], "specs": specs,
              "feature_sha256": {n: file_sha256(fdir / f"{n}.npy") for n in specs},
              "versions": {k: v for k, v in _versions().items() if k in FEATURE_STACK},
              "gpu": _gpu_name() if encode_fn is None else "test",
              "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json_dump(frozen, fdir / "FROZEN.json")
    log(f"{name}: frozen ({len(texts)} human reviews, {len(specs)} evaluators)")
    return frozen


def human_split_half(cfg, panel, bandwidths):
    """Reference floor: the same metrics between two random halves of each book's humans."""
    from .scoring_metrics import marginal_book_metrics

    rng_key = "human_split_half_v1"
    rows = []
    feats = {}
    from .features import feature_specs
    for n, _, _ in feature_specs(cfg):
        feats[n] = panel.feature(n)
    for item, idx in panel.human_index.items():
        order = sorted(idx, key=lambda i: stable_hash([rng_key, int(panel.human.loc[i, "canonical_row_idx"])]))
        a, b = np.asarray(order[: len(order) // 2]), np.asarray(order[len(order) // 2:])
        gen = panel.human.loc[a]
        row = marginal_book_metrics(cfg, panel.schema, gen, panel.human.loc[b],
                                    {n: f[a] for n, f in feats.items()}, {n: f[b] for n, f in feats.items()},
                                    bandwidths)
        rows.append({"item_key": item, **row})
    return pd.DataFrame(rows)


def qwen_consistency(cfg, panel):
    """Compare notebook-01's stored Qwen human vectors with this package's re-encoding."""
    rel = panel.meta.get("embedding_manifest_01")
    if not rel or "reward_qwen" not in cfg["features"]["encoders"]:
        return {"status": "skipped", "reason": "no 01 embedding manifest"}
    try:
        folder = Path(panel.meta["dataset_manifest"]).parent
        if not folder.is_dir() and _project_suffix(folder) is not None:   # built on Colab, frozen here
            folder = cfg.project_root / _project_suffix(folder)
        manifest_path, manifest = load_manifest(cfg, folder)
        emb_manifest_path = resolve_recorded(cfg, rel, manifest_path, manifest)
        emb_manifest = json_load(emb_manifest_path)
        store = resolve_recorded(cfg, emb_manifest["embeddings_path"], emb_manifest_path, emb_manifest)
        old = np.load(store, mmap_mode="r")[panel.human["canonical_row_idx"].astype(int).to_numpy()].astype(np.float32)
    except Exception as exc:
        return {"status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}
    new = panel.feature("reward_qwen")
    cos = (old * new).sum(1) / (np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1))
    l2 = np.linalg.norm(old - new, axis=1)
    rel_dhh = []
    from scipy.spatial.distance import cdist
    for idx in panel.human_index.values():
        a, b = M.off_diagonal_mean(cdist(old[idx], old[idx])), M.off_diagonal_mean(cdist(new[idx], new[idx]))
        rel_dhh.append((a - b) / b)
    return {"status": "ok", "store": str(store), "n_reviews": int(len(new)),
            "cosine_mean": float(cos.mean()), "cosine_min": float(cos.min()),
            "cosine_p01": float(np.quantile(cos, 0.01)), "l2_gap_mean": float(l2.mean()),
            "l2_gap_max": float(l2.max()), "d_hh_relative_diff_mean": float(np.mean(rel_dhh)),
            "d_hh_relative_diff_maxabs": float(np.max(np.abs(rel_dhh))),
            "note": "Scores use the re-encoded vectors; this file only documents the size of the old mismatch."}


# ------------------------------------------------------------ summary (dataset table)
def summarize_panels(cfg, out_dir=None):
    """One row per built panel (paper's evaluation-data table) + pairwise book overlap."""
    rows, books = [], {}
    for name in cfg["panels"]:
        meta = json_load(panel_dir(cfg, name) / "panel.json")
        if meta is None:
            continue
        panel = Panel(cfg, name)
        books[name] = panel.books
        human = panel.human
        sel = meta.get("selection") or {}
        train = meta.get("training_overlap") or {}
        row = {
            "panel": name, "in_domain": meta.get("in_domain"), "dataset_scope": meta.get("dataset_scope"),
            "pool_splits": "+".join(meta.get("pool_splits") or [meta.get("split", "")]),
            "pool_books": meta.get("pool_books"), "training_books_excluded": train.get("excluded_books"),
            "eligible_books": meta.get("eligible_books"), "n_books": meta["n_books"],
            "pool_short": bool(sel.get("pool_short", False)), "selection_mode": sel.get("mode"),
            "n_human_reviews": meta["n_human_reviews"],
            "human_mean_rating": float(human["rating"].mean()),
            "review_tokens_median": float(human["review_policy_tokens"].median()),
            "review_tokens_mean": float(human["review_policy_tokens"].mean()),
            "prompt_tokens_median": float(panel.books["prompt_tokens"].median()),
            "prompt_tokens_max": int(panel.books["prompt_tokens"].max()),
            "panel_hash": meta["panel_hash"], "frozen": panel.frozen,
        }
        for target, share in human["rating_target"].value_counts(normalize=True).sort_index().items():
            row[f"human_share_{target}"] = float(share)
        for split, count in (meta.get("selected_by_split") or {}).items():
            row[f"books_from_{split}"] = count
        if panel.frozen:
            for enc, h0 in panel.bandwidths().items():
                row[f"{enc}.h0"] = h0
        rows.append(row)
    summary = pd.DataFrame(rows)
    pairs = []
    names = list(books)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append({"panel_a": a, "panel_b": b,
                          "shared_books": int(overlap_mask(books[a], books[b])[0].sum())})
    overlap = pd.DataFrame(pairs, columns=["panel_a", "panel_b", "shared_books"])
    if out_dir is not None and not summary.empty:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_dir / "panels_summary.csv", index=False)
        overlap.to_csv(out_dir / "panels_overlap.csv", index=False)
    return summary, overlap
