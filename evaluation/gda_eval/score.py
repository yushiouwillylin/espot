"""Score one training run (all its checkpoints) on one frozen panel.

Stages (each resumable, each with a marker file):
  generate  vLLM, natural joint outputs, parse, fixed valid sample per book   [GPU]
  ppl       human-review NLL given the human rating                          [GPU]
  features  embeddings + classifier probabilities of the selected reviews     [GPU]
  metrics   per-book metrics, conditional metrics, within-run paired tables   [CPU]

Output layout (eval_root/<panel>/<run_name>/):
  run_info.json, DONE.json
  <ckpt>/generations.parquet        every attempt + parse status + `selected`
  <ckpt>/features/rows.parquet      the scored reviews (item_key, sample_idx, rating_target)
  <ckpt>/features/<evaluator>.npy   aligned with rows.parquet
  <ckpt>/human_nll.parquet          per human review NLL
  <ckpt>/book_metrics.parquet       one row per book
  <ckpt>/conditional.parquet        one row per (book, rating group), unmatched
  paired/paired_marginal.csv        reference vs candidate checkpoint, paired over books
  paired/conditional_matched.parquet, paired/paired_conditional.csv
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import METRIC_CODE_VERSION, __version__
from . import metrics as M
from .common import (deterministic_uint64, file_sha256, json_dump, json_load, load_npy, log, marker_valid,
                     read_table, stable_hash, write_csv, write_marker, write_table)
from .features import feature_specs
from .panel import Panel, policy_tokenizer
from .scoring_metrics import (TEXT_KEYS, conditional_set_metrics, marginal_book_metrics,
                              validity_book_metrics)
from .schema import render_chat_prompt

STAGES = ["generate", "ppl", "features", "metrics"]
GPU_STAGES = {"generate", "ppl", "features"}


def output_dir(cfg, panel_name, run_name) -> Path:
    return cfg.eval_root / panel_name / run_name


def _versions():
    import importlib.metadata as md
    out = {}
    for name in ["vllm", "torch", "transformers", "peft", "numpy", "scipy", "pandas", "pyarrow"]:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def _gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "unknown"


def check_compatible(cfg, run, panel):
    if run.get("rating_mode") and run["rating_mode"] != panel.meta["rating_mode"]:
        raise ValueError(f"{run['run_name']}: rating mode {run['rating_mode']} != panel {panel.meta['rating_mode']}")
    ref_panel = (cfg.get("training_reference") or {}).get("panel", "stratified")
    in_domain = panel.meta.get("in_domain", panel.name == ref_panel)
    fp_run, fp_panel = run.get("dataset_fingerprint"), panel.meta.get("canonical_review_fingerprint")
    if in_domain and fp_run and fp_panel and fp_run != fp_panel:
        message = (f"{run['run_name']}: run_contract dataset fingerprint {fp_run[:12]} differs from the panel's "
                   f"dataset {fp_panel[:12]}. If you are sure the run used this dataset, rerun with "
                   "--set strict_dataset_check=false.")
        if cfg.get("strict_dataset_check", True):
            raise ValueError(message)
        log("WARNING " + message)


def token_length_fn(tokenizer):
    def lengths(texts):
        out = []
        for start in range(0, len(texts), 2048):
            enc = tokenizer(texts[start:start + 2048], add_special_tokens=False, truncation=False,
                            padding=False, return_length=True)
            out.extend(map(int, enc["length"]))
        return np.asarray(out, np.int64)
    return lengths


# ------------------------------------------------------------ stages
def stage_generate(cfg, run, panel, out):
    from .generate import VLLMBackend, generate_checkpoint
    from .models import adapter_rank, weights_sha256

    pending = [(l, p) for l, p in run["checkpoints"].items()
               if not marker_valid(out / l / "GEN_DONE.json", verify_hashes=False)]
    if not pending:
        return
    tokenizer, base_path = policy_tokenizer(cfg)
    rendered = [render_chat_prompt(tokenizer, panel.schema, p) for p in panel.books["generation_prompt"]]
    if rendered != panel.books["chat_prompt"].tolist():
        raise RuntimeError("The policy tokenizer renders prompts differently from the frozen panel.")
    ranks = [adapter_rank(p) for _, p in pending if p]
    rank = max([int(cfg["vllm"].get("max_lora_rank", 64))] + ranks)
    rank = next(r for r in (8, 16, 32, 64, 128, 256, 512) if r >= rank)
    backend = VLLMBackend(cfg, base_path, max_lora_rank=rank, enable_lora=bool(ranks))
    cache = cfg.eval_root / "_weights_sha256_cache.json"
    try:
        for i, (label, path) in enumerate(pending):
            log(f"generate: {run['run_name']} / {label}")
            lora = (f"{run['run_name']}::{label}", i + 1, path) if path else None
            target = out / label / "generations.parquet"
            frame = generate_checkpoint(backend, cfg, panel.schema, panel.books, run["replicate"], target,
                                        token_length_fn(tokenizer), int(panel.meta["max_review_text_tokens"]),
                                        lora=lora, label=label)
            per_book = frame.groupby("item_key")["selected"].sum()
            write_marker(out / label / "GEN_DONE.json", [target], extra={
                "adapter_path": path, "adapter_sha256": weights_sha256(path, adapter=True, cache_file=cache) if path else None,
                "replicate": int(run["replicate"]), "eval_seed": int(cfg["generation"]["eval_seed"]),
                "seed_scheme": "hash(eval_seed, 'joint_v2', replicate, item_key, round)",
                "n_attempts": int(len(frame)), "n_selected": int(frame["selected"].sum()),
                "books_short_of_target": int((per_book < int(cfg["generation"]["valid_per_book"])).sum()),
                "engine": backend.engine_kwargs, "base_path": str(base_path),
                "versions": _versions(), "gpu": _gpu_name()})
    finally:
        backend.close()


def stage_ppl(cfg, run, panel, out):
    from .ppl import PerplexityScorer, build_examples, examples_hash, nll_frame

    if not cfg["ppl"].get("enabled", True):
        return
    pending = [(l, p) for l, p in run["checkpoints"].items()
               if not marker_valid(out / l / "PPL_DONE.json", verify_hashes=False)]
    if not pending:
        return
    tokenizer, base_path = policy_tokenizer(cfg)
    chat = dict(zip(panel.books["item_key"].astype(str), panel.books["chat_prompt"]))
    examples, _ = build_examples(tokenizer, panel.schema, chat, panel.human)
    scorer = PerplexityScorer(cfg, base_path, tokenizer)
    try:
        for label, path in pending:
            log(f"ppl: {run['run_name']} / {label}")
            scorer.use_adapter(label, path)
            sums, info = scorer.score(examples, panel.human["item_key"].astype(str).tolist())
            target = out / label / "human_nll.parquet"
            write_table(nll_frame(panel.human, examples, sums), target)
            write_marker(out / label / "PPL_DONE.json", [target],
                         extra={**info, "examples_hash": examples_hash(examples), "adapter_path": path,
                                "versions": _versions(), "gpu": _gpu_name()})
    finally:
        scorer.close()


def stage_features(cfg, run, panel, out, encode_fn=None):
    from .features import encode_all

    if not panel.frozen:
        raise RuntimeError(f"Panel {panel.name} has no frozen human features: run `gda-eval panels freeze`.")
    frozen = json_load(panel.dir / "features" / "FROZEN.json")
    current = {n: {"spec": s, "kind": k} for n, s, k in feature_specs(cfg)}
    if current != frozen["specs"]:
        raise RuntimeError("Evaluator settings differ from the ones the panel was frozen with.")
    from .panel import FEATURE_STACK
    stack = {k: v for k, v in _versions().items() if k in FEATURE_STACK}
    if frozen.get("versions") is not None and frozen["versions"] != stack:
        message = (f"Panel {panel.name} human features were computed with {frozen['versions']}, this job has "
                   f"{stack}. Score in the environment the panel was frozen in (freeze and score on the same "
                   "machine type and env).")
        if not cfg.get("allow_env_change"):
            raise RuntimeError(message)
        log("WARNING " + message)
    populations, paths, todo = {}, {}, []
    for label in run["checkpoints"]:
        if marker_valid(out / label / "FEAT_DONE.json", verify_hashes=False):
            continue
        gens = read_table(out / label / "generations.parquet")
        sel = gens[gens["selected"]].sort_values(["item_key", "selected_rank"]).reset_index(drop=True)
        fdir = out / label / "features"
        fdir.mkdir(parents=True, exist_ok=True)
        write_table(sel[["item_key", "sample_idx", "selected_rank", "rating_target", "review_text"]],
                    fdir / "rows.parquet")
        populations[label] = sel["review_text"].tolist()
        for name in current:
            paths[(name, label)] = fdir / f"{name}.npy"
        todo.append(label)
    if not todo:
        return
    if encode_fn is None:
        encode_all(cfg, populations, paths)
    else:
        encode_fn(populations, paths)
    for label in todo:
        fdir = out / label / "features"
        files = [fdir / "rows.parquet"] + [fdir / f"{n}.npy" for n in current]
        write_marker(out / label / "FEAT_DONE.json", files)


def _load_ckpt(out, label, names):
    gens = read_table(out / label / "generations.parquet")
    rows = read_table(out / label / "features" / "rows.parquet")
    feats = {n: load_npy(out / label / "features" / f"{n}.npy").astype(np.float32) for n in names}
    for n, f in feats.items():
        if len(f) != len(rows):
            raise RuntimeError(f"{label}/{n}: {len(f)} feature rows for {len(rows)} reviews")
    ppl = read_table(out / label / "human_nll.parquet") if (out / label / "human_nll.parquet").is_file() else None
    return gens, rows, feats, ppl


def stage_metrics(cfg, run, panel, out):
    from .ppl import book_ppl

    names = [n for n, _, _ in feature_specs(cfg)]
    hum_feats = {n: panel.feature(n) for n in names}
    bandwidths = panel.bandwidths()
    mcfg, gcfg = cfg["metrics"], cfg["generation"]
    min_h, min_g = int(mcfg["min_human_per_target"]), int(mcfg["min_generated_per_target"])
    loaded = {}
    for label in run["checkpoints"]:
        gens, rows, feats, ppl = _load_ckpt(out, label, names)
        loaded[label] = (rows, feats)
        row_index = {item: idx.to_numpy() for item, idx in rows.groupby("item_key").groups.items()}
        gen_index = {item: idx.to_numpy() for item, idx in gens.groupby("item_key").groups.items()}
        ppl_books = book_ppl(ppl).set_index("item_key") if ppl is not None else None
        book_rows, cond_rows = [], []
        for item in panel.items:
            gi = row_index.get(item, np.array([], int))
            hi = panel.human_index[item]
            gen, hum = rows.loc[gi], panel.human.loc[hi]
            g_f = {n: f[gi] for n, f in feats.items()}
            h_f = {n: f[hi] for n, f in hum_feats.items()}
            record = {"item_key": item, **validity_book_metrics(gens.loc[gen_index[item]], gcfg["validity_attempts"]),
                      **marginal_book_metrics(cfg, panel.schema, gen, hum, g_f, h_f, bandwidths)}
            if ppl_books is not None:
                p = ppl_books.loc[item]
                record.update({"ppl.mean_review_nll": float(p["mean_review_nll"]),
                               "ppl.nll_token_weighted": float(p["nll_token_weighted"]),
                               "ppl.nll_sum": float(p["nll_sum"]), "ppl.n_tokens": int(p["n_tokens"]),
                               "ppl.n_reviews": int(p["n_reviews"])})
            book_rows.append(record)
            for target in panel.schema.label_keys:
                gt = gi[gen["rating_target"].to_numpy() == target]
                ht = hi[hum["rating_target"].to_numpy() == target]
                cond = {"item_key": item, "rating_target": target, "n_generated": int(len(gt)),
                        "n_human": int(len(ht)), "human_prob": len(ht) / len(hi),
                        "gen_prob": (len(gt) / len(gi)) if len(gi) else np.nan,
                        "evaluable": bool(len(ht) >= min_h and len(gt) >= min_g)}
                if cond["evaluable"]:
                    cond.update(conditional_set_metrics(cfg, {n: f[gt] for n, f in feats.items()},
                                                        {n: f[ht] for n, f in hum_feats.items()}, bandwidths))
                cond_rows.append(cond)
        write_table(pd.DataFrame(book_rows), out / label / "book_metrics.parquet")
        write_table(pd.DataFrame(cond_rows), out / label / "conditional.parquet")
        log(f"metrics: {run['run_name']} / {label} done")
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    if ref in run["checkpoints"] and cand in run["checkpoints"]:
        paired_tables(cfg, run, panel, out, ref, cand, loaded, hum_feats, bandwidths)


# ------------------------------------------------------------ paired (within run)
def metric_direction(column):
    metric = column.split(".", 1)[-1]
    if metric in {"d_gh", "d_gg", "d_hh"}:
        return "component"
    return "lower_is_better"


def paired_metric_columns(frame):
    skip_prefix = ("validity.", "rating.gen_p_", "rating.human_p_", "length.gen_mean")
    skip = {"item_key", "n_generated", "n_human", "ppl.nll_sum", "ppl.n_tokens", "ppl.n_reviews"}
    return [c for c in frame.columns if c not in skip and not c.startswith(skip_prefix)
            and pd.api.types.is_numeric_dtype(frame[c])]


def _paired_rows(ref_frame, cand_frame, columns, scope, extra, seed_base, reps, alpha):
    rows = []
    groups = {}
    for column in columns:
        groups.setdefault(column.split(".", 1)[0], []).append(column)
    for representation, cols in groups.items():
        seed = deterministic_uint64(seed_base, scope, representation, *extra.values()) % (2**32 - 1)
        for result in M.paired_many(ref_frame[cols].to_numpy(float), cand_frame[cols].to_numpy(float),
                                    cols, seed, reps, alpha):
            result["direction"] = metric_direction(result["metric"])
            rows.append({"scope": scope, "representation": representation, **extra, **result})
    return rows


def paired_tables(cfg, run, panel, out, ref, cand, loaded, hum_feats, bandwidths):
    mcfg = cfg["metrics"]
    reps, alpha, seed_base = int(mcfg["bootstrap_reps"]), float(mcfg["alpha"]), int(mcfg["seed"])
    a = read_table(out / ref / "book_metrics.parquet").set_index("item_key").loc[panel.items]
    b = read_table(out / cand / "book_metrics.parquet").set_index("item_key").loc[panel.items]
    columns = [c for c in paired_metric_columns(a.reset_index()) if c in b]
    rows = _paired_rows(a, b, columns, "marginal", {"rating_target": "all"}, seed_base, reps, alpha)
    for row in rows:
        if row["metric"].startswith("ppl.") and row["metric"] != "ppl.nll_sum":
            row["ppl_ratio_candidate_over_reference"] = float(np.exp(row["delta"]))
            row["ppl_ratio_ci_low"], row["ppl_ratio_ci_high"] = float(np.exp(row["ci_low"])), float(np.exp(row["ci_high"]))
    paired = pd.DataFrame(rows)
    paired.insert(0, "candidate", cand)
    paired.insert(0, "reference", ref)
    (out / "paired").mkdir(parents=True, exist_ok=True)
    write_csv(paired, out / "paired" / "paired_marginal.csv")

    # Pairwise-matched rating-conditional comparison (notebook Section 10, within run).
    min_h, min_g = int(mcfg["min_human_per_target"]), int(mcfg["min_generated_per_target"])
    (rows_r, feats_r), (rows_c, feats_c) = loaded[ref], loaded[cand]
    idx_r = {k: v.to_numpy() for k, v in rows_r.groupby(["item_key", "rating_target"]).groups.items()}
    idx_c = {k: v.to_numpy() for k, v in rows_c.groupby(["item_key", "rating_target"]).groups.items()}
    matched = []
    for item in panel.items:
        hi = panel.human_index[item]
        hum = panel.human.loc[hi]
        for target in panel.schema.label_keys:
            ht = hi[hum["rating_target"].to_numpy() == target]
            r_all = idx_r.get((item, target), np.array([], int))
            c_all = idx_c.get((item, target), np.array([], int))
            n_used = min(len(r_all), len(c_all))
            record = {"item_key": item, "rating_target": target, "n_human": int(len(ht)),
                      "human_prob": len(ht) / len(hi), "n_reference_available": int(len(r_all)),
                      "n_candidate_available": int(len(c_all)), "n_used_per_model": int(n_used),
                      "evaluable": bool(len(ht) >= min_h and n_used >= min_g)}
            if record["evaluable"]:
                # rows are sorted by selected_rank within book, so head(n) = first n valid draws
                r_sel = r_all[np.argsort(rows_r.loc[r_all, "selected_rank"].to_numpy(), kind="stable")][:n_used]
                c_sel = c_all[np.argsort(rows_c.loc[c_all, "selected_rank"].to_numpy(), kind="stable")][:n_used]
                h_f = {n: f[ht] for n, f in hum_feats.items()}
                mr = conditional_set_metrics(cfg, {n: f[r_sel] for n, f in feats_r.items()}, h_f, bandwidths)
                mc = conditional_set_metrics(cfg, {n: f[c_sel] for n, f in feats_c.items()}, h_f, bandwidths)
                for key in mr:
                    record[f"reference.{key}"], record[f"candidate.{key}"] = mr[key], mc[key]
            matched.append(record)
    matched = pd.DataFrame(matched)
    write_table(matched, out / "paired" / "conditional_matched.parquet")
    crow = []
    metric_cols = sorted({c.split(".", 1)[1] for c in matched.columns if c.startswith("reference.")})
    for target, group in matched[matched["evaluable"]].groupby("rating_target"):
        ra = group[[f"reference.{m}" for m in metric_cols]].set_axis(metric_cols, axis=1)
        ca = group[[f"candidate.{m}" for m in metric_cols]].set_axis(metric_cols, axis=1)
        crow += _paired_rows(ra, ca, metric_cols, "conditional", {"rating_target": target}, seed_base, reps, alpha)
    # Strict balanced aggregate: books where every rating group is comparable (notebook "all_targets").
    encs = [n for n, _, k in feature_specs(cfg) if k == "embedding"]
    full = matched[matched["evaluable"]].groupby("item_key").filter(
        lambda g: set(g["rating_target"]) == set(panel.schema.label_keys))
    if len(full):
        agg = {}
        for item, g in full.groupby("item_key"):
            w = g["human_prob"].to_numpy(float)
            w = w / w.sum()
            for side in ("reference", "candidate"):
                for enc in encs:
                    v = g[f"{side}.{enc}.energy_distance"].to_numpy(float)
                    agg.setdefault((side, item), {})[f"{enc}.energy_macro"] = float(v.mean())
                    agg[(side, item)][f"{enc}.energy_weighted"] = float(np.sum(w * v))
        items = sorted({i for _, i in agg})
        ra = pd.DataFrame([agg[("reference", i)] for i in items])
        ca = pd.DataFrame([agg[("candidate", i)] for i in items])
        crow += _paired_rows(ra, ca, list(ra.columns), "conditional_all_targets", {"rating_target": "all"},
                             seed_base, reps, alpha)
    paired_c = pd.DataFrame(crow)
    paired_c.insert(0, "candidate", cand)
    paired_c.insert(0, "reference", ref)
    write_csv(paired_c, out / "paired" / "paired_conditional.csv")


# ------------------------------------------------------------ orchestration
def config_fingerprint(cfg):
    keys = ["generation", "features", "metrics", "ppl", "checkpoints", "comparison", "base_model"]
    return stable_hash({k: cfg.get(k) for k in keys}, n=16)


def check_env_lock(cfg, stage):
    """All GPU stages of a study must use the same vllm/torch/transformers/peft versions."""
    if stage not in GPU_STAGES:
        return
    path = cfg.eval_root / "_env_lock.json"
    current = {k: v for k, v in _versions().items() if k in ("vllm", "torch", "transformers", "peft")}
    lock = json_load(path)
    if lock is None:
        json_dump({**current, "gpu_first_seen": _gpu_name(), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}, path)
        return
    diff = {k: (lock.get(k), v) for k, v in current.items() if lock.get(k) != v}
    if diff and not cfg.get("allow_env_change"):
        raise RuntimeError(f"Package versions differ from {path}: {diff}. Reinstall the pinned versions "
                           "(requirements-eval.txt) or set allow_env_change: true deliberately.")
    if lock.get("gpu_first_seen") != _gpu_name():
        log(f"note: GPU {_gpu_name()} differs from the first one used ({lock.get('gpu_first_seen')}); "
            "recorded in each stage marker.")


def run_stage(cfg, run, panel_name, stage):
    check_env_lock(cfg, stage)
    panel = Panel(cfg, panel_name)
    check_compatible(cfg, run, panel)
    out = output_dir(cfg, panel_name, run["run_name"])
    out.mkdir(parents=True, exist_ok=True)
    info = json_load(out / "run_info.json")
    fingerprint = config_fingerprint(cfg)
    if info and (info.get("panel_hash") != panel.meta["panel_hash"] or info.get("config_fingerprint") != fingerprint):
        raise RuntimeError(f"{out} was scored with another panel/config. Use a new eval_root or delete it.")
    if not info:
        json_dump({"run": run, "panel": panel_name, "panel_hash": panel.meta["panel_hash"],
                   "config_fingerprint": fingerprint, "config": {k: cfg.get(k) for k in
                   ["generation", "features", "metrics", "ppl", "checkpoints", "comparison", "base_model"]},
                   "package_version": __version__, "metric_code_version": METRIC_CODE_VERSION,
                   "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}, out / "run_info.json")
    fn = {"generate": stage_generate, "ppl": stage_ppl, "features": stage_features, "metrics": stage_metrics}[stage]
    started, status = time.time(), "failed"
    try:
        fn(cfg, run, panel, out)
        status = "ok"
    finally:
        record_timing(out, stage, time.time() - started, status)
    if stage == "metrics":
        finalize(cfg, run, panel, out)


def record_timing(out, stage, seconds, status):
    """Append-only wall-clock log (includes model loading; reruns of finished stages add ~seconds)."""
    entry = {"stage": stage, "seconds": round(float(seconds), 2), "status": status,
             "at": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": _gpu_name() if stage in GPU_STAGES else "cpu",
             "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}
    with (out / "timings.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def timing_totals(out):
    path = Path(out) / "timings.jsonl"
    totals = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                totals[entry["stage"]] = totals.get(entry["stage"], 0.0) + float(entry["seconds"])
    return totals


def finalize(cfg, run, panel, out):
    files = []
    for label in run["checkpoints"]:
        files += [out / label / n for n in ("generations.parquet", "book_metrics.parquet", "conditional.parquet")]
        if (out / label / "human_nll.parquet").is_file():
            files.append(out / label / "human_nll.parquet")
    files += [p for p in (out / "paired").glob("*") if p.is_file()] if (out / "paired").is_dir() else []
    info = json_load(out / "run_info.json")
    gen_markers = {label: json_load(out / label / "GEN_DONE.json", {}) for label in run["checkpoints"]}
    ppl_markers = {label: json_load(out / label / "PPL_DONE.json", {}) for label in run["checkpoints"]}
    info.update({
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "versions_metrics_stage": _versions(),
        "adapter_sha256": {l: m.get("adapter_sha256") for l, m in gen_markers.items()},
        "generation": {l: {k: m.get(k) for k in ("n_attempts", "n_selected", "books_short_of_target")}
                       for l, m in gen_markers.items()},
        "ppl": {l: {k: m.get(k) for k in ("mode", "parity", "dtype")} for l, m in ppl_markers.items()},
        "seconds_by_stage": timing_totals(out),
    })
    json_dump(info, out / "run_info.json")
    pruned = prune_generated_embeddings(cfg, run, out)
    if pruned:
        info["generated_embeddings_pruned"] = pruned
        json_dump(info, out / "run_info.json")
    write_marker(out / "DONE.json", files + [out / "run_info.json"],
                 extra={"panel": panel.name, "run_name": run["run_name"]})
    log(f"DONE: {out}")


def keep_embeddings(cfg):
    value = (cfg.get("storage") or {}).get("keep_generated_embeddings", True)
    return str(value).strip().lower() not in {"false", "0", "no", "off"}


def prune_generated_embeddings(cfg, run, out):
    """Delete generated-side embedding arrays after scoring when storage requires it.

    Texts (features/rows.parquet), classifier outputs and every metric table stay. FEAT_DONE.json
    is renamed so a later metrics re-run re-encodes the texts instead of failing.
    """
    if keep_embeddings(cfg):
        return []
    removed = []
    kinds = {n: k for n, _, k in feature_specs(cfg)}
    for label in run["checkpoints"]:
        fdir = out / label / "features"
        for name, kind in kinds.items():
            path = fdir / f"{name}.npy"
            if kind == "embedding" and path.is_file():
                path.unlink()
                removed.append(f"{label}/features/{name}.npy")
        marker = out / label / "FEAT_DONE.json"
        if marker.is_file() and removed:
            marker.rename(out / label / "FEAT_PRUNED.json")
    if removed:
        log(f"storage: removed {len(removed)} generated embedding arrays (keep_generated_embeddings=false)")
    return removed


def is_done(cfg, panel_name, run_name):
    return marker_valid(output_dir(cfg, panel_name, run_name) / "DONE.json", verify_hashes=False)


def score(cfg, run, panel_name, stages=None, isolate=True, config_path=None, overrides=()):
    """Run stages; GPU stages run in fresh subprocesses so vLLM and HF never share a process."""
    stages = stages or STAGES
    if is_done(cfg, panel_name, run["run_name"]) and stages == STAGES:
        log(f"skip (done): {panel_name}/{run['run_name']}")
        return
    for stage in stages:
        if isolate and stage in GPU_STAGES:
            cmd = [sys.executable, "-m", "gda_eval.cli"]
            if config_path:
                cmd += ["--config", str(config_path)]
            for item in overrides:
                cmd += ["--set", item]
            if cfg.get("smoke"):
                cmd += ["--smoke"]
            cmd += ["stage", "--stage", stage, "--panel", panel_name]
            cmd += ["--base"] if run["run_name"] == "base" else ["--run-dir", run["run_dir"]]
            log(f"stage {stage}: {' '.join(cmd[-6:])}")
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[1]),
                                                              env.get("PYTHONPATH")]))
            subprocess.run(cmd, check=True, env=env)
        else:
            run_stage(cfg, run, panel_name, stage)
