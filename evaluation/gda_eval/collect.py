"""Gather every finished run into tidy tables under eval_root/_collected/.

Only metric tables are read (never embeddings), so this runs on a laptop in seconds.

Tables (all CSV unless noted):
  runs.csv                      one row per scored (panel, run)
  book_metrics.parquet          one row per (panel, run, checkpoint, book), all metrics (wide)
  run_summary.csv               mean over books per (panel, run, checkpoint) + PPL aggregates
  seed_summary.csv              per (panel, arm, checkpoint, metric): mean/sd/min/max over replicates
  paired_within_run.csv         per run: candidate - reference, paired over books (+ book bootstrap CI)
  paired_conditional.csv        same, per rating group (pairwise-matched counts)
  conditional_matched.parquet   per (run, book, rating group) matched conditional values
  seed_consistency.csv          per (panel, arm, metric): how consistent the within-run delta is over seeds
  rating_props.csv              mean within-book rating mixture per (panel, run, checkpoint) + human
  human_baseline.csv            per panel: metrics between two halves of the human reviews (floor)
  variance_components.csv       books x seeds decomposition: training-seed vs book vs residual variance
                                of each metric (levels per checkpoint and the within-run delta), the SE
                                of the reported mean, and projected SEs for other seed/book counts
  compute_summary.csv           wall-clock (GPU) hours per stage, per panel
  panels_summary.csv            evaluation-data table (books, pools, exclusions, rating mix, lengths)
  panels_overlap.csv            books shared between panels
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import json_load, log, marker_valid, read_table, write_csv, write_table

META = ["panel", "run_name", "arm", "budget", "replicate", "condition"]


def scored_runs(cfg):
    rows = []
    root = cfg.eval_root
    for marker in sorted(root.glob("*/*/DONE.json")):
        out = marker.parent
        if out.parent.name.startswith("_") or not marker_valid(marker, verify_hashes=False):
            continue
        info = json_load(out / "run_info.json", {})
        run = info.get("run", {})
        rows.append({"panel": out.parent.name, "run_name": out.name, "arm": run.get("arm"),
                     "budget": run.get("budget"), "replicate": run.get("replicate"),
                     "condition": run.get("condition"), "dir": str(out),
                     "checkpoints": ",".join(run.get("checkpoints", {})), "panel_hash": info.get("panel_hash"),
                     "config_fingerprint": info.get("config_fingerprint"), "finished_at": info.get("finished_at"),
                     **{f"adapter_sha256_{k}": v for k, v in (info.get("adapter_sha256") or {}).items()},
                     **{f"ppl_mode_{k}": (v or {}).get("mode") for k, v in (info.get("ppl") or {}).items()},
                     **{f"seconds_{k}": v for k, v in (info.get("seconds_by_stage") or {}).items()}})
    frame = pd.DataFrame(rows)
    seconds = [c for c in frame.columns if c.startswith("seconds_")]
    if seconds:
        frame["seconds_total"] = frame[seconds].sum(axis=1, min_count=1)
    return frame


def compute_summary(runs):
    seconds = [c for c in runs.columns if c.startswith("seconds_")]
    if not seconds:
        return pd.DataFrame()
    g = runs.groupby("panel")
    out = (g[seconds].sum() / 3600).rename(columns=lambda c: c.replace("seconds_", "hours_"))
    out["n_runs"] = g.size()
    out["hours_per_run_mean"] = g["seconds_total"].mean() / 3600
    out = out.reset_index()
    total = out.drop(columns=["panel"]).sum(numeric_only=True).to_frame().T
    total.insert(0, "panel", "ALL")
    total["hours_per_run_mean"] = runs["seconds_total"].mean() / 3600
    return pd.concat([out, total], ignore_index=True)


# ------------------------------------------------------------ variance components
DESIGNS = [(5, 200), (10, 100), (10, 200), (10, 400), (20, 200)]


def two_way_components(matrix):
    """Random-effects two-way ANOVA without replication on a books x seeds matrix.

    x[b, s] = mu + book_b + seed_s + e_bs. `e` holds the seed x book interaction and the
    generation-sampling noise (they cannot be separated with one generation per run).
    Returns the variance components and the variance of the grand mean when both books
    and seeds are treated as random samples.
    """
    x = np.asarray(matrix, float)
    B, S = x.shape
    grand = x.mean()
    book_means, seed_means = x.mean(1), x.mean(0)
    resid = x - book_means[:, None] - seed_means[None, :] + grand
    ms_book = S * ((book_means - grand) ** 2).sum() / (B - 1)
    ms_seed = B * ((seed_means - grand) ** 2).sum() / (S - 1)
    ms_res = (resid ** 2).sum() / ((B - 1) * (S - 1))
    v_seed, v_book, v_res = max((ms_seed - ms_res) / B, 0.0), max((ms_book - ms_res) / S, 0.0), ms_res
    var_mean = v_book / B + v_seed / S + v_res / (B * S)
    within_se = float(np.sqrt(np.mean(x.var(axis=0, ddof=1) / B)))
    out = {"n_books": B, "n_seeds": S, "grand_mean": float(grand),
           "sd_seed": float(np.sqrt(v_seed)), "sd_book": float(np.sqrt(v_book)), "sd_residual": float(np.sqrt(v_res)),
           "se_grand_mean": float(np.sqrt(var_mean)),
           "share_seed": float(v_seed / S / var_mean) if var_mean > 0 else np.nan,
           "share_book": float(v_book / B / var_mean) if var_mean > 0 else np.nan,
           "share_residual": float(v_res / (B * S) / var_mean) if var_mean > 0 else np.nan,
           "between_seed_sd_of_run_means": float(seed_means.std(ddof=1)),
           "mean_within_run_book_se": within_se,
           "seed_sd_over_within_run_se": float(seed_means.std(ddof=1) / within_se) if within_se > 0 else np.nan}
    for s, b in DESIGNS:
        out[f"projected_se_S{s}_B{b}"] = float(np.sqrt(v_book / b + v_seed / s + v_res / (b * s)))
    return out


def variance_components(cfg, books, metrics=None):
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    numeric = [c for c in books.columns if c not in META + ["checkpoint", "item_key", "genre"]
               and pd.api.types.is_numeric_dtype(books[c]) and not c.startswith(("validity.n_", "ppl.n_"))]
    if metrics:
        numeric = [c for c in numeric if c in metrics]
    rows = []
    runs = books[books["checkpoint"] != "base"]
    for (panel, arm, budget), g in runs.groupby(["panel", "arm", "budget"], dropna=False):
        if g["replicate"].nunique() < 2:
            continue
        quantities = {}
        for ckpt, gc in g.groupby("checkpoint"):
            quantities[f"level:{ckpt}"] = gc
        if {ref, cand} <= set(g["checkpoint"]):
            a = g[g.checkpoint == ref].set_index(["replicate", "item_key"])[numeric]
            b = g[g.checkpoint == cand].set_index(["replicate", "item_key"])[numeric]
            d = (b - a.reindex(b.index)).reset_index()
            quantities[f"delta:{cand}-{ref}"] = d
        for quantity, frame in quantities.items():
            wide = frame.groupby(["item_key", "replicate"])[numeric].mean().unstack("replicate")
            for metric in numeric:
                m = wide[metric].dropna(axis=0, how="any")
                if m.shape[0] < 3 or m.shape[1] < 2:
                    continue
                rows.append({"panel": panel, "arm": arm, "budget": budget, "quantity": quantity,
                             "metric": metric, **two_way_components(m.to_numpy())})
    return pd.DataFrame(rows)


def _summarise_books(frame):
    numeric = [c for c in frame.columns if c not in META + ["checkpoint", "item_key", "genre"]
               and pd.api.types.is_numeric_dtype(frame[c])]
    keys = META + ["checkpoint"]
    summary = frame.groupby(keys, dropna=False)[numeric].mean().reset_index()
    summary["n_books"] = frame.groupby(keys, dropna=False).size().to_numpy()
    if "ppl.nll_sum" in frame:
        tok = frame.groupby(keys, dropna=False)[["ppl.nll_sum", "ppl.n_tokens"]].sum().reset_index()
        summary["ppl.ppl_token_weighted"] = np.exp(tok["ppl.nll_sum"] / tok["ppl.n_tokens"]).to_numpy()
        summary["ppl.ppl_equal_book_review"] = np.exp(summary["ppl.mean_review_nll"])
    return summary


def seed_summary(run_summary):
    metrics = [c for c in run_summary.columns if c not in META + ["checkpoint", "n_books"]
               and pd.api.types.is_numeric_dtype(run_summary[c])]
    long = run_summary.melt(id_vars=META + ["checkpoint"], value_vars=metrics, var_name="metric")
    grouped = long.groupby(["panel", "arm", "budget", "checkpoint", "metric"], dropna=False)["value"]
    out = grouped.agg(n_replicates="count", mean="mean", sd="std", min="min", max="max").reset_index()
    return out


def seed_consistency(paired, reference_means=None):
    """How consistent the within-run (candidate - reference) delta is across replicates."""
    if paired.empty:
        return paired
    p = paired.copy()
    p["improved"] = p["delta"] < 0
    p["ci_below_zero"] = p["ci_high"] < 0
    p["ci_above_zero"] = p["ci_low"] > 0
    p["pct_improvement"] = np.where(p["reference_mean"] != 0, 100 * -p["delta"] / p["reference_mean"], np.nan)
    keys = ["panel", "arm", "budget", "scope", "representation", "rating_target", "metric", "direction"]
    g = p.groupby(keys, dropna=False)
    out = g.agg(n_replicates=("delta", "count"), mean_delta=("delta", "mean"), sd_delta=("delta", "std"),
                min_delta=("delta", "min"), max_delta=("delta", "max"),
                n_improved=("improved", "sum"), n_ci_below_zero=("ci_below_zero", "sum"),
                n_ci_above_zero=("ci_above_zero", "sum"),
                mean_reference=("reference_mean", "mean"), mean_candidate=("candidate_mean", "mean"),
                mean_pct_improvement=("pct_improvement", "mean"),
                sd_pct_improvement=("pct_improvement", "std")).reset_index()
    return out


def collect(cfg):
    from .panel import Panel
    out_dir = cfg.eval_root / "_collected"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = scored_runs(cfg)
    if runs.empty:
        log("collect: no finished runs yet")
        return {}
    write_csv(runs, out_dir / "runs.csv")
    books, paired, paired_c, matched, cond = [], [], [], [], []
    genre_cache = {}
    for row in runs.itertuples(index=False):
        meta = {k: getattr(row, k) for k in META}
        from pathlib import Path
        base = Path(row.dir)
        if row.panel not in genre_cache:
            try:
                b = Panel(cfg, row.panel).books
                genre_cache[row.panel] = dict(zip(b["item_key"], b["genre"])) if "genre" in b else {}
            except FileNotFoundError:
                genre_cache[row.panel] = {}
        for ckpt in row.checkpoints.split(","):
            frame = read_table(base / ckpt / "book_metrics.parquet")
            frame.insert(0, "checkpoint", ckpt)
            for k, v in reversed(list(meta.items())):
                frame.insert(0, k, v)
            if genre_cache[row.panel]:
                frame["genre"] = frame["item_key"].map(genre_cache[row.panel])
            books.append(frame)
            c = read_table(base / ckpt / "conditional.parquet")
            c.insert(0, "checkpoint", ckpt)
            for k, v in reversed(list(meta.items())):
                c.insert(0, k, v)
            cond.append(c)
        for name, sink in (("paired_marginal.csv", paired), ("paired_conditional.csv", paired_c)):
            path = base / "paired" / name
            if path.is_file() and path.stat().st_size:
                frame = pd.read_csv(path)
                for k, v in reversed(list(meta.items())):
                    frame.insert(0, k, v)
                sink.append(frame)
        path = base / "paired" / "conditional_matched.parquet"
        if path.is_file():
            frame = read_table(path)
            for k, v in reversed(list(meta.items())):
                frame.insert(0, k, v)
            matched.append(frame)
    books = pd.concat(books, ignore_index=True)
    write_table(books, out_dir / "book_metrics.parquet")
    write_table(pd.concat(cond, ignore_index=True), out_dir / "conditional.parquet")
    summary = _summarise_books(books)
    write_csv(summary, out_dir / "run_summary.csv")
    write_csv(seed_summary(summary), out_dir / "seed_summary.csv")
    rating_cols = [c for c in summary.columns if c.startswith(("rating.gen_p_", "rating.human_p_"))]
    write_csv(summary[META + ["checkpoint"] + rating_cols], out_dir / "rating_props.csv")
    tables = {"books": books, "summary": summary}
    if paired:
        paired = pd.concat(paired, ignore_index=True)
        write_csv(paired, out_dir / "paired_within_run.csv")
        tables["paired"] = paired
    if paired_c:
        paired_c = pd.concat(paired_c, ignore_index=True)
        write_csv(paired_c, out_dir / "paired_conditional.csv")
        tables["paired_conditional"] = paired_c
    parts = [seed_consistency(tables[k]) for k in ("paired", "paired_conditional") if k in tables]
    if parts:
        consistency = pd.concat(parts, ignore_index=True)
        write_csv(consistency, out_dir / "seed_consistency.csv")
        tables["seed_consistency"] = consistency
    if matched:
        write_table(pd.concat(matched, ignore_index=True), out_dir / "conditional_matched.parquet")
    baselines = []
    for panel in sorted(runs["panel"].unique()):
        path = cfg.panels_dir / panel / "features" / "human_split_half.parquet"
        if path.is_file():
            frame = read_table(path)
            numeric = frame.select_dtypes("number").mean().to_frame().T
            numeric.insert(0, "panel", panel)
            baselines.append(numeric)
    if baselines:
        write_csv(pd.concat(baselines, ignore_index=True), out_dir / "human_baseline.csv")
    components = variance_components(cfg, books)
    if len(components):
        write_csv(components, out_dir / "variance_components.csv")
        tables["variance_components"] = components
    compute = compute_summary(runs)
    if len(compute):
        write_csv(compute, out_dir / "compute_summary.csv")
    try:
        from .panel import summarize_panels
        summarize_panels(cfg, out_dir)
    except Exception as exc:  # the summary is descriptive; never block collect on it
        log(f"collect: panels summary skipped ({type(exc).__name__}: {exc})")
    log(f"collect: {len(runs)} runs -> {out_dir}")
    return tables
