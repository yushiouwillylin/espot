"""Replicate-level inference for the seed study.

Input is a long table with one row per (arm, replicate, book) and a metric
column, computed by notebook 03 on the SAME evaluation books for every run.
Replicates are the unit of training randomness; books are the unit of
generalisation to new books. Both are resampled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def paired_matrix(df: pd.DataFrame, metric: str, arm_a: str, arm_b: str) -> np.ndarray:
    """d[r, b] = metric(arm_a) - metric(arm_b) for replicate r and book b."""
    wide = df.pivot_table(index=["replicate", "item_key"], columns="arm", values=metric)
    diff = (wide[arm_a] - wide[arm_b]).unstack("item_key")
    if diff.isna().any().any():
        raise ValueError("Every replicate must be evaluated on the same books for both arms.")
    return diff.to_numpy()


def two_way_bootstrap(d: np.ndarray, reps: int = 10_000, seed: int = 0, level: float = 0.95):
    """Percentile CI for the mean of d, resampling replicates and books independently."""
    rng = np.random.default_rng(seed)
    n_rep, n_book = d.shape
    draws = np.empty(reps)
    for i in range(reps):
        rr = rng.integers(0, n_rep, n_rep)
        bb = rng.integers(0, n_book, n_book)
        draws[i] = d[np.ix_(rr, bb)].mean()
    lo, hi = np.percentile(draws, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def compare(df: pd.DataFrame, metric: str, arm_a: str, arm_b: str) -> dict:
    """Primary summary for one pre-registered comparison."""
    d = paired_matrix(df, metric, arm_a, arm_b)
    per_rep = d.mean(axis=1)                       # one number per replicate
    t = stats.ttest_1samp(per_rep, 0.0)
    lo, hi = two_way_bootstrap(d)
    return {
        "metric": metric, "arm_a": arm_a, "arm_b": arm_b,
        "replicates": int(d.shape[0]), "books": int(d.shape[1]),
        "mean_diff": float(per_rep.mean()),
        "between_replicate_sd": float(per_rep.std(ddof=1)),
        "same_sign": int(max((per_rep > 0).sum(), (per_rep < 0).sum())),
        "t_pvalue": float(t.pvalue),
        "ci95_two_way": (lo, hi),
    }


def trend_in_budget(df: pd.DataFrame, metric: str, arms_by_k: dict[str, int]) -> dict:
    """One test for 'the metric changes with n': per-replicate slope on log2(n), then t-test."""
    sub = df[df["arm"].isin(arms_by_k)].copy()
    sub["log2k"] = np.log2(sub["arm"].map(arms_by_k))
    slopes = []
    for _, g in sub.groupby("replicate"):
        means = g.groupby("log2k")[metric].mean()
        slopes.append(np.polyfit(means.index.to_numpy(), means.to_numpy(), 1)[0])
    slopes = np.asarray(slopes)
    t = stats.ttest_1samp(slopes, 0.0)
    return {"metric": metric, "mean_slope_per_doubling": float(slopes.mean()),
            "sd": float(slopes.std(ddof=1)), "same_sign": int(max((slopes > 0).sum(), (slopes < 0).sum())),
            "replicates": len(slopes), "t_pvalue": float(t.pvalue)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values for the family of pre-registered comparisons."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def min_detectable_effect(replicates: int, power: float = 0.8, alpha: float = 0.05) -> float:
    """Smallest mean paired difference detectable, in units of its between-replicate SD."""
    df = replicates - 1
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) / np.sqrt(replicates))
