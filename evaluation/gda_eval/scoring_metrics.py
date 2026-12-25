"""Book-level metric drivers shared by run scoring and the human split-half baseline.

Column names are `<representation>.<metric>` (e.g. `reward_qwen.energy_distance`,
`rating.js`, `sentiment5.vector_energy`, `ppl.nll_token_weighted`). Lower is better
for every distance and NLL column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from . import metrics as M
from .common import clean_text
from .features import feature_specs

SENTIMENT_RENAME = {"sentiment_hard_w1": "hard_w1", "sentiment_hard_js": "hard_js", "sentiment_hard_tv": "hard_tv",
                    "sentiment_soft_w1": "soft_w1", "sentiment_soft_js": "soft_js", "sentiment_soft_tv": "soft_tv",
                    "sentiment_vector_energy": "vector_energy"}
EMOTION_RENAME = {"emotion_joint_w1": "joint_w1", "emotion_vector_energy": "vector_energy",
                  "emotion_score_w1_mean": "score_w1_mean", "emotion_bernoulli_js_mean": "bernoulli_js_mean",
                  "emotion_prevalence_tv_mean": "prevalence_tv_mean"}
TEXT_KEYS = ["energy_distance", "d_gh", "d_gg", "d_hh", "precision_distance", "coverage_distance", "diversity_gap"]


def _encoders(cfg):
    return [n for n, _, kind in feature_specs(cfg) if kind == "embedding"]


def _classifiers(cfg):
    return [n for n, _, kind in feature_specs(cfg) if kind != "embedding"]


def rating_proportions(schema, targets):
    keys = schema.label_keys
    counts = pd.Series(list(targets), dtype="object").value_counts().reindex(keys, fill_value=0).to_numpy(float)
    total = counts.sum()
    return counts / total if total else None, counts


def marginal_book_metrics(cfg, schema, gen, hum, gen_feats, hum_feats, bandwidths):
    """All marginal metrics for one book. gen/hum: rows with rating_target, review_text."""
    mcfg = cfg["metrics"]
    row = {"n_generated": int(len(gen)), "n_human": int(len(hum))}
    keys = schema.label_keys
    human_probs, _ = rating_proportions(schema, hum["rating_target"])
    gen_probs, _ = rating_proportions(schema, gen["rating_target"])
    for key, value in zip(keys, human_probs):
        row[f"rating.human_p_{key}"] = float(value)
    for i, key in enumerate(keys):
        row[f"rating.gen_p_{key}"] = float(gen_probs[i]) if gen_probs is not None else np.nan
    if gen_probs is not None:
        rm = M.rating_metrics(human_probs, gen_probs, schema.ordered_support)
        row["rating.js"], row["rating.w1"] = rm["rating_js"], rm["rating_w1"]
    else:
        row["rating.js"] = row["rating.w1"] = np.nan
    gen_texts = [clean_text(t) for t in gen["review_text"]]
    hum_texts = [clean_text(t) for t in hum["review_text"]]
    row["length.w1"] = (float(wasserstein_distance([len(t.split()) for t in gen_texts],
                                                   [len(t.split()) for t in hum_texts])) if gen_texts else np.nan)
    keys_norm = [M.normalize_review_key(t) for t in gen_texts]
    row["surface.duplicate_rate"] = float(1 - len(set(keys_norm)) / len(keys_norm)) if keys_norm else np.nan
    row["length.gen_mean_words"] = float(np.mean([len(t.split()) for t in gen_texts])) if gen_texts else np.nan
    for enc in _encoders(cfg):
        g, h = gen_feats[enc], hum_feats[enc]
        values = M.text_distance_metrics(g, h, bandwidths[enc], mcfg["kernels"], mcfg["h_multipliers"])
        names = TEXT_KEYS + M.kernel_metric_names(mcfg["kernels"], mcfg["h_multipliers"])
        for name in names:
            row[f"{enc}.{name}"] = values[name] if values else np.nan
        if mcfg.get("joint_mmd", True):
            for kernel in mcfg["kernels"]:
                row[f"{enc}.joint_{kernel}_h1"] = M.joint_rating_text_mmd(
                    g, gen["rating_target"], h, hum["rating_target"], bandwidths[enc], kernel)
    if "sentiment5" in _classifiers(cfg):
        if len(gen):
            for k, v in M.sentiment_distances(gen_feats["sentiment5"], hum_feats["sentiment5"]).items():
                row[f"sentiment5.{SENTIMENT_RENAME[k]}"] = v
    if "emotions" in _classifiers(cfg):
        if len(gen):
            for k, v in M.emotion_distances(gen_feats["emotions"], hum_feats["emotions"],
                                            mcfg.get("emotion_threshold", 0.5)).items():
                row[f"emotions.{EMOTION_RENAME[k]}"] = v
    return row


def conditional_set_metrics(cfg, gen_feats, hum_feats, bandwidths):
    """Metrics for one (book, rating group) comparison set (notebook Section 10 + 12)."""
    mcfg = cfg["metrics"]
    row = {}
    for enc in _encoders(cfg):
        values = M.text_distance_metrics(gen_feats[enc], hum_feats[enc], bandwidths[enc],
                                         mcfg["kernels"], mcfg["h_multipliers"])
        for name in TEXT_KEYS + M.kernel_metric_names(mcfg["kernels"], mcfg["h_multipliers"]):
            row[f"{enc}.{name}"] = values[name] if values else np.nan
    if "sentiment5" in _classifiers(cfg):
        for k, v in M.sentiment_distances(gen_feats["sentiment5"], hum_feats["sentiment5"]).items():
            row[f"sentiment5.{SENTIMENT_RENAME[k]}"] = v
    if "emotions" in _classifiers(cfg):
        for k, v in M.emotion_distances(gen_feats["emotions"], hum_feats["emotions"],
                                        mcfg.get("emotion_threshold", 0.5), joint_w1=False).items():
            if k != "emotion_joint_w1":
                row[f"emotions.{EMOTION_RENAME[k]}"] = v
    return row


def validity_book_metrics(attempts, validity_attempts):
    """Format/validity rates on the first `validity_attempts` draws of one book."""
    first = attempts[attempts["sample_idx"] < int(validity_attempts)]
    status = first["evaluation_status"]
    return {
        "validity.n_attempts_window": int(len(first)),
        "validity.strict_json_rate": float(first["strict_ok"].mean()) if len(first) else np.nan,
        "validity.support_valid_rate": float(first["support_valid"].mean()) if len(first) else np.nan,
        "validity.format_recovered_rate": float((status == "format_recovered").mean()) if len(first) else np.nan,
        "validity.length_truncated_rate": float((status == "length_truncated").mean()) if len(first) else np.nan,
        "validity.overlength_rate": float((status == "overlength").mean()) if len(first) else np.nan,
        "validity.genuine_invalid_rate": float((status == "genuine_invalid").mean()) if len(first) else np.nan,
        "validity.n_attempts_total": int(len(attempts)),
        "validity.n_selected": int(attempts["selected"].sum()),
    }
