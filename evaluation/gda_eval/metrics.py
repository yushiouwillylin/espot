"""Distribution metrics, ported from notebook 03 (Sections 3, 8b, 12, 14).

Function bodies are kept identical to the notebook so per-book numbers are
comparable with earlier reports. New helpers (book-level drivers, joint MMD) are
marked as additions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import t as student_t
from scipy.stats import wasserstein_distance


# ----------------------------------------------------------------- Section 3
def js_divergence(p, q, eps=1e-12):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / max(p.sum(), eps), q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    return float(0.5 * (
        np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0))
        + np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0.0))
    ))


def rating_metrics(human_probs, generated_probs, ordered_support):
    support = np.asarray(ordered_support, float)
    return {
        "rating_js": js_divergence(human_probs, generated_probs),
        "rating_w1": float(wasserstein_distance(
            support, support, u_weights=human_probs, v_weights=generated_probs
        )),
    }


def off_diagonal_mean(matrix):
    n = matrix.shape[0]
    return float((matrix.sum() - np.trace(matrix)) / (n * (n - 1))) if n >= 2 else np.nan


def energy_distance_metrics(generated, human, precomputed_d_hh=None):
    g, h = np.asarray(generated, np.float32), np.asarray(human, np.float32)
    if len(g) < 2 or len(h) < 2:
        return None
    gh = cdist(g, h, metric="euclidean")
    d_gh = float(gh.mean())
    d_gg = off_diagonal_mean(cdist(g, g, metric="euclidean"))
    d_hh = (
        float(precomputed_d_hh)
        if precomputed_d_hh is not None
        else off_diagonal_mean(cdist(h, h, metric="euclidean"))
    )
    return {
        "energy_distance": float(2 * d_gh - d_gg - d_hh),
        "d_gh": d_gh,
        "d_gg": d_gg,
        "d_hh": d_hh,
        "precision_distance": float(gh.min(axis=1).mean()),
        "coverage_distance": float(gh.min(axis=0).mean()),
        "diversity_gap": float(abs(d_gg - d_hh)),
        "n_generated": int(len(g)),
        "n_human": int(len(h)),
    }


def normalize_review_key(text):
    from .common import clean_text
    return clean_text(text).lower()


# ---------------------------------------------------------------- Section 8b
def h_tag(value):
    return format(float(value), "g").replace(".", "p")


def kernel_metric_names(kernels, multipliers):
    return [f"{kind}_h{h_tag(m)}" for kind in kernels for m in multipliers]


def calibrate_bandwidth(vectors_by_book, seed, max_books=200, max_texts=64):
    """Median positive within-book human distance; generated texts are never used."""
    rng = np.random.default_rng(seed)
    books = sorted(vectors_by_book)
    if len(books) > max_books:
        books = sorted(rng.choice(books, max_books, replace=False))
    samples = []
    for book in books:
        vectors = np.asarray(vectors_by_book[book], np.float32)
        if len(vectors) > max_texts:
            vectors = vectors[rng.choice(len(vectors), max_texts, replace=False)]
        if len(vectors) < 2:
            continue
        distances = cdist(vectors, vectors)
        samples.extend(distances[np.triu_indices(len(vectors), 1)].tolist())
    positive = np.asarray(samples, float)
    positive = positive[np.isfinite(positive) & (positive > 1e-12)]
    if not len(positive):
        raise ValueError("Cannot calibrate bandwidth: no positive human within-book distances.")
    return float(np.median(positive)), len(positive), len(books)


def _kernel_transform(distance, kernel, h):
    scaled = (np.asarray(distance, float) / h) ** 2
    if kernel == "rbf":
        return np.exp(-0.5 * scaled)
    if kernel == "imq":
        return 1.0 / (1.0 + scaled)
    raise ValueError(kernel)


def kernel_mmd_from_distances(d_gh, d_gg, d_hh, kernel, h):
    """Unbiased MMD squared. Negative finite-sample values are retained."""
    h = float(h)
    if h <= 0 or not np.isfinite(h):
        raise ValueError("Bandwidth must be finite and positive.")
    return float(off_diagonal_mean(_kernel_transform(d_gg, kernel, h))
                 + off_diagonal_mean(_kernel_transform(d_hh, kernel, h))
                 - 2 * _kernel_transform(d_gh, kernel, h).mean())


def text_distance_metrics(generated, human, bandwidth, kernels, multipliers, precomputed_d_hh=None):
    """Original energy/coverage diagnostics + the chosen kernel sensitivity grid."""
    g, h = np.asarray(generated, np.float32), np.asarray(human, np.float32)
    if len(g) < 2 or len(h) < 2:
        return None
    d_gh, d_gg, d_hh = cdist(g, h), cdist(g, g), cdist(h, h)
    mean_gh, mean_gg = float(d_gh.mean()), off_diagonal_mean(d_gg)
    mean_hh = float(precomputed_d_hh) if precomputed_d_hh is not None else off_diagonal_mean(d_hh)
    metrics = {"energy_distance": float(2 * mean_gh - mean_gg - mean_hh),
               "d_gh": mean_gh, "d_gg": mean_gg, "d_hh": mean_hh,
               "precision_distance": float(d_gh.min(axis=1).mean()),
               "coverage_distance": float(d_gh.min(axis=0).mean()),
               "diversity_gap": float(abs(mean_gg - mean_hh)),
               "n_generated": len(g), "n_human": len(h)}
    for kernel in kernels:
        for multiplier in multipliers:
            metrics[f"{kernel}_h{h_tag(multiplier)}"] = kernel_mmd_from_distances(
                d_gh, d_gg, d_hh, kernel, bandwidth * multiplier,
            )
    return metrics


# Addition: joint (rating x text) MMD with a delta kernel on the rating label.
def joint_rating_text_mmd(gen_vectors, gen_ratings, hum_vectors, hum_ratings, bandwidth, kernel):
    """Unbiased MMD^2 with k((r,z),(r',z')) = 1[r = r'] * k_text(z, z').

    One number per book covering the rating mixture and the rating-conditional text
    together; needs no per-group support threshold. Not in notebook 03.
    """
    g, h = np.asarray(gen_vectors, np.float32), np.asarray(hum_vectors, np.float32)
    if len(g) < 2 or len(h) < 2:
        return np.nan
    rg, rh = np.asarray(gen_ratings).astype(str), np.asarray(hum_ratings).astype(str)
    k_gg = _kernel_transform(cdist(g, g), kernel, bandwidth) * (rg[:, None] == rg[None, :])
    k_hh = _kernel_transform(cdist(h, h), kernel, bandwidth) * (rh[:, None] == rh[None, :])
    k_gh = _kernel_transform(cdist(g, h), kernel, bandwidth) * (rg[:, None] == rh[None, :])
    return float(off_diagonal_mean(k_gg) + off_diagonal_mean(k_hh) - 2 * k_gh.mean())


# ---------------------------------------------------------------- Section 12
def categorical_distances(p, q):
    """JS is finite with zeros; TV has no artificial ordering of categories."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    return {"js": js_divergence(p, q), "tv": float(0.5 * np.abs(p - q).sum())}


def classifier_score_pair(g, h):
    """Review rows, shared label columns; never normalize emotion vectors."""
    g, h = np.asarray(g, dtype=np.float64), np.asarray(h, dtype=np.float64)
    if (g.ndim != 2 or h.ndim != 2 or not len(g) or not len(h)
            or g.shape[1] != h.shape[1] or not g.shape[1]):
        raise ValueError("Expected nonempty review-by-label matrices with matching columns.")
    if any(not np.isfinite(x).all() or np.any((x < 0) | (x > 1)) for x in (g, h)):
        raise ValueError("Classifier scores must be finite and between 0 and 1.")
    return g, h


def classifier_vector_energy(g, h):
    values = energy_distance_metrics(g, h)
    return np.nan if values is None else values["energy_distance"]


def emotion_joint_w1(g, h):
    """Exact W1 between review-vector distributions; cost = mean absolute score gap."""
    from scipy.optimize import linear_sum_assignment, linprog
    from scipy.sparse import coo_matrix

    g, h = classifier_score_pair(g, h)
    n, m = len(g), len(h)
    cost = cdist(g, h, metric="cityblock") / g.shape[1]
    if n == m or (max(n, m) <= 512 and max(n, m) % min(n, m) == 0):
        if n < m:
            cost, n, m = cost.T, m, n
        square = np.repeat(cost, n // m, axis=1) if n != m else cost
        rows, cols = linear_sum_assignment(square)
        return float(square[rows, cols].mean())
    edges = np.arange(n * m)
    constraints = coo_matrix((
        np.ones(2 * n * m),
        (np.r_[np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)],
         np.r_[edges, edges]),
    ), shape=(n + m, n * m)).tocsr()
    weights = np.r_[np.full(n, 1.0 / n), np.full(m, 1.0 / m)]
    fit = linprog(
        cost.ravel(), A_eq=constraints, b_eq=weights, bounds=(0, None),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not fit.success:
        raise RuntimeError(f"Emotion joint W1 solver failed: {fit.message}")
    if (not np.isfinite(fit.fun) or not np.isfinite(fit.x).all()
            or np.min(fit.x) < -1e-8
            or np.max(np.abs(constraints @ fit.x - weights)) > 1e-8):
        raise RuntimeError("Emotion joint W1 returned an invalid transport plan.")
    return float(fit.fun)


def sentiment_distances(g, h):
    g, h = classifier_score_pair(g, h)
    if g.shape[1] != 5 or any(not np.allclose(x.sum(1), 1, atol=1e-5, rtol=0) for x in (g, h)):
        raise ValueError("Sentiment rows must be five-category probability vectors.")
    support = np.arange(1, 6, dtype=float)
    result = {}
    for mode in ["hard", "soft"]:
        if mode == "soft":
            pg, ph = g.mean(0), h.mean(0)
        else:
            pg = np.bincount(g.argmax(1), minlength=5) / len(g)
            ph = np.bincount(h.argmax(1), minlength=5) / len(h)
        result[f"sentiment_{mode}_w1"] = float(wasserstein_distance(support, support, pg, ph))
        result.update({f"sentiment_{mode}_{k}": v for k, v in categorical_distances(pg, ph).items()})
    result["sentiment_vector_energy"] = classifier_vector_energy(g, h)
    return result


def emotion_distances(g, h, threshold=0.5, joint_w1=True):
    g, h = classifier_score_pair(g, h)
    pg = (g >= threshold).mean(0)
    ph = (h >= threshold).mean(0)
    label_w1 = np.asarray([wasserstein_distance(g[:, j], h[:, j]) for j in range(g.shape[1])])
    label_js = np.asarray([js_divergence([pg[j], 1 - pg[j]], [ph[j], 1 - ph[j]])
                           for j in range(g.shape[1])])
    return {
        "emotion_joint_w1": emotion_joint_w1(g, h) if joint_w1 else np.nan,
        "emotion_vector_energy": classifier_vector_energy(g, h),
        "emotion_score_w1_mean": float(label_w1.mean()),
        "emotion_bernoulli_js_mean": float(label_js.mean()),
        "emotion_prevalence_tv_mean": float(np.abs(pg - ph).mean()),
    }


# ---------------------------------------------------------------- Section 14
def paired_many(reference, candidate, metrics, seed, reps=10_000, alpha=0.05):
    """Shared paired-book bootstrap draws for all metrics with the same book support.

    reference/candidate: 2-D arrays (books x metrics), aligned by book.
    Same estimator as notebook 03's paired_many. CIs quantify book-sampling
    variation for fixed trained models, not training-seed variation.
    """
    ref = np.asarray(reference, float)
    cand = np.asarray(candidate, float)
    if ref.ndim == 1:
        ref, cand = ref[:, None], cand[:, None]
    keep = np.isfinite(ref).all(1) & np.isfinite(cand).all(1)
    ref, cand = ref[keep], cand[keep]
    if len(ref) < 2:
        return []
    delta, n = cand - ref, len(ref)
    rng = np.random.default_rng(seed)
    boot = np.empty((int(reps), len(metrics)), dtype=float)
    for start in range(0, int(reps), 128):
        stop = min(start + 128, int(reps))
        indices = rng.integers(0, n, size=(stop - start, n))
        boot[start:stop] = delta[indices].mean(axis=1)
    out = []
    critical = float(student_t.ppf(1 - alpha / 2, df=n - 1))
    for j, metric in enumerate(metrics):
        sd = float(delta[:, j].std(ddof=1))
        se = sd / math.sqrt(n)
        mean = float(delta[:, j].mean())
        out.append({
            "metric": metric, "n_paired_books": n,
            "reference_mean": float(ref[:, j].mean()), "candidate_mean": float(cand[:, j].mean()),
            "delta": mean, "sd_delta": sd, "se_delta": float(se),
            "ci_low": float(np.quantile(boot[:, j], alpha / 2)),
            "ci_high": float(np.quantile(boot[:, j], 1 - alpha / 2)),
            "ci_t_low": float(mean - critical * se), "ci_t_high": float(mean + critical * se),
            "fraction_books_candidate_better": float((delta[:, j] < 0).mean()),
            "n_books_candidate_better": int((delta[:, j] < 0).sum()),
            "p_value_paired_t": (float(2 * student_t.sf(abs(mean / se), n - 1)) if se > 0 else np.nan),
        })
    return out
