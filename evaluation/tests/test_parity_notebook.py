"""Parity with notebook 03: exec the notebook's own helper functions and compare.

Set GDA_EVAL_NOTEBOOK to the variant-run notebook (.ipynb). Skipped if absent.
"""

import ast
import json
import math
import os
import types
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from gda_eval import metrics as M
from gda_eval import parse as P
from gda_eval.schema import GROUPED_3

NOTEBOOK = os.environ.get("GDA_EVAL_NOTEBOOK", "/mnt/user-data/uploads/03_goodreads_variant_run_evaluation__2_.ipynb")


def _notebook_namespace():
    cells = json.load(open(NOTEBOOK))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    wanted = {"clean_text", "target_value_to_key", "exact_rating_to_target_key", "first_json", "plausible_review",
              "strict_parse_full", "relaxed_json_semantics", "strip_markdown_fence", "ends_naturally",
              "manual_joint_semantics", "parse_joint_attempt", "js_divergence", "rating_metrics",
              "off_diagonal_mean", "energy_distance_metrics", "h_tag", "calibrate_bandwidth",
              "kernel_mmd_from_distances", "text_distance_metrics", "categorical_distances",
              "classifier_score_pair", "classifier_vector_energy", "emotion_joint_w1", "sentiment_distances",
              "emotion_distances", "paired_many", "normalize_review_key", "stable_hash", "deterministic_uint64"}
    import html, re, math as _math
    from scipy.stats import wasserstein_distance, t as student_t
    ns = {"np": np, "cdist": cdist, "json": json, "re": re, "html": html, "math": _math,
          "wasserstein_distance": wasserstein_distance, "student_t": student_t,
          "TAG_RE": re.compile(r"<[^>]+>"), "BR_RE": re.compile(r"<br\s*/?>", re.IGNORECASE),
          "WS_RE": re.compile(r"\s+"), "RATING_TARGET_MODE": "grouped_3",
          "RATING_SCHEMA": {"field": "review_rating_group", "labels": ["low", "neutral", "high"],
                            "exact_to_target": {1: "low", 2: "low", 3: "neutral", 4: "high", 5: "high"},
                            "ordered_support": [1.0, 2.0, 3.0]},
          "KERNELS": ["rbf", "imq"], "KERNEL_H_MULTIPLIERS": [0.5, 1.0, 2.0], "KERNEL_CALIBRATION_MAX_BOOKS": 200,
          "KERNEL_CALIBRATION_MAX_TEXTS_PER_BOOK": 64, "EMOTION_THRESHOLD": 0.5, "BOOTSTRAP_REPS": 2000,
          "SIGNIFICANCE_ALPHA": 0.05, "hashlib": __import__("hashlib")}
    for source in sources:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                exec(compile(ast.Module([node], []), "<nb>", "exec"), ns)
    return ns


def run():
    if not Path(NOTEBOOK).is_file():
        print("SKIP parity: notebook not found")
        return
    nb = _notebook_namespace()
    rng = np.random.default_rng(0)

    # parsing
    raws = ['{"review_rating_group": "high", "review_text": "Loved it. Great book."}',
            'Sure! {"review_rating_group": "low", "review_text": "Boring and slow paced."}',
            '{"review_rating_group": "neutral", "review_text": "It was fine I guess.',
            '```json\n{"review_rating_group": "high", "review_text": "Wonderful read!"}\n```',
            '{"review_rating_group": "meh", "review_text": "x"}', 'no json here',
            '{"review_rating_group": "high", "review_text": "<br>Tags &amp; stuff<br/> here."}',
            '{"review_rating_group": "low", "review_text": "Ok", "extra": 1}',
            '{"review_rating_group":"neutral","review_text":"Mixed feelings about this one. Some parts dragged."',
            '{"review_rating_group": "high", "review_text": "Truncated mid sentence and']
    for raw in raws:
        for finish in ("stop", "length"):
            assert P.parse_joint_attempt(raw, finish, GROUPED_3) == nb["parse_joint_attempt"](raw, finish), raw

    # rating / energy / kernels
    for _ in range(20):
        p, q = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))
        assert M.js_divergence(p, q) == nb["js_divergence"](p, q)
        assert M.rating_metrics(p, q, [1.0, 2.0, 3.0]) == nb["rating_metrics"](p, q)
        g, h = rng.normal(size=(int(rng.integers(5, 70)), 16)), rng.normal(size=(64, 16))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        assert M.energy_distance_metrics(g, h) == nb["energy_distance_metrics"](g, h)
        nb["BANDWIDTHS"] = {"enc": 0.9}
        ours = M.text_distance_metrics(g, h, 0.9, ["rbf", "imq"], [0.5, 1.0, 2.0])
        theirs = nb["text_distance_metrics"](g, h, "enc")
        assert ours.keys() == theirs.keys() and all(ours[k] == theirs[k] for k in ours)
    books = {str(i): rng.normal(size=(64, 8)) for i in range(250)}
    assert M.calibrate_bandwidth(books, 123) == nb["calibrate_bandwidth"](books, 123)

    # sentiment / emotion
    for n in (64, 37, 128):
        g5, h5 = rng.dirichlet(np.ones(5), size=n), rng.dirichlet(np.ones(5), size=64)
        ours, theirs = M.sentiment_distances(g5, h5), nb["sentiment_distances"](g5, h5)
        assert all(math.isclose(ours[k], theirs[k], rel_tol=0, abs_tol=0) for k in ours)
        ge, he = rng.random((n, 28)), rng.random((64, 28))
        ours = M.emotion_distances(ge, he, 0.5)
        theirs = nb["emotion_distances"](ge, he)[0]
        assert all(math.isclose(ours[k], theirs[k], abs_tol=1e-12) for k in ours), (ours, theirs)

    # paired bootstrap (same draws for the same seed)
    ref, cand = rng.normal(size=(200, 3)), rng.normal(size=(200, 3)) - 0.1
    import pandas as pd
    frame = pd.DataFrame({"r0": ref[:, 0], "r1": ref[:, 1], "r2": ref[:, 2],
                          "c0": cand[:, 0], "c1": cand[:, 1], "c2": cand[:, 2]})
    nb["BOOTSTRAP_REPS"] = 2000
    theirs = nb["paired_many"](frame, {"a": ("r0", "c0"), "b": ("r1", "c1"), "c": ("r2", "c2")}, 7)
    ours = M.paired_many(ref, cand, ["a", "b", "c"], 7, reps=2000)
    for o, t in zip(ours, theirs):
        for key in ("delta", "ci_low", "ci_high", "fraction_books_candidate_better", "p_value_paired_t",
                    "reference_mean", "candidate_mean"):
            assert math.isclose(o[key], t[key], abs_tol=1e-15), key
    print("parity with notebook 03: OK (parser, rating, energy, kernels, bandwidth, sentiment, emotion, bootstrap)")


if __name__ == "__main__":
    run()
