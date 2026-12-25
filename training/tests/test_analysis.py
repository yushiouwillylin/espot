import numpy as np
import pandas as pd

from gda.analysis import compare, holm, min_detectable_effect, trend_in_budget, two_way_bootstrap


def synthetic(effect=0.3, rep_sd=0.2, book_sd=1.0, noise=0.5, reps=10, books=200, seed=1):
    """metric = book effect + replicate effect + arm effect + noise; arm effect shrinks with n."""
    rng = np.random.default_rng(seed)
    book = rng.normal(0, book_sd, books)
    rows = []
    for r in range(1, reps + 1):
        rep = rng.normal(0, rep_sd)
        for arm, k in {"complete4": 4, "complete8": 8, "complete16": 16, "complete32": 32}.items():
            arm_rep = rng.normal(0, rep_sd)
            for b in range(books):
                y = book[b] + rep + arm_rep + effect * (5 - np.log2(k)) + rng.normal(0, noise)
                rows.append({"arm": arm, "replicate": r, "item_key": f"b{b}", "energy": y})
    return pd.DataFrame(rows)


def test_compare_recovers_known_difference():
    df = synthetic()
    out = compare(df, "energy", "complete4", "complete32")   # true difference = 0.3 * 3 = 0.9
    lo, hi = out["ci95_two_way"]
    assert lo < 0.9 < hi and out["same_sign"] == 10 and out["t_pvalue"] < 1e-4


def test_null_difference_is_not_significant_most_of_the_time():
    hits = 0
    for s in range(20):
        df = synthetic(effect=0.0, seed=s)
        out = compare(df, "energy", "complete4", "complete32")
        lo, hi = out["ci95_two_way"]
        hits += not (lo <= 0.0 <= hi)
    assert hits <= 3   # nominal 5%; the two-way bootstrap is if anything conservative


def test_trend_slope_sign_and_size():
    df = synthetic()
    arms = {"complete4": 4, "complete8": 8, "complete16": 16, "complete32": 32}
    out = trend_in_budget(df, "energy", arms)
    assert abs(out["mean_slope_per_doubling"] + 0.3) < 0.15 and out["same_sign"] == 10


def test_bootstrap_shape_and_holm():
    d = np.ones((10, 50))
    assert two_way_bootstrap(d, reps=200) == (1.0, 1.0)
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_ten_replicates_detect_about_one_sd():
    assert 0.95 < min_detectable_effect(10) < 1.05
    assert min_detectable_effect(5) > 1.3
