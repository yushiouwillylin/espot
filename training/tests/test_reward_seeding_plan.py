import json

import numpy as np
import pytest

from gda.config import load_yaml
from gda.gpu import choose_plan
from gda.prompts import GROUPED_3
from gda.reward import JointReward
from gda.schedule import aligned_save_steps, grpo_steps_per_epoch, milestone_steps
from gda.seeding import rollout_request_seeds

REWARD = {"lambda_rating": 0.2, "lambda_text": 0.8, "valid_json_bonus": 0.01,
          "invalid_reward": -10.0, "min_same_rating_generations": 2}


def completion(label, text):
    return json.dumps({"review_rating_group": label, "review_text": text}, separators=(", ", ": "))


def make_reward(G=4, text=True):
    rng = np.random.default_rng(0)

    def embed(texts):
        v = rng.normal(size=(len(texts), 8)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    human = {("b1", "high"): embed(["h"] * 3), ("b1", "low"): embed(["h"] * 2)}
    return JointReward(schema=GROUPED_3, rating_probs={"b1": {"low": 0.2, "neutral": 0.1, "high": 0.7}},
                       text_rows_by_cell={k: np.arange(len(v)) for k, v in human.items()},
                       embed=embed if text else None, human_vectors=lambda i, k: human.get((i, k)),
                       review_token_lengths=lambda ts: [len(t.split()) for t in ts], reward_cfg=REWARD,
                       num_generations=G, max_review_tokens=5)


def test_invalid_and_overlength_get_the_fixed_penalty():
    r = make_reward()
    out = r([completion("high", "good book"), "not json", completion("high", "one two three four five six"),
             completion("high", "fine")], item_key=["b1"] * 4)
    assert out[1] == -10.0 and out[2] == -10.0
    assert out[0] != -10.0 and out[3] != -10.0


def test_wrong_field_order_is_invalid():
    r = make_reward()
    bad = json.dumps({"review_text": "x", "review_rating_group": "high"})
    assert r([bad] * 4, item_key="b1") == [-10.0] * 4


def test_rating_term_rewards_underrepresented_ratings():
    r = make_reward(text=False)
    out = r([completion("high", "a"), completion("high", "b"), completion("high", "c"), completion("low", "d")],
            item_key=["b1"] * 4)
    # high: p=0.7 - 2/3 ; low: p=0.2 - 0 -> low is under-produced relative to humans -> higher reward
    assert out[3] > out[0] == out[1] == out[2]


def test_request_seeds_depend_on_logical_rollout_only():
    prompts = ["p1"] * 16 + ["p2"] * 16 + ["p3"] * 16 + ["p4"] * 16
    a = rollout_request_seeds(prompts, rollout_seed=5, rollout_index=3, group_size=16)
    assert a == rollout_request_seeds(prompts, 5, 3, 16) and len(set(a)) == 64
    assert a != rollout_request_seeds(prompts, 5, 4, 16) and a != rollout_request_seeds(prompts, 6, 3, 16)
    with pytest.raises(RuntimeError):
        rollout_request_seeds(["p1", "p2"] * 32, 5, 3, 16)
    # TRL calls vLLM at micro-steps 0, spg, 2*spg, ... with spg = 64 / micro; the index is the same for every micro
    for micro in (16, 8, 4, 2, 1):
        spg = 64 // micro
        assert [step // spg for step in range(0, 10 * spg, spg)] == list(range(10))


def test_milestones_match_the_02_notebook_outputs():
    assert milestone_steps(2, 0.5, 6000, boundary=4) == {1500: 0.5, 3000: 1.0, 4500: 1.5, 6000: 2.0}   # GRPO
    assert milestone_steps(2, 0.5, 8000) == {2000: 0.5, 4000: 1.0, 6000: 1.5, 8000: 2.0}               # SFT incomplete4
    assert milestone_steps(2, 0.5, 500) == {125: 0.5, 250: 1.0, 375: 1.5, 500: 2.0}                     # SFT complete4
    assert milestone_steps(1, 0.5, 250) == {125: 0.5, 250: 1.0}                                          # new SFT1
    assert milestone_steps(1, 0.5, 8, boundary=2) == {4: 0.5, 8: 1.0}                                   # smoke GRPO
    assert aligned_save_steps(100, 4) == 100 and aligned_save_steps(2, 2) == 2 and aligned_save_steps(3, 2) == 4
    assert grpo_steps_per_epoch(3000, 16, 16) == 3000


@pytest.fixture
def cfgs():
    return load_yaml("recipe/sft1_grpo2"), load_yaml("execution/auto")


def plan(cfgs, gib, bf16=True, cap=(8, 0), name="GPU"):
    recipe, execution = cfgs
    return choose_plan(gpu_name=name, memory_gib=gib, capability=cap, bf16=bf16, recipe=recipe, execution=execution)


def test_plan_tiers_keep_logical_batches(cfgs):
    a100_80 = plan(cfgs, 79.3)
    assert (a100_80.sft_micro, a100_80.sft_accum, a100_80.grpo_micro, a100_80.grpo_accum) == (48, 1, 16, 1)
    assert a100_80.vllm_gpu_memory_utilization == 0.30 and a100_80.grpo_steps_per_rollout == 4
    a100_40 = plan(cfgs, 39.4)
    assert a100_40.sft_micro * a100_40.sft_accum == 48 and a100_40.grpo_micro * a100_40.grpo_accum == 16
    l4 = plan(cfgs, 22.5)
    assert (l4.sft_micro, l4.grpo_micro) == (6, 2) and 0.5 < l4.vllm_gpu_memory_utilization <= 0.6


def test_plan_refuses_cards_without_bf16_or_memory(cfgs):
    with pytest.raises(RuntimeError, match="bf16"):
        plan(cfgs, 14.7, bf16=False, cap=(7, 5), name="Tesla T4")
    with pytest.raises(RuntimeError, match="bf16"):
        plan(cfgs, 31.7, bf16=False, cap=(7, 0), name="Tesla V100")
    with pytest.raises(RuntimeError, match="GiB"):
        plan(cfgs, 15.0, cap=(8, 9), name="RTX 4080")


def test_reward_summary_reports_rating_term_activity(tmp_path):
    r = make_reward(text=False)
    r.log_path = tmp_path / "reward_summary.jsonl"
    r([completion("high", "a")] * 4, item_key=["b1"] * 4)                       # all agree: no rating signal
    r([completion("high", "a")] * 3 + [completion("low", "b")], item_key=["b1"] * 4)
    r.flush(force=True)
    rows = [json.loads(line) for line in r.log_path.read_text().splitlines()]
    assert [row["rating_term_active_fraction"] for row in rows] == [0.0, 1.0]
    assert rows[1]["rating_group_shares"] == {"high": 0.75, "low": 0.25}


def test_alignment_diagnostics_never_change_the_reward(tmp_path, monkeypatch):
    import sys
    import types
    batch = [completion("high", "a b"), completion("high", "c d"), completion("high", "e"), completion("low", "f")]
    plain = make_reward()(batch, item_key=["b1"] * 4)

    r = make_reward()
    ref = np.eye(8, dtype=np.float32)[:4]
    r.reference_rating_probs = {"b1": {"low": 0.0, "neutral": 0.0, "high": 1.0}}
    r.reference_vectors = lambda item, key: ref if key == "high" else None
    logged = []
    fake = types.SimpleNamespace(run=object(), log=lambda d: logged.append(d))
    monkeypatch.setitem(sys.modules, "wandb", fake)
    r.log_path = tmp_path / "rs.jsonl"
    state = types.SimpleNamespace(global_step=12)
    with_diag = r(batch, item_key=["b1"] * 4, trainer_state=state)
    assert with_diag == plain                                    # diagnostics are read-only

    r.flush(force=True)
    row = json.loads(r.log_path.read_text().splitlines()[-1])
    assert row["rating_tv_vs_target"] == pytest.approx(0.1)      # q = (.75 high, .25 low) vs (.7, .1, .2)
    assert row["rating_tv_vs_panel64"] == pytest.approx(0.25)    # vs all-high panel
    assert row["text_dist_to_peers"] is not None and row["text_dist_to_panel64_humans"] is not None
    assert logged and logged[-1]["train/global_step"] == 12
    assert logged[-1]["align/share_high"] == 0.75 and "align/rating_tv_vs_panel64" in logged[-1]


def test_panel_reference_uses_all_64_reviews():
    import pandas as pd
    from conftest import synthetic_panel
    from gda.data import panel_reference
    panel = synthetic_panel(n_books=2)
    probs, rows = panel_reference(panel, sorted(panel["item_key"].unique()), GROUPED_3)
    for item, group in panel.groupby("item_key"):
        assert sum(probs[item].values()) == pytest.approx(1.0)
        assert sum(len(rows.get((item, lab), [])) for lab in GROUPED_3.labels) == 64
    assert isinstance(pd.Series(rows[next(iter(rows))]).iloc[0], (int, np.integer))
