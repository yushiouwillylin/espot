import copy
from pathlib import Path

import pytest

from gda.study import FULL_PANEL, TRAINING_STREAMS, expand, load

STUDY = Path(__file__).resolve().parents[1] / "configs" / "study" / "nested_reps10.yaml"


@pytest.fixture
def cfg():
    return load(STUDY)


def arms_of(runs):
    return sorted({r.arm for r in runs})


def test_complete_only_grid(cfg):
    runs = expand(cfg)
    assert arms_of(runs) == ["complete16", "complete32", "complete4", "complete8", "full64"]
    assert len(runs) == 5 * 10


def test_incomplete_switch_adds_four_arms_and_keeps_full64_once(cfg):
    on = copy.deepcopy(cfg)
    on["conditions"]["incomplete"]["enabled"] = True
    runs = expand(on)
    assert len(runs) == 9 * 10
    assert sum(r.arm == "full64" for r in runs) == 10
    assert {"incomplete4", "incomplete32"} <= set(arms_of(runs))


def test_incomplete_only(cfg):
    only = copy.deepcopy(cfg)
    only["conditions"]["complete"]["enabled"] = False
    only["conditions"]["incomplete"]["enabled"] = True
    assert arms_of(expand(only)) == ["full64", "incomplete16", "incomplete32", "incomplete4", "incomplete8"]


def test_nothing_enabled_is_an_error(cfg):
    off = copy.deepcopy(cfg)
    off["conditions"]["complete"]["enabled"] = False
    with pytest.raises(ValueError):
        expand(off)


def test_arms_in_a_replicate_share_seeds_and_replicates_differ(cfg):
    runs = expand(cfg)
    rep1 = [r for r in runs if r.replicate == 1 and r.complete_k < FULL_PANEL]
    assert len({tuple(sorted(r.seeds.items())) for r in rep1}) == 1
    lora = {r.replicate: r.seeds["lora_init"] for r in runs}
    assert len(set(lora.values())) == 10


def test_streams_are_distinct_within_a_replicate(cfg):
    seeds = expand(cfg)[0].seeds
    values = [seeds[s] for s in TRAINING_STREAMS]
    assert len(set(values)) == len(values)


def test_replicate_1_reuses_existing_selection_family(cfg):
    runs = expand(cfg)
    rep1 = [r for r in runs if r.replicate == 1 and r.complete_k < FULL_PANEL]
    assert {r.seeds["selection"] for r in rep1} == {20260926}
    assert all(r.seeds["selection"] is None for r in runs if r.arm == "full64")


def test_fixed_selection_toggle(cfg):
    fixed = copy.deepcopy(cfg)
    fixed["replicates"]["vary"]["selection"] = False
    sel = {r.seeds["selection"] for r in expand(fixed) if r.complete_k < FULL_PANEL}
    assert sel == {20260926}


def test_decomposition_block_pins_selection_only(cfg):
    dec = copy.deepcopy(cfg)
    dec["decomposition"]["enabled"] = True
    runs = expand(dec)
    extra = [r for r in runs if r.block == "decomposition"]
    assert len(runs) == 50 + 5 and len(extra) == 5
    assert {r.seeds["selection"] for r in extra} == {20260926}
    assert len({r.seeds["lora_init"] for r in extra}) == 5


def test_run_names_unique_and_stable(cfg):
    a, b = expand(cfg), expand(copy.deepcopy(cfg))
    assert [r.run_name for r in a] == [r.run_name for r in b]
    assert len({r.run_name for r in a}) == len(a)


def test_recipe_change_renames_every_run(cfg):
    other = copy.deepcopy(cfg)
    other["recipe"] = "recipe/sft2_grpo2"
    a, b = expand(cfg), expand(other)
    assert not {r.run_name for r in a} & {r.run_name for r in b}


def test_every_seed_is_accepted_by_numpy_and_torch_style_setters(cfg):
    """transformers.set_seed calls np.random.seed, which rejects seeds >= 2**32 (Colab smoke failure)."""
    import numpy as np
    on = copy.deepcopy(cfg)
    on["decomposition"]["enabled"] = True
    on["conditions"]["incomplete"]["enabled"] = True
    for run in expand(on):
        for name, seed in run.seeds.items():
            if seed is None:
                continue
            assert 0 <= seed < 2**31, (name, seed)
            np.random.seed(seed)
