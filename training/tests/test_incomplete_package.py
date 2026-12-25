"""The incomplete-review package: study pairing, opt-in speed tiers, preflight shapes, package.env."""
import os
import subprocess
from pathlib import Path

import pytest

from gda.config import build_context, load_yaml, stable_hash
from gda.gpu import choose_plan
from gda.preflight import advice, grpo_shape, sft_shape
from gda.progress import full_run_steps
from gda.study import expand

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "slurm"


# ------------------------------------------------------------------- study
@pytest.fixture
def studies(monkeypatch, tmp_path):
    monkeypatch.setenv("GDA_PROJECT_ROOT", str(tmp_path))
    ctx = build_context("nested_reps10_incomplete", "incomplete4", 1, env="slurm")
    rh = ctx.run.recipe_hash
    return (expand(load_yaml("study/nested_reps10"), recipe_hash=rh),
            expand(load_yaml("study/nested_reps10_incomplete"), recipe_hash=rh), ctx)


def test_incomplete_study_is_50_runs_over_all_five_budgets(studies):
    _, inc, _ = studies
    assert len(inc) == 50
    assert sorted({r.arm for r in inc}) == ["full64", "incomplete16", "incomplete32", "incomplete4", "incomplete8"]
    assert {r.replicate for r in inc} == set(range(1, 11))
    assert all(r.rating_only == "all" for r in inc if r.arm != "full64")


def test_incomplete_runs_pair_with_complete_runs(studies):
    comp, inc, _ = studies
    by = {(r.arm, r.replicate): r for r in comp}
    for r in inc:
        twin = by[("full64" if r.arm == "full64" else r.arm.replace("incomplete", "complete"), r.replicate)]
        assert r.seeds == twin.seeds                       # same 7 seeds and nested reviews per replicate
        assert (r.run_name == twin.run_name) == (r.arm == "full64")   # full64 is literally the same run
    assert {r.seeds["selection"] for r in inc if r.replicate == 1} == {20260926, None}


def test_complete_study_is_untouched(studies):
    comp, _, _ = studies
    assert stable_hash([[r.run_name, r.seeds] for r in comp], 16) == "214cbb2a59bfe724"


def test_incomplete_steps(studies):
    _, _, ctx = studies
    for k in (32, 16, 8, 4):
        assert full_run_steps(ctx.study, ctx.recipe, ctx.data, k, "all") == {"sft": 4000, "grpo": 6000}


# --------------------------------------------------------------- speed tiers
def _plan(gib, speed="standard", name="GPU", cap=(9, 0)):
    ex = load_yaml("execution/auto")
    ex["physical_batch"]["speed"] = speed
    return choose_plan(gpu_name=name, memory_gib=gib, capability=cap, bf16=True,
                       recipe=load_yaml("recipe/sft1_grpo2"), execution=ex)


@pytest.mark.parametrize("gib", [139.8, 79.2, 47.4, 44.99, 22.0])
def test_standard_speed_is_unchanged(gib):
    p = _plan(gib)
    assert p.speed == "standard" and p.sft_gradient_checkpointing and p.grpo_gradient_checkpointing
    expected = {139.8: (48, 16), 79.2: (48, 16), 47.4: (16, 8), 44.99: (16, 8), 22.0: (6, 2)}[gib]
    assert (p.sft_micro, p.grpo_micro) == expected
    assert p.vllm_gpu_memory_utilization == round(min(0.60, max(0.30, 12.5 / gib)), 3)


def test_fast_h200():
    p = _plan(139.8, "fast", "NVIDIA H200")
    assert (p.sft_micro, p.sft_accum, p.grpo_micro, p.grpo_accum) == (48, 1, 8, 2)
    assert p.sft_gradient_checkpointing and not p.grpo_gradient_checkpointing
    assert p.vllm_gpu_memory_utilization == round(20 / 139.8, 3)          # 20 GiB, not a 30% floor


def test_fast_l40_and_a6000_class():
    for gib in (44.99, 47.4):                                              # L40/L40S, A6000
        p = _plan(gib, "fast", "NVIDIA L40", (8, 9))
        assert (p.sft_micro, p.grpo_micro, p.grpo_accum) == (16, 16, 1) and p.grpo_gradient_checkpointing


def test_fast_keeps_logical_batches_everywhere():
    for gib in (139.8, 79.2, 44.99, 22.0):
        p = _plan(gib, "fast")
        assert p.sft_micro * p.sft_accum == 48 and p.grpo_micro * p.grpo_accum == 16


def test_unknown_speed_is_refused():
    with pytest.raises(ValueError, match="standard or fast"):
        _plan(80, "turbo")


# ---------------------------------------------------------------- preflight
def test_preflight_shapes_are_worst_case():
    p = _plan(139.8, "fast")
    assert sft_shape(p, 1799) == (48, 1799)
    assert grpo_shape(p, 1030, 768) == (8, 1030, 768)
    assert "grpo_micro_completions=4" in advice("grpo", p) and "GDA_SPEED=standard" in advice("grpo", p)
    assert "GDA_SPEED" not in advice("sft", _plan(44.99))


# ------------------------------------------------------------- package.env
def _bash(script, env):
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)


def test_package_env_defaults_and_overrides(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GDA_", "PYTHONPATH"))}
    env.update(HOME=str(tmp_path), USER="tester")
    show = 'echo "$GDA_REPO|$GDA_STUDY|$GDA_TEST_ARM|$PYTHONPATH"'
    out = _bash(f"set -euo pipefail; source {SCRIPTS / 'package.env'}; {show}", env)
    repo, study, arm, pythonpath = out.stdout.strip().split("|")
    assert Path(repo) == REPO and study == "nested_reps10" and arm == "complete4"
    assert pythonpath.split(":")[0] == str(REPO / "src")
    out = _bash(f"set -euo pipefail; export GDA_STUDY=nested_reps10_incomplete GDA_TEST_ARM=incomplete4; "
                f"source {SCRIPTS / 'package.env'}; {show}", env)
    _, study, arm, _ = out.stdout.strip().split("|")
    assert study == "nested_reps10_incomplete" and arm == "incomplete4"


def test_cli_defaults_to_the_package_study(monkeypatch, capsys, tmp_path):
    from gda.cli import main
    monkeypatch.setenv("GDA_STUDY", "nested_reps10_incomplete")
    assert main(["plan", "--env", "colab", "--set", f"env.project_root={tmp_path}"]) == 0
    out = capsys.readouterr().out
    assert "50 runs" in out and "incomplete4" in out
    assert not any(line.startswith("complete") for line in out.splitlines())
