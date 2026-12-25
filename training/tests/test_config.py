from pathlib import Path

import pytest

from gda.config import Paths, build_context

DRIVE = "/content/drive/MyDrive/Distributional_Alignment/Openended_Text_Exploration"


def test_colab_context_resolves_the_01_folder():
    ctx = build_context("nested_reps10", "complete4", 1, env="colab")
    assert ctx.paths.resolve(ctx.data["dataset_manifest"]) == Path(
        DRIVE + "/data/goodreads/processed/incomplete_trace_fixed_panel/stratified/"
        "K64_visible25_train3000_test750/dataset_manifest.json")
    assert ctx.seeds["selection"] == 20260926 and not ctx.smoke
    assert ctx.run_dir.parent == Path(DRIVE) / "runs"


def test_cluster_aliases_relocate_manifest_paths(monkeypatch):
    monkeypatch.setenv("GDA_PROJECT_ROOT", "/project/lab/goodreads_da")
    ctx = build_context("nested_reps10", "complete8", 2, env="cluster")
    stored_in_manifest = DRIVE + "/data/goodreads/processed/x/prompts/train.jsonl"
    assert ctx.paths.resolve(stored_in_manifest) == Path("/project/lab/goodreads_da/data/goodreads/processed/x/prompts/train.jsonl")
    assert ctx.env["hf_offline"] is True


def test_cluster_requires_project_root(monkeypatch):
    monkeypatch.delenv("GDA_PROJECT_ROOT", raising=False)
    with pytest.raises(KeyError, match="GDA_PROJECT_ROOT"):
        build_context("nested_reps10", "complete8", 1, env="cluster")


def test_smoke_overlay_and_separate_folder():
    real = build_context("nested_reps10", "complete4", 1, env="colab")
    smoke = build_context("nested_reps10", "complete4", 1, env="colab", smoke=True)
    assert smoke.run_name.endswith("_SMOKE") and smoke.run_name != real.run_name
    assert smoke.data["train_books_limit"] == 8 and smoke.recipe["grpo"]["num_generations"] == 4
    assert real.recipe["grpo"]["num_generations"] == 16 and real.recipe["sft"]["epochs"] == 1


def test_overrides_change_identity_only_for_science_layers():
    base = build_context("nested_reps10", "complete4", 1, env="colab")
    lr = build_context("nested_reps10", "complete4", 1, env="colab", overrides=["recipe.sft.learning_rate=2e-5"])
    micro = build_context("nested_reps10", "complete4", 1, env="colab",
                          overrides=["execution.physical_batch.sft_micro_rows=12"])
    assert lr.run_name != base.run_name and lr.recipe["sft"]["learning_rate"] == 2e-5
    assert micro.run_name == base.run_name           # how a run executes never renames it
    with pytest.raises(KeyError):
        build_context("nested_reps10", "complete4", 1, env="colab", overrides=["recipe.sft.learning_rat=1"])


def test_unknown_arm_lists_enabled_arms():
    with pytest.raises(KeyError, match="complete4"):
        build_context("nested_reps10", "incomplete4", 1, env="colab")


def test_paths_never_accept_parent_traversal():
    p = Paths({"project_root": "/x", "scratch": "/tmp/s"})
    with pytest.raises(ValueError):
        p.resolve("../etc/passwd")
