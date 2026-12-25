"""SFT-only ablation (2+0, 3+0): the pure parts, no torch/GPU."""
import json
import re

import pytest

from gda import sft_continue as sc
from gda.cli import main
from gda.config import REPO_ROOT, build_context, write_json_atomic
from gda.records import commit_adapter
from gda.study import SEED_MOD

RECIPE_LORA = {"lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]}}


def ctx_for(tmp_path, monkeypatch, rep=5, profile=""):
    monkeypatch.setenv("GDA_PROJECT_ROOT", str(tmp_path))
    return build_context("nested_reps10", "full64", rep, env="slurm", profile=profile)


def fake_adapter(path, step=4000, max_steps=4000, cfg=None):
    path.mkdir(parents=True)
    (path / "adapter_model.safetensors").write_bytes(b"weights-" + str(step).encode())
    config = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["v_proj", "q_proj"]}
    config.update(cfg or {})
    (path / "adapter_config.json").write_text(json.dumps(config))
    commit_adapter(path, "sft", "final", step, {"max_steps": max_steps})
    return path


def test_seeds_and_run_name_match_the_trained_study(tmp_path, monkeypatch):
    # Values read from the cluster run's run_contract.json (full64 replicate 5, Drive).
    ctx = ctx_for(tmp_path, monkeypatch)
    assert ctx.run_name == "nested_reps10_v1_full64_rep05_17c4a307"
    assert ctx.seeds["sft_data_order"] == 1843064928 and ctx.seeds["sft_dropout"] == 2070798381


def test_epoch_chain_and_paths(tmp_path):
    assert sc.init_adapter_path(tmp_path, 2) == tmp_path / "sft" / "final_adapter"
    assert sc.init_adapter_path(tmp_path, 3) == tmp_path / "sft_continue" / "epoch_2" / "final_adapter"
    assert sc.continuation_dir(tmp_path, 3) == tmp_path / "sft_continue" / "epoch_3"
    with pytest.raises(ValueError):
        sc.init_adapter_path(tmp_path, 1)


def test_data_order_is_the_longer_runs_epoch():
    # Same formula and stride as gda.sft's replayable sampler (checked against its source).
    src = (REPO_ROOT / "src" / "gda" / "sft.py").read_text()
    assert re.search(r"self\.seed \+ 1_000_003 \* self\.epoch\) % \(2\*\*63 - 1\)", src)
    assert sc.SAMPLER_EPOCH_STRIDE == 1_000_003
    assert sc.sampler_epoch_index(2) == 1 and sc.sampler_epoch_index(3) == 2
    assert sc.sampler_generator_seed(10, 0) == 10                 # epoch 1 of the study = index 0
    assert sc.sampler_generator_seed(10, 2) == 10 + 2 * 1_000_003


def test_offset_sampler_keeps_the_offset_epoch():
    class Inner:
        epoch = 0
        def __iter__(self):
            return iter([self.epoch])
        def __len__(self):
            return 1

    inner = Inner()
    s = sc.EpochOffsetSamplerMixin(inner, offset=2)
    assert inner.epoch == 2
    s.set_epoch(0)                     # Trainer / Accelerate call this with the process's epoch 0
    assert list(s) == [2] and len(s) == 1


def test_dropout_seed_is_derived_and_distinct():
    a, b = sc.dropout_seed(2070798381, 2), sc.dropout_seed(2070798381, 3)
    assert a != b and 0 <= a < SEED_MOD and a != 2070798381
    assert a == sc.dropout_seed(2070798381, 2)


def test_init_step_problem():
    assert sc.init_step_problem({"global_step": 4000, "max_steps": 4000}, 4000) is None
    assert "not a finished stage" in sc.init_step_problem({"global_step": 2000, "max_steps": 4000}, 4000)
    assert "not trained on this data" in sc.init_step_problem({"global_step": 500, "max_steps": 500}, 4000)
    assert sc.init_step_problem({"global_step": 4, "max_steps": 4}, 4000, real_run=False) is None
    assert sc.expected_steps(192_000, 48) == 4000


def test_adapter_checks(tmp_path):
    good = fake_adapter(tmp_path / "good")
    assert sc.adapter_problems(good, RECIPE_LORA) == []
    assert len(sc.adapter_digest(good)) == 64
    bad = fake_adapter(tmp_path / "bad", cfg={"r": 16})
    assert any("r=16" in p for p in sc.adapter_problems(bad, RECIPE_LORA))
    (good / "adapter_model.safetensors").write_bytes(b"weights-9999")   # same size, other bytes
    assert any("sha256" in p for p in sc.adapter_problems(good, RECIPE_LORA))
    assert sc.adapter_problems(tmp_path / "none", RECIPE_LORA)


def test_run_identity_and_cli_check(tmp_path, monkeypatch, capsys):
    ctx = ctx_for(tmp_path, monkeypatch)
    assert "missing" in sc.check_run_identity(ctx)[0]
    write_json_atomic(ctx.science(), ctx.run_dir / "science.json")
    assert sc.check_run_identity(ctx) == []
    other = ctx_for(tmp_path, monkeypatch, rep=6)
    write_json_atomic(ctx.science(), other.run_dir / "science.json")      # rep 5's identity in rep 6's folder
    assert sc.check_run_identity(other)

    assert sc.status(ctx, 2).init_problems                                  # no 1+0 adapter yet
    fake_adapter(ctx.run_dir / "sft" / "final_adapter")
    st2, st3 = sc.status(ctx, 2), sc.status(ctx, 3)
    assert st2.init_problems == [] and not st2.done and st3.init_problems   # 3+0 waits for 2+0
    assert main(["sft-continue", "--arm", "full64", "--replicate", "5", "--check", "--env", "slurm"]) == 0
    out = capsys.readouterr().out
    assert "2+0 ready" in out and "3+0 blocked" in out
    # another replicate's folder that is missing entirely makes --check fail (exit 1)
    assert main(["sft-continue", "--arm", "full64", "--check", "--env", "slurm"]) == 1


def test_training_requires_one_run_and_epoch(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GDA_PROJECT_ROOT", str(tmp_path))
    assert main(["sft-continue", "--arm", "full64", "--replicate", "1", "--env", "slurm"]) == 1
    assert main(["sft-continue", "--arm", "full64", "--to-epoch", "2", "--env", "slurm"]) == 1


def test_hub_plan_takes_only_committed_adapters(tmp_path):
    from gda.hub import plan_uploads, stage
    runs = tmp_path / "runs"
    run = runs / "nested_reps10_v1_full64_rep05_17c4a307"
    fake_adapter(run / "sft" / "final_adapter")
    fake_adapter(run / "grpo" / "final_adapter", step=6000, max_steps=6000)
    fake_adapter(run / "sft_continue" / "epoch_2" / "final_adapter")
    (run / "sft_continue" / "epoch_3" / "final_adapter").mkdir(parents=True)   # not committed
    fake_adapter(runs / "nested_reps10_v1_complete4_rep05_0123abcd" / "sft" / "final_adapter")
    plan = plan_uploads(runs)
    assert [p["dest"] for p in plan] == ["full64/rep05/sft1_espot0", "full64/rep05/sft1_espot2",
                                         "full64/rep05/sft2_espot0"]
    out = stage(plan, tmp_path / "stage")
    assert sorted(x.name for x in (out / "full64/rep05/sft2_espot0").iterdir()) == \
        ["adapter_config.json", "adapter_model.safetensors", "provenance.json"]


def test_resume_keeps_the_checkpoints_split(tmp_path):
    ck = tmp_path / "checkpoint-1000"
    ck.mkdir()
    assert sc.resume_split(None, 48, 48, 1) == (48, 1, "")                 # fresh epoch: this GPU's plan
    (ck / "trainer_state.json").write_text(json.dumps({"train_batch_size": 16, "global_step": 1000}))
    assert sc.resume_split(ck, 48, 16, 3) == (16, 3, "")                   # same split: nothing to do
    micro, accum, note = sc.resume_split(ck, 48, 48, 1)                     # L40S checkpoint, H200 resume
    assert (micro, accum) == (16, 3) and "16x3" in note and micro * accum == 48
    (ck / "trainer_state.json").write_text(json.dumps({"train_batch_size": 7}))
    with pytest.raises(RuntimeError):
        sc.resume_split(ck, 48, 16, 3)


def test_any_48gb_or_larger_gpu_gets_the_same_logical_batch():
    from gda.config import load_yaml
    from gda.gpu import choose_plan
    recipe = load_yaml(REPO_ROOT / "configs/recipe/sft1_grpo2.yaml")
    execution = load_yaml(REPO_ROOT / "configs/execution/auto.yaml")
    pinned = json.loads(json.dumps(execution))
    pinned["physical_batch"]["sft_micro_rows"] = 16                          # site.env.torch default
    for name, gib in [("NVIDIA RTX A6000", 47.4), ("NVIDIA L40S", 44.4), ("NVIDIA H200", 139.8),
                      ("NVIDIA A100-SXM4-80GB", 79.2), ("NVIDIA L4", 22.0)]:
        auto = choose_plan(gpu_name=name, memory_gib=gib, capability=(8, 9), bf16=True,
                           recipe=recipe, execution=execution)
        assert auto.sft_micro * auto.sft_accum == 48
        fixed = choose_plan(gpu_name=name, memory_gib=gib, capability=(8, 9), bf16=True,
                            recipe=recipe, execution=pinned)
        assert (fixed.sft_micro, fixed.sft_accum) == (16, 3)
