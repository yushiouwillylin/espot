import hashlib
import json
import tarfile

import pytest

from gda.cli import main
from gda.config import build_context, load_yaml
from gda.progress import (cleanable, full_run_steps, progress_line, project, remove, stage_state,
                          steady_sec_per_step, write_bundle)
from test_legacy01_integration import ctx_for, project as project_fixture  # noqa: F401 (fixture)

project_dir = project_fixture


# ------------------------------------------------------------------ profiles
def test_pilot_profile_keeps_the_recipe_and_caps_steps(monkeypatch, tmp_path):
    monkeypatch.setenv("GDA_PROJECT_ROOT", str(tmp_path))
    real = build_context("nested_reps10", "complete4", 1, env="insomnia")
    pilot = build_context("nested_reps10", "complete4", 1, env="insomnia", profile="pilot")
    assert pilot.recipe == real.recipe and pilot.data == real.data          # the real recipe, all books
    assert pilot.execution["limits"]["max_steps"] == {"sft": 60, "grpo": 80}
    assert pilot.run_name.endswith("_PILOT") and pilot.run_name != real.run_name
    assert real.paths.project_root == tmp_path and not real.paths.stage_models
    assert real.env["hf_offline"] is True


def test_step_limits_are_refused_on_real_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("GDA_PROJECT_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="never on a real run"):
        build_context("nested_reps10", "complete4", 1, env="insomnia", overrides=["execution.limits.max_steps.grpo=8"])


def test_pilot_grpo_cap_is_a_whole_number_of_rollouts():
    rec, pilot = load_yaml("recipe/sft1_grpo2"), load_yaml("pilot")
    steps_per_rollout = rec["grpo"]["books_per_rollout"] * rec["grpo"]["num_generations"] // rec["grpo"]["completions_per_step"]
    assert pilot["execution"]["limits"]["max_steps"]["grpo"] % steps_per_rollout == 0
    assert pilot["execution"]["checkpointing"]["rolling_every_steps"] % steps_per_rollout == 0
    assert pilot["execution"]["checkpointing"]["rolling_every_steps"] < pilot["execution"]["limits"]["max_steps"]["grpo"]


# ---------------------------------------------------------------- projection
def test_full_run_steps_match_the_recipe():
    study, rec, data = load_yaml("study/nested_reps10"), load_yaml("recipe/sft1_grpo2"), load_yaml("data/stratified_k64_legacy01")
    assert full_run_steps(study, rec, data, 4, "none") == {"sft": 250, "grpo": 6000}     # 3000 x 4 / 48, 1 epoch
    assert full_run_steps(study, rec, data, 64, "none") == {"sft": 4000, "grpo": 6000}
    assert full_run_steps(study, rec, data, 4, "all") == {"sft": 4000, "grpo": 6000}     # incomplete: 64 records


def test_steady_speed_skips_warmup_and_uses_latest_segment():
    hist = [{"status": "started", "step": 0, "time": 0.0}]
    hist += [{"status": "running", "step": s, "time": 300.0 + 5.0 * s} for s in range(5, 45, 5)]   # 300 s warm-up
    hist += [{"status": "resumed", "step": 40, "time": 10_000.0}]
    hist += [{"status": "running", "step": s, "time": 10_100.0 + 2.0 * (s - 40)} for s in range(45, 85, 5)]
    assert steady_sec_per_step(hist) == pytest.approx(2.0)
    assert steady_sec_per_step(hist[:9]) == pytest.approx(5.0)


def test_projection_counts_jobs_under_12_hours():
    rows = project({"sft": 3.0, "grpo": 8.0}, {"complete4": {"sft": 250, "grpo": 6000}})
    r = rows[0]
    assert r["grpo_hours"] == pytest.approx((6000 * 8 + 360) / 3600, abs=0.01)
    assert r["jobs_of_12h"] == 2                                         # ~13.6 h needs one resubmission


def test_stage_state_flags_stale_runs(tmp_path):
    (tmp_path / "progress").mkdir()
    rec = {"status": "running", "time": 1000.0, "step": 10, "max_steps": 100, "eta_sec": 900,
           "metrics": {"loss": 0.5, "reward": 1.2}, "job": "42"}
    (tmp_path / "progress" / "grpo_latest.json").write_text(json.dumps(rec))
    assert stage_state(tmp_path, "grpo", False, now=1100.0)["state"] == "running"
    assert stage_state(tmp_path, "grpo", False, now=1000.0 + 3600)["state"] == "STALE?"
    assert stage_state(tmp_path, "grpo", True, now=1100.0)["state"] == "done"
    line = progress_line("x_run", {"sft": {"state": "done"}, "grpo": stage_state(tmp_path, "grpo", False, now=1100.0)})
    assert "10/100" in line and "reward 1.2" in line and "job 42" in line


# ------------------------------------------------------------------- cleanup
def test_clean_only_touches_checkpoints_of_finished_stages(tmp_path):
    run = tmp_path / "runs" / "r1"
    for p in ["sft/checkpoint-100", "sft/checkpoint-200", "sft/final_adapter", "grpo/checkpoint-40",
              "permanent_epoch_adapters/sft/epoch_0p50"]:
        (run / p).mkdir(parents=True)
    targets = cleanable(run, {"sft": True, "grpo": False})
    assert [t.name for t in targets] == ["checkpoint-100", "checkpoint-200"]
    remove(targets, tmp_path)
    assert (run / "sft/final_adapter").is_dir() and (run / "grpo/checkpoint-40").is_dir()
    assert (run / "permanent_epoch_adapters/sft/epoch_0p50").is_dir()
    outside = tmp_path.parent / "elsewhere"
    outside.mkdir(exist_ok=True)
    with pytest.raises(RuntimeError):
        remove([outside], tmp_path)


def test_cli_inspect_commands_on_an_empty_project(tmp_path, capsys):
    common = ["--env", "colab", "--set", f"env.project_root={tmp_path}"]
    assert main(["where", "--arm", "complete4", "--replicate", "2", "--profile", "pilot", *common]) == 0
    assert capsys.readouterr().out.strip().endswith("_PILOT")
    assert main(["progress", "--profile", "pilot", *common]) == 0
    assert "No run folders yet" in capsys.readouterr().out
    assert main(["clean", *common]) == 0
    assert "dry run" in capsys.readouterr().out
    assert main(["clean", "--remove-test-runs", *common]) == 1           # never on real runs


# -------------------------------------------------------------------- bundle
def test_bundle_ships_exactly_the_panel_files(project_dir, tmp_path):
    from gda.data import load_panel, panel_source_files
    root, _ = project_dir
    ctx = ctx_for(root)
    load_panel(ctx, verbose=False)
    files = panel_source_files(ctx)
    assert len(files) == 9 and all(f.is_relative_to(root) for f in files)
    info = write_bundle(files, root, tmp_path / "out" / "bundle.tar")
    dest = tmp_path / "cluster_root"
    with tarfile.open(info["out"]) as tar:
        tar.extractall(dest, filter="data")
    sums = (dest / "GDA_BUNDLE_SHA256SUMS").read_text().splitlines()
    assert len(sums) == 9
    for line in sums:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == digest
    # the extracted copy is a working project root: the panel loads from it
    moved = ctx_for(dest)
    assert len(load_panel(moved, verbose=False).items) == len(load_panel(ctx, verbose=False).items)


# ------------------------------------------------------ plan check on restart
class _Plan:
    def __init__(self, grpo_micro):
        self.grpo_micro = grpo_micro

    def to_dict(self):
        return {"gpu_name": "L40S", "grpo_micro": self.grpo_micro}


def test_changed_batch_split_allowed_until_a_stage_has_checkpoints(project_dir):
    from gda.data import load_panel
    from gda.pipeline import build_training_view
    from gda.prompts import GROUPED_3
    from gda.records import write_run_records
    root, _ = project_dir
    ctx = ctx_for(root)
    panel = load_panel(ctx, verbose=False)
    view = build_training_view(ctx, panel, GROUPED_3)
    write_run_records(ctx, panel, view, _Plan(16))
    write_run_records(ctx, panel, view, _Plan(8))        # OOM before any save: restart with a smaller split
    (ctx.run_dir / "grpo" / "checkpoint-100").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="would resume from checkpoints"):
        write_run_records(ctx, panel, view, _Plan(4))
    write_run_records(ctx, panel, view, _Plan(8))        # same plan: resume allowed


def test_generic_slurm_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GDA_PROJECT_ROOT", str(tmp_path))
    ctx = build_context("nested_reps10", "complete4", 6, env="slurm")
    assert ctx.paths.project_root == tmp_path and ctx.env["hf_offline"] is True
    other = build_context("nested_reps10", "complete4", 6, env="insomnia")
    assert ctx.run_name == other.run_name and ctx.seeds == other.seeds      # same run on any cluster


def test_site_env_refuses_unfilled_values(tmp_path):
    import os
    import subprocess
    from pathlib import Path
    site = Path(__file__).resolve().parents[1] / "scripts" / "slurm" / "site.env"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GDA_", "WANDB_"))}
    env.update(HOME=str(tmp_path), USER="tester")
    bad = subprocess.run(["bash", "-c", f"source {site} && echo sourced"], env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and "fill in" in bad.stderr and "sourced" not in bad.stdout
    env.update(GDA_PROJECT_ROOT=str(tmp_path), GDA_ACCOUNT="acct")
    ok = subprocess.run(["bash", "-c", f"set -euo pipefail; source {site}; echo ${{WANDB_MODE-unset}}"],
                        env=env, capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "unset"


# ------------------------------------------------ adapters carry LoRA weights only
class _FakeLora:
    def save_pretrained(self, path):
        from pathlib import Path
        Path(path, "adapter_config.json").write_text("{}")
        Path(path, "adapter_model.safetensors").write_bytes(b"\0" * 16)


class _FakeTokenizer:
    def __init__(self):
        self.calls = 0

    def save_pretrained(self, path):
        from pathlib import Path
        self.calls += 1
        Path(path).mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
            Path(path, name).write_text("x")


def test_adapters_have_no_tokenizer_and_the_run_has_one(tmp_path):
    import types
    from gda.records import save_lora, save_run_tokenizer
    save_lora(_FakeLora(), tmp_path / "grpo" / "final_adapter")
    save_lora(types.SimpleNamespace(module=_FakeLora()), tmp_path / "permanent_epoch_adapters" / "grpo" / "epoch_0p50")
    for d in (tmp_path / "grpo" / "final_adapter", tmp_path / "permanent_epoch_adapters" / "grpo" / "epoch_0p50"):
        assert sorted(p.name for p in d.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    tok = _FakeTokenizer()
    (tmp_path / "tokenizer").mkdir()                       # half-written copy from a killed job
    save_run_tokenizer(tmp_path, tok)
    save_run_tokenizer(tmp_path, tok)                      # second call: already there, no rewrite
    assert tok.calls == 1 and (tmp_path / "tokenizer" / "tokenizer.json").is_file()
    assert not (tmp_path / ".tokenizer.tmp").exists()
