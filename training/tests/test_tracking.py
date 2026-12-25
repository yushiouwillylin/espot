import sys
import types

from gda import tracking
from gda.config import build_context


def _ctx(tmp_path, report_to="wandb", profile=None):
    return build_context("nested_reps10", "complete8", 3, env="colab", profile=profile,
                         overrides=[f"env.project_root={tmp_path}", f"env.scratch={tmp_path / 's'}",
                                    f"execution.tracking.report_to={report_to}"])


class _Plan:
    gpu_name = "NVIDIA L40S"

    def to_dict(self):
        return {"gpu_name": self.gpu_name}


def _fake_wandb(monkeypatch):
    calls = {"init": [], "finish": 0}
    fake = types.SimpleNamespace(run=None)

    def init(**kw):
        calls["init"].append(kw)
        fake.run = object()
        return fake.run

    def finish():
        calls["finish"] += 1
        fake.run = None

    fake.init, fake.finish = init, finish
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return calls


def test_off_by_default_is_a_no_op(tmp_path, monkeypatch):
    calls = _fake_wandb(monkeypatch)
    assert tracking.start(_ctx(tmp_path, "none"), "sft") is None and calls["init"] == []


def test_online_run_keeps_one_id_across_resubmissions(tmp_path, monkeypatch):
    calls = _fake_wandb(monkeypatch)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    ctx = _ctx(tmp_path)
    for resub in ("0", "2"):
        monkeypatch.setenv("GDA_RESUBMITS", resub)
        tracking.start(ctx, "grpo", _Plan())
        tracking.finish()
    a, b = calls["init"]
    assert a["id"] == b["id"] and a["resume"] == "allow" and calls["finish"] == 2
    assert a["group"] == ctx.run_name and a["job_type"] == "grpo"
    assert {"complete8", "rep03", "grpo", "real", "L40S"} <= set(a["tags"])
    assert a["config"]["science"]["seeds"] == ctx.seeds                     # the full science config
    assert tracking.run_id(ctx.run_name, "sft") != a["id"]                 # SFT and GRPO are separate runs


def test_offline_parts_are_separate_runs_in_one_group(tmp_path, monkeypatch):
    calls = _fake_wandb(monkeypatch)
    monkeypatch.setenv("WANDB_MODE", "offline")
    ctx = _ctx(tmp_path, profile="pilot")
    for resub in ("0", "1"):
        monkeypatch.setenv("GDA_RESUBMITS", resub)
        tracking.start(ctx, "grpo")
        tracking.finish()
    a, b = calls["init"]
    assert a["id"] != b["id"] and a["group"] == b["group"] and b["name"].endswith("-part1")
    assert "pilot" in a["tags"]
