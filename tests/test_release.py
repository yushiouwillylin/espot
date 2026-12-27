"""Checks that tie the release together (CPU only, no models):

* the example notebooks use the same prompt as training and evaluation;
* the fixture evaluation config scores exactly like the paper's configs/eval.yaml;
* the smoke path lines up: synthetic fixture -> training run records -> evaluation run discovery and panel build;
* the notebooks are clean: valid JSON, no outputs, no private paths, code cells that parse.

Run from the repository root:  PYTHONPATH=training/src:evaluation python -m pytest -q tests
"""
import ast
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted([*ROOT.glob("examples/*.ipynb"), *ROOT.glob("release/*.ipynb")])
PRIVATE = ["insomnia001", "/depts/free/users/", "torch_pr_"]          # cluster paths and accounts
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.(edu|com|org)\b")


def _cells(nb_path, kind="code"):
    nb = json.loads(nb_path.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == kind]


# ------------------------------------------------------------------ prompt
def test_try_adapters_prompt_matches_training_and_evaluation():
    from gda.prompts import GROUPED_3 as TRAIN
    from gda_eval.schema import GROUPED_3 as EVAL
    code = "\n".join(_cells(ROOT / "examples" / "02_try_adapters.ipynb"))
    ns = {}
    for name in ("SYSTEM_MESSAGE", "TASK_MESSAGE"):
        block = re.search(rf"^{name} = \(.*?^\)", code, re.S | re.M).group(0)
        exec(block, ns)
    assert ns["SYSTEM_MESSAGE"] == TRAIN.system_message == EVAL.system_message
    assert ns["TASK_MESSAGE"] == TRAIN.task_message == EVAL.full_task


# ------------------------------------------------------------------ fixture eval config
def test_fixture_eval_config_scores_like_the_paper():
    paper = yaml.safe_load((ROOT / "evaluation/configs/eval.yaml").read_text())
    fixture = yaml.safe_load((ROOT / "evaluation/configs/eval_fixture.yaml").read_text())
    for key in ("generation", "vllm", "features", "metrics", "ppl", "base_model", "checkpoints", "comparison",
                "rating_mode", "human_reviews_per_book", "smoke_overrides", "storage"):
        assert fixture.get(key) == paper.get(key), key


# ------------------------------------------------------------------ smoke path
def _fake_read_parquet(path, columns=None, filters=None):
    frame = pd.read_pickle(path)
    for col, op, val in filters or []:
        frame = frame[frame[col].isin(set(val))]
    return frame[columns] if columns else frame


class _Tok:
    pad_token_id = eos_token_id = 0
    all_special_ids = [0]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"

    def encode(self, text, add_special_tokens=False):
        return [1 + int(hashlib.md5(w.encode()).hexdigest(), 16) % 1000 for w in str(text).split()]

    def __call__(self, texts, **kw):
        return {"length": [len(str(t).split()) for t in texts]}


def test_smoke_path_fixture_training_evaluation(tmp_path, monkeypatch):
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, p, index=False, **k: self.to_pickle(p))
        monkeypatch.setattr(pd, "read_parquet", _fake_read_parquet)
        monkeypatch.setenv("GDA_EVAL_TABLE_FALLBACK", "pickle")
    from gda.config import build_context
    from gda.data import load_panel
    from gda.fixture import make_fixture
    from gda.pipeline import build_training_view
    from gda.prompts import GROUPED_3
    from gda.records import commit_adapter, write_run_records

    info = make_fixture(tmp_path / "fx", n_train=10, n_test=4, seed=2)
    monkeypatch.setenv("GDA_PROJECT_ROOT", info["project_root"])
    monkeypatch.setenv("GDA_SCRATCH", str(tmp_path / "scratch"))
    ctx = build_context("nested_reps10", "complete4", 1, env="local", smoke=True,
                        overrides=["data.expected.train_books=10"])
    panel = load_panel(ctx, verbose=False)
    view = build_training_view(ctx, panel, GROUPED_3)
    write_run_records(ctx, panel, view, plan=None)
    for stage, rel in (("sft", "sft/final_adapter"), ("grpo", "grpo/final_adapter")):   # what training commits
        d = ctx.run_dir / rel
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(json.dumps({"r": 8}))
        (d / "adapter_model.safetensors").write_bytes(os.urandom(64))
        commit_adapter(d, stage=stage, kind="final", step=4)

    from gda_eval.config import load_config
    from gda_eval.panel import build_panel
    from gda_eval.runs import discover_runs
    cfg = load_config(ROOT / "evaluation/configs/eval_fixture.yaml",
                      [f"project_root={info['project_root']}", "smoke=true"])
    runs = discover_runs(cfg, write=False)
    assert len(runs) == 1 and bool(runs.iloc[0]["complete"]), runs.to_dict("records")
    assert runs.iloc[0]["run_name"].endswith("_SMOKE") and runs.iloc[0]["budget"] == 4
    meta = build_panel(cfg, "stratified", tokenizer=_Tok())
    assert meta["n_books"] == 3                                   # smoke: 3 of the fixture's 4 test books


# ------------------------------------------------------------------ notebooks
@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_clean(nb_path):
    nb = json.loads(nb_path.read_text())
    text = nb_path.read_text()
    assert not [p for p in PRIVATE if p in text] and not EMAIL.search(text), nb_path
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert not cell.get("outputs"), f"{nb_path.name}: outputs left in"
        src = "".join(cell["source"])
        src = "\n".join(line[:len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith(("%", "!"))
                        else line for line in src.splitlines())
        ast.parse(src)


def test_reproduce_notebook_keeps_each_study_to_its_own_arms():
    """The incomplete study's collected tables also hold the complete<n> runs; load() must drop them (and vice versa)."""
    import pandas as pd
    nb = json.loads((ROOT / "examples" / "01_reproduce_paper.ipynb").read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if "def _own_runs(" in "".join(c["source"]))
    ns = {"pd": pd}
    exec(src[src.index("_OTHER_ARM"):src.index("def load(")], ns)
    names = [f"nested_reps10_v1_{a}_rep01_0123abcd" for a in ("full64", "complete4", "incomplete4", "complete32")]
    d = pd.DataFrame({"run_name": names + ["base"]})
    arms = lambda study: set(ns["_own_runs"](study, d).run_name.str.extract(r"_v1_(\w+?)_rep")[0].dropna())
    assert arms("incomplete") == {"full64", "incomplete4"}
    assert arms("complete") == {"full64", "complete4", "complete32"}
    assert len(ns["_own_runs"]("rating_dose", d)) == len(d)
