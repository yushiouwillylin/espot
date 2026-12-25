"""The synthetic smoke fixture loads through the real data path (panel -> selection -> training view)."""
import json

import pandas as pd
import pytest

from gda.config import build_context
from gda.data import load_panel
from gda.fixture import make_fixture
from gda.pipeline import build_training_view
from gda.prompts import GROUPED_3
from gda.selection import verify_legacy_family


def _fake_read_parquet(path, columns=None, filters=None):
    frame = pd.read_pickle(path)
    for col, op, val in filters or []:
        assert op == "in"
        frame = frame[frame[col].isin(set(val))]
    return frame[columns] if columns else frame


@pytest.fixture
def fixture_root(tmp_path, monkeypatch):
    try:
        import pyarrow  # noqa: F401
    except ImportError:          # no pyarrow here: 'parquet' files are pickles
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, p, index=False: self.to_pickle(p))
        monkeypatch.setattr(pd, "read_parquet", _fake_read_parquet)
    info = make_fixture(tmp_path / "fx", n_train=10, n_test=4, seed=1)
    monkeypatch.setenv("GDA_PROJECT_ROOT", info["project_root"])
    monkeypatch.setenv("GDA_SCRATCH", str(tmp_path / "scratch"))
    return info


def _ctx(arm="complete4", replicate=1, smoke=True, extra=()):
    return build_context("nested_reps10", arm, replicate, env="local", smoke=smoke,
                         overrides=["data.expected.train_books=10", *extra])


def test_fixture_layout(fixture_root):
    info = fixture_root
    manifest = json.loads((__import__("pathlib").Path(info["dataset"]) / "dataset_manifest.json").read_text())
    assert manifest["n_train_items"] == 10 and manifest["fixture"] is True
    assert info["reviews"] == 14 * 64


def test_fixture_trains_through_the_real_data_path(fixture_root):
    ctx = _ctx()
    panel = load_panel(ctx, verbose=False)
    assert len(panel.items) == 8                                   # smoke: 8 of the 10 books
    view = build_training_view(ctx, panel, GROUPED_3)
    assert len(view.records) == 8 * 4 and view.records["review_text"].str.len().gt(0).all()
    assert verify_legacy_family(ctx, panel.full_reviews)["port_reproduces_saved_family"]


def test_fixture_incomplete_and_other_replicates(fixture_root):
    inc = _ctx("incomplete4", extra=["study.conditions.incomplete.enabled=true"], smoke=False)
    view = build_training_view(inc, load_panel(inc, verbose=False), GROUPED_3)
    assert len(view.records) == 10 * 64 and int(view.records["trace_observed"].sum()) == 10 * 4
    rep3 = _ctx(replicate=3, smoke=False)
    assert len(build_training_view(rep3, load_panel(rep3, verbose=False), GROUPED_3).records) == 40
