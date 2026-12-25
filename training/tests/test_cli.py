from gda.cli import main


def test_plan_respects_study_overrides(capsys, tmp_path):
    grid = tmp_path / "grid.txt"
    assert main(["plan", "--study", "nested_reps10", "--grid", str(grid)]) == 0
    assert "50 runs" in capsys.readouterr().out and len(grid.read_text().splitlines()) == 50
    assert main(["plan", "--study", "nested_reps10", "--set", "study.conditions.incomplete.enabled=true"]) == 0
    out = capsys.readouterr().out
    assert "90 runs" in out and "incomplete4" in out
    assert main(["plan", "--study", "nested_reps10", "--set", "study.replicates.count=12"]) == 0
    assert "60 runs" in capsys.readouterr().out
