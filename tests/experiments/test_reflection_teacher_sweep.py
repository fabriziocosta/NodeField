import json
from pathlib import Path

from nodefield.experiments.shared.reflection_teacher_sweep import (
    DEFAULT_ARMS, matching_initial_scores, summarize,
)


def test_recorded_teacher_sweep_preserves_all_paired_class_rows_and_reports():
    path = Path(__file__).resolve().parents[2] / "docs/experiments/shared/reflective_teacher_sweep/teacher_sweep.json"
    report = json.loads(path.read_text())
    assert report["class_count"] == 48
    assert len(set(map(tuple, report["conditions"]))) == report["class_count"]
    assert set(report["runs"]) == {arm.name for arm in DEFAULT_ARMS}
    assert matching_initial_scores(report["runs"])
    for arm in DEFAULT_ARMS:
        run = report["runs"][arm.name]
        assert [r["q"] for r in run["rows"]] == report["conditions"]
        assert run["summary"] == summarize(arm, run["rows"], run["summary"]["seconds"])
    learned = report["runs"]["scorer_1_96"]["summary"]
    independent = report["runs"]["verifier_1_96"]["summary"]
    assert learned["evals"] == independent["evals"]
    assert learned["proxy_after"] < learned["proxy_before"]
    assert learned["error_after"] > learned["error_before"]
    assert independent["error_after"] < independent["error_before"]
