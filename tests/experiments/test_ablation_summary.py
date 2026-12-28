import json
import pandas as pd
import pytest

from nodefield_notebooks.ablation_summary import pooled_inference, summarize


def _arm(root, arm, offset, errors, returned):
    p = root / str(offset) / "molecular" / arm
    p.mkdir(parents=True)
    (p / "complete.json").write_text(json.dumps(dict(
        domain="molecular", arm=arm, queries=len(returned),
        query_offset=offset, seed=28401 + offset, overrides={})))
    pd.DataFrame([
        dict(query=i, elapsed=1, requested=1, returned=r, attempts=1, refined=0,
             repair_evaluations=2, refinement_evaluations=3)
        for i, r in enumerate(returned)
    ]).to_csv(p / "queries.csv", index=False)
    pd.DataFrame([
        dict(query=i, relative_l2=e, error=e, feasible=True, violations=0,
             valid=True, exact_typed=False)
        for i, e in enumerate(errors) if e is not None
    ]).to_csv(p / "draws.csv", index=False)


def test_disjoint_inference_cohorts_pool_query_offsets_and_failures(tmp_path):
    _arm(tmp_path, "full", 0, [0.2, 0.3], [1, 1])
    _arm(tmp_path, "no_refine", 0, [0.4, None], [1, 0])
    _arm(tmp_path, "full", 2, [0.1, 0.5], [1, 1])
    _arm(tmp_path, "no_refine", 2, [0.2, 0.4], [1, 1])
    q = pooled_inference(tmp_path).set_index("arm")
    assert q.loc["full", "queries"] == 4
    assert q.loc["no_refine", "returned"] == 3
    assert q.loc["no_refine", "paired_queries"] == 3
    assert q.loc["no_refine", "delta_best"] == pytest.approx((0.2 + 0.1 - 0.1) / 3)
    assert len(summarize(tmp_path)) == 4
