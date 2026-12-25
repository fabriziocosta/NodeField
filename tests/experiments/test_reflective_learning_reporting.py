"""Artifact-free checks of paired evaluation accounting."""
import networkx as nx
import numpy as np

from nodefield.experiments.shared.reflective_learning import (
    graph_json, graph_from_json, summarize, paired_comparison)


def test_graph_round_trip_preserves_typed_attributes():
    g = nx.Graph()
    g.add_node(1, label="C")
    g.add_node(3, label="O")
    g.add_edge(1, 3, label="double")
    h = graph_from_json(graph_json(g))
    assert list(g.nodes(data=True)) == list(h.nodes(data=True))
    assert list(g.edges(data=True)) == list(h.edges(data=True))
    assert graph_from_json(None) is None


def _row(query, seed, cosine, accepted):
    return dict(
        panel="test", stage="initial", seed=seed, query=query,
        decoded=cosine is not None, valid=cosine is not None,
        accepted=accepted, exact=False, training_novel=cosine is not None,
        feedback=None if cosine is None else 1-cosine,
        cosine=cosine, relative_l2=None if cosine is None else 1-cosine,
    )


def test_summary_counts_failed_requests_and_pairing_clusters_seeds():
    # Query 0 appears twice: two seeds are not two independent heldout units.
    observations = dict(
        baseline=[dict(rows=[_row(0, 1, .5, True), _row(0, 2, .8, True),
                             _row(1, 1, .9, False), _row(1, 2, None, False)])],
        reflective=[dict(rows=[_row(0, 1, .7, True), _row(0, 2, .9, True),
                               _row(1, 1, None, False), _row(1, 2, .7, True)])],
    )
    table = summarize(observations, "molecular")
    b = table[table.model == "baseline"].iloc[0]
    assert b.requests == 4 and b.valid == 3 and b.accepted == 2
    assert np.isclose(b.mean_cosine, (.5+.8+.9+0)/4)
    ci = paired_comparison(observations, "molecular", bootstrap=100)
    all_rows = ci[ci.metric == "cosine_all"].iloc[0]
    assert all_rows.paired_queries == 2
    assert np.isclose(all_rows.mean_difference, ((.2+.1)/2 + (-.9+.7)/2)/2)


def test_ungated_diagnostic_is_not_treated_as_returned_graph():
    failed = _row(0, 1, None, False)
    failed.update(stage="final", ungated_valid=True, ungated_cosine=.8,
                  ungated_relative_l2=.4)
    returned = _row(1, 1, .9, True)
    returned.update(stage="final", ungated_valid=True, ungated_cosine=.91,
                    ungated_relative_l2=.3)
    summary = summarize({"baseline": [{"rows": [failed, returned]}]}, "molecular").iloc[0]
    assert summary.valid == 1 and summary.accepted == 1 and summary.ungated_valid == 2
    assert np.isclose(summary.mean_cosine, .45)
    assert np.isclose(summary.ungated_mean_cosine, .855)


def test_artificial_teacher_and_replay_use_training_classes_only():
    from nodefield.experiments.shared.reflection_study_data import (
        ReflectionStudySettings, _prepare_artificial)
    train = [[3, 1, 2, 1], [4, 1, 2, 1]]
    validation = [[5, 1, 2, 1]]
    test = [[6, 1, 2, 1]]
    settings = ReflectionStudySettings(replay_count=6, teacher_count=5,
                                       validation_count=1, device="cpu")
    replay, q, ids, val, held, _ = _prepare_artificial(
        None, dict(train_classes=train, validation_classes=validation,
                   heldout_classes=test), settings, np.random.default_rng(9))
    assert len(replay) == 6 and len(q) == 5
    assert {tuple(row) for row in q} == {tuple(row) for row in train}
    assert {tuple(g.graph["training_condition"][:4]) for g in replay} == {tuple(row) for row in train}
    assert list(val[0].graph["training_condition"][:4]) == validation[0]
    assert list(held[0].graph["training_condition"][:4]) == test[0]


def test_merge_validation_variants_rejects_panel_mismatch_and_late_tuning(tmp_path):
    import pytest
    from dataclasses import asdict
    from nodefield.experiments.shared.reflection_study_data import ReflectionStudySettings
    from nodefield.experiments.shared.reflection_study_evaluation import _write_json
    from nodefield.experiments.shared.reflective_learning import merge_validation_variants

    settings = asdict(ReflectionStudySettings(device="cpu"))
    row = dict(panel="validation", stage="final", seed=7431, query=0,
               reference="C", cosine=.8)
    base = dict(domain="molecular", checkpoint="fixed", settings=settings,
                training={"reflective": {}}, evaluations={
                    "baseline": [{"panel":"validation", "rows":[row]}],
                    "reflective": [{"panel":"validation", "rows":[dict(row, cosine=.85)]}],
                })
    supplemental = dict(domain="molecular", checkpoint="fixed", settings=settings,
        training={"reflective_residual": {}}, evaluations={
            "reflective_residual": [{"panel":"validation", "rows":[dict(row, cosine=.9)]}],
        })
    a, b = tmp_path/"a.json.gz", tmp_path/"b.json.gz"
    _write_json(a, base)
    bad = dict(supplemental, evaluations={
        "reflective_residual": [{"panel":"validation", "rows":[dict(row, reference="N")]}]})
    _write_json(b, bad)
    with pytest.raises(ValueError, match="panel differs"):
        merge_validation_variants(a, b)
    _write_json(b, supplemental)
    merged = merge_validation_variants(a, b)
    assert merged["validation_selected_reflective"] == "reflective_residual"
    base["evaluations"]["baseline"].append({"panel":"test", "rows":[]})
    _write_json(a, base)
    with pytest.raises(ValueError, match="after held-out"):
        merge_validation_variants(a, b)
