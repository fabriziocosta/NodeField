import networkx as nx
import numpy as np
import pytest


def labeled(g):
    nx.set_node_attributes(g, 1, "label")
    nx.set_edge_attributes(g, 2, "label")
    return g


def test_structural_support_is_label_and_permutation_invariant():
    pytest.importorskip("abstractgraph_ml.feasibility")
    from tests._study_fixtures import fit_artificial_support
    a = labeled(nx.cycle_graph(5))
    b = labeled(nx.path_graph(6))
    reordered = nx.Graph()
    reordered.add_nodes_from((100-u, {"label": 99}) for u in reversed(list(a)))
    reordered.add_edges_from((100-u, 100-v, {"label": 17}) for u, v in a.edges)
    estimate = fit_artificial_support([a, b, reordered], batch_size=1)
    assert estimate.training_count == 3
    assert estimate.fitted_structure_count == 2
    novel = labeled(nx.star_graph(5))
    graphs = [a, b, reordered, novel]
    local = estimate.node_violations(graphs)
    expected = estimate.violations(graphs)
    np.testing.assert_allclose(np.stack([r.sum(0) for r in local]), expected)
    np.testing.assert_array_equal(expected.sum(1) == 0, estimate.predict(graphs))
    np.testing.assert_array_equal(estimate.predict(graphs), [True, True, True, False])


def test_artificial_support_fit_save_reload_and_training(tmp_path):
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("nsppk")
    from nodefield import NodeField, FeasibilityLearningSettings, TrainingSettings
    from nodefield_notebooks.artificial_data import artificial_corpus
    from tests._study_fixtures import artificial_study
    from nodefield.training.prepare import ExperimentConfig, prepare_experiment, prepare_validation_batches
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1, validation_per_class=1)
    study = artificial_study()
    config = ExperimentConfig("artificial-support", capacity=24, embedding_dim=4, width=16,
        layers=1, heads=2, batch_size=4, representation_examples=8, reverse_steps=2,
        training=TrainingSettings(head_steps=1, node_steps=3, validation_interval=1,
            feasibility_learning=FeasibilityLearningSettings(warmup_steps=1, refresh_interval=1,
                conditions_per_refresh=2, draws=1, readout_steps=1, width=16, validation_conditions=1)))
    model, batches = prepare_experiment(study, corpus, config)
    history = model.fit(batches, validation_batches=prepare_validation_batches(study, corpus, config),
                        feasibility_examples=corpus.train())
    assert study.feasibility_estimator.training_count == corpus.provenance["train_count"]
    refresh = [r for r in history if r.get("feasibility_refresh")]
    assert len(refresh) == 2
    assert all(r["feasibility_active"] for r in refresh)
    assert all(r["validation_requests"] == 1 for r in refresh)
    assert history[-1]["restored_best"]
    model.save(tmp_path/"model.pkl")
    restored = NodeField.load(tmp_path/"model.pkl")
    assert restored.feasibility_estimator.training_count == corpus.provenance["train_count"]
    q = restored.domain_adapter.conditions(list(corpus.heldout()))
    candidates = restored.generate(q, use_feasibility=True)
    assert all(restored.feasibility_estimator.predict([c.graph])[0] for c in candidates if c is not None)


@pytest.mark.parametrize("cap,expected", [(None, 6), (4, 4)])
def test_fit_feasibility_shows_exact_corpus_limit(cap, expected, capsys):
    from operator import length_hint
    from nodefield_notebooks.artificial_data import artificial_corpus
    from tests._study_fixtures import artificial_study

    corpus = artificial_corpus("custom", split="instance-disjoint", cycle_sizes=[3, 4],
        path_lengths=1, branching_factors=2, branch_lengths=1,
        train_per_class=3, max_train_count=cap)
    stream = corpus.train()
    assert length_hint(stream) == len(stream) == corpus.provenance["train_count"] == expected
    next(stream)
    assert length_hint(stream) == expected - 1
    assert len(list(stream)) == expected - 1
    study = artificial_study()
    estimator = study.fit_feasibility(corpus.train(), batch_size=2, verbose=1)
    assert estimator.training_count == expected
    captured = capsys.readouterr()
    assert f"{expected}/{expected}" in captured.err
