from dataclasses import asdict, replace

import networkx as nx
import numpy as np
import pytest
import torch

from nodefield import FeasibilityLearningSettings, GraphCandidate, TrainingSettings
from nodefield.training.feasibility_learning import FeasibilityReadout, measure_proposal
from test_experimental_learning import fixture


class MeasuredEstimator:
    """Exact, node-local fake observer, records measured real graphs."""

    def __init__(self):
        self.calls = []

    def node_violations(self, graphs):
        self.calls.extend(graphs)
        return [np.asarray([[g.degree(u) - 1] for u in g]) for g in graphs]


def test_readout_frozen_gradient_and_equivariance():
    torch.manual_seed(3)
    readout = FeasibilityReadout(2, width=16).eval().requires_grad_(False)
    x = torch.randn(2, 4, 2, requires_grad=True)
    mask = torch.tensor([[True, True, True, False], [True]*4])
    perm = [2, 0, 3, 1]
    torch.testing.assert_close(readout(x[:, perm], mask[:, perm]), readout(x, mask)[:, perm])
    readout.penalty(x, mask).backward()
    assert x.grad.abs().sum() > 0
    assert x.grad[0, 3].abs().sum() == 0
    assert all(p.grad is None for p in readout.parameters())


def test_measured_rows_follow_proposal_ids(monkeypatch):
    model, _, _ = fixture(monkeypatch)
    proposal = model.propose([[3.]])[0]
    graph = nx.Graph()
    graph.add_nodes_from([3, 1, 0, 2])
    graph.add_edges_from([(0, 1), (0, 2), (0, 3)])
    risk, _ = measure_proposal(lambda p: GraphCandidate(graph, p), MeasuredEstimator(), proposal)
    np.testing.assert_array_equal(risk, [2, 0, 0, 0])
    assert measure_proposal(lambda p: None, MeasuredEstimator(), proposal) is None


def test_interleaved_training_refresh_validation_and_settings_roundtrip(monkeypatch):
    model, batches, snapshots = fixture(monkeypatch)
    # Use an independently distinguishable validation condition.
    def validation():
        return iter([replace(next(batches()), q=torch.full((2, 1), 2.))])

    estimator = MeasuredEstimator()
    model.domain_adapter.feasibility_estimator = estimator
    cfg = FeasibilityLearningSettings(warmup_steps=1, refresh_interval=2, draws=2,
        conditions_per_refresh=2, readout_steps=2, width=16, replay_capacity=5,
        validation_conditions=2)
    settings = TrainingSettings(head_steps=0, node_steps=4, learning_rate=.001,
        validation_interval=1, patience=10, feasibility_learning=cfg)
    assert TrainingSettings(**asdict(settings)) == settings
    model.settings = replace(model.settings, training=settings)
    history = model.fit(batches, validation_batches=validation)
    assert [r["step"] for r in history if "feasibility_refresh" in r] == [2, 4]
    assert [r["feasibility_active"] for r in history] == [False, True, True, True]
    assert history[1]["feasibility_replay"] == 4
    assert history[3]["feasibility_replay"] == 5
    for row in history:
        assert row["validation_requests"] == 2
        assert row["validation_decoded"] == 2
        assert row["validation_feasible"] == 0
        assert row["loss"] == pytest.approx(row["imitation_loss"] + cfg.weight*row["feasibility_penalty"])
        assert row["validation_loss"] == pytest.approx(row["validation_imitation_loss"]
            + cfg.weight*(row["validation_feasibility_penalty"]+row["validation_condition_penalty"]))
    assert history[-1]["restored_best"]
    # Eight validation measurements, eight training measurements. No validation replay.
    assert len(estimator.calls) == 16


def test_no_labels_for_invalid_decode(monkeypatch):
    model, batches, _ = fixture(monkeypatch)
    model.domain_adapter.feasibility_estimator = MeasuredEstimator()
    model.decoder = lambda p: None
    cfg = FeasibilityLearningSettings(warmup_steps=0, refresh_interval=1,
        readout_steps=1, validation_conditions=1, width=16)
    model.settings = replace(model.settings, training=TrainingSettings(head_steps=0, node_steps=2,
        validation_interval=1, feasibility_learning=cfg))
    history = model.fit(batches, validation_batches=batches)
    assert all(not r["feasibility_active"] and r["feasibility_replay"] == 0 for r in history)
    assert all(r["validation_feasibility_penalty"] == 1 for r in history)
    assert model.domain_adapter.feasibility_estimator.calls == []
    with pytest.raises(ValueError, match="validation"):
        model.fit(batches)


def test_verbose_feasibility_reports_each_nested_stage(monkeypatch, capsys):
    model, batches, _ = fixture(monkeypatch)
    model.domain_adapter.feasibility_estimator = MeasuredEstimator()
    cfg = FeasibilityLearningSettings(warmup_steps=0, refresh_interval=1,
        conditions_per_refresh=2, draws=1, readout_steps=2, width=16,
        validation_conditions=2)
    model.settings = replace(model.settings, training=TrainingSettings(
        head_steps=0, node_steps=2, validation_interval=1, feasibility_learning=cfg))
    history = model.fit(batches, validation_batches=batches, verbose=1)
    output = capsys.readouterr().err
    for label in ("Explore: decode / measure", "Explore: train feasibility readout",
                  "Validate: imitation loss", "Validate: decode / measure",
                  "Validate: condition fidelity"):
        assert label in output
    assert all(r["feasibility_active"] for r in history)
