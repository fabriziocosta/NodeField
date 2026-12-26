"""Run the public optimizer on actually fitted artificial and molecular fields."""

import networkx as nx
import pytest
import torch

from nodefield import NodeField, OptimizationSettings
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment
from nodefield.pipeline import GenerationSettings, TrainingSettings


def config(name, mode, capacity=24):
    return ExperimentConfig(
        name,
        capacity=capacity,
        embedding_dim=6,
        width=16,
        layers=1,
        heads=2,
        batch_size=4,
        representation_examples=8,
        reverse_steps=2,
        context_mode=mode,
        training=TrainingSettings(head_steps=2, node_steps=2, reverse_weight=0.005),
        generation=GenerationSettings(draws=1),
        cache_encoded=True,
        device="cpu",
    )


def unchanged(model, before):
    after = model.backbone.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in before.items())


def test_fitted_artificial_optimizer_uses_learned_reverse_and_generic_edits(tmp_path):
    pytest.importorskip("nsppk")
    from nodefield_notebooks.artificial_data import artificial_corpus
    from tests._study_fixtures import artificial_study

    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=3)
    model, batches = prepare_experiment(artificial_study(), corpus, config("opt", "nonlinear"))
    model.fit(batches)
    path = model.save(tmp_path / "model.pkl")
    model = NodeField.load(path, device="cpu")
    seeds = list(corpus.heldout())
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}

    def oracle(g):
        assert nx.is_connected(g) and not nx.number_of_selfloops(g)
        assert "training_condition" not in g.graph  # reverse map, not seed metadata
        return len(g) - 0.1 * nx.diameter(g)

    result = model.optimize(
        seeds,
        oracle,
        budget=15,
        batch_size=4,
        seed=1,
        settings=OptimizationSettings(global_interval=1),
    )
    assert len(result.observations) == result.oracle_calls <= 15
    assert result.statistics["local_calls"] > 0
    # Global generation was attempted through an actual trained NodeField.
    assert result.global_attempts > 0
    assert result.local_attempts + result.global_attempts == result.attempts
    assert result.best_score >= max(p.score for p in result.observations if p.source == "seed")
    assert all(
        corpus.provenance["min_nodes"] <= len(p.graph) <= corpus.provenance["max_nodes"]
        for p in result.observations
    )
    unchanged(model, before)


def test_fitted_molecular_optimizer_validity_identity_and_arbitrary_batch_oracle():
    pytest.importorskip("nsppk")
    from rdkit import Chem

    from nodefield.domains.molecular.adapter import case_from_mol, molecule_from_graph
    from nodefield.domains.molecular.features import typed_graph
    from tests._study_fixtures import molecular_study

    train = [
        case_from_mol(Chem.MolFromSmiles(s))
        for s in (
            "CCCCCC",
            "CCCCCO",
            "CCCCCN",
            "CCCCCCl",
            "CCOCNC",
            "CCCOCC",
            "CCCC(=O)O",
            "CCNCCC",
        )
    ]
    held = [case_from_mol(Chem.MolFromSmiles(s)) for s in ("C1CCCCC1", "CCCCCF", "CCOCCC")]
    assert all(c is not None for c in train + held)
    corpus = Corpus(
        lambda: iter(train),
        lambda: iter(held),
        {"min_size": 6, "max_size": 8, "domain": "molecular"},
    )
    model, batches = prepare_experiment(molecular_study(), corpus, config("opt-mol", "sum", 8))
    model.fit(batches)
    seeds = [typed_graph(c.atoms, c.adjacency) for c in held]
    seen = set()

    def oracle(gs):
        out = []
        for g in gs:
            assert nx.is_connected(g) and 6 <= len(g) <= 8
            from nodefield.optimization.spaces import IsomorphicGraphDeduplicator
            assert all(not nx.is_isomorphic(g, h, node_match=lambda a,b:a==b, edge_match=lambda a,b:a==b) for h in seen)
            seen.add(g)
            out.append(len(g)+len(nx.cycle_basis(g)))
        return out

    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    r = model.optimize(
        seeds,
        oracle,
        budget=15,
        batch_oracle=True,
        batch_size=4,
        use_feasibility=False,
        settings=OptimizationSettings(strategy="adaptive", global_interval=1),
    )
    assert 3 < r.oracle_calls == len(seen) <= 15
    assert r.global_attempts > 0 and r.local_attempts > 0
    assert r.best_score == max(o.score for o in r.observations)
    unchanged(model, before)
