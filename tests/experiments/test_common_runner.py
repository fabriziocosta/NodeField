import numpy as np
import pytest

from nodefield.experiments.runner import ExperimentConfig, run_experiment, load_run
from nodefield.experiments.reporting import read_evaluation, latest_run
from nodefield.pipeline import GenerationSettings, TrainingSettings


def config(name, mode):
    return ExperimentConfig(name, capacity=24, embedding_dim=6, width=16, layers=1, heads=2,
        batch_size=4, representation_examples=8, reverse_steps=2, context_mode=mode,
        training=TrainingSettings(head_steps=2, node_steps=2, reverse_weight=.005),
        generation=GenerationSettings(draws=1), cache_encoded=True)


@pytest.mark.parametrize("mode", ["linear", "nonlinear"])
def test_class_disjoint_artificial_protocol(tmp_path, mode):
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=2)
    train = set(c.graph["training_condition"] for c in corpus.train())
    test = set(c.graph["training_condition"] for c in corpus.heldout())
    assert train.isdisjoint(test)
    fit, metrics, candidates, path = run_experiment(ArtificialStudy(), corpus, config(mode, mode), tmp_path)
    assert metrics["requests"] == 2
    assert metrics["decoded"] == 2
    assert all(c.graph.number_of_edges() == c.proposal.edge_count for c in candidates)
    assert latest_run(tmp_path, mode) == path
    assert read_evaluation(path) == metrics
    loaded = load_run(path)
    assert loaded.config == fit.config
    assert loaded.field.context.mode == mode
    assert len(loaded.generate(fit.domain.conditions(list(corpus.heldout())))) == 2


def test_molecular_sum_and_exact_inventory(tmp_path):
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from rdkit import Chem
    from nodefield.domains.molecular.study import MolecularStudy, project_integer_counts
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.experiments.runner import Corpus, train_experiment
    smiles = ["CCCCCC", "CCCCCO", "CCCCCN", "CCCCCCl", "CCOCNC", "CCCOCC",
              "CCCC(=O)O", "CCNCCC"]
    train = [case_from_mol(Chem.MolFromSmiles(s)) for s in smiles]
    held = [case_from_mol(Chem.MolFromSmiles("C1CCCCC1"))]
    assert all(c is not None for c in train+held)
    corpus = Corpus(lambda: iter(train), lambda: iter(held), {"source":"unit test"})
    fit, history, _ = train_experiment(MolecularStudy(), corpus, config("molecule", "sum"))
    q = fit.domain.conditions(held)
    plan = fit.domain.plan(q)
    assert np.array_equal(plan.node_counts, [6])
    assert np.array_equal(plan.edge_counts, [6])
    assert np.array_equal(plan.inventory.sum(axis=1), plan.node_counts)
    assert np.isfinite(plan.additive_goal).all()
    assert len(history) == 4
    assert project_integer_counts([2.3,-.1,1.9],5).sum() == 5
    metrics, _ = fit.evaluate(held)
    assert metrics["requests"] == 1
