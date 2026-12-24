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


def test_reference_generation_uses_only_one_repeated_descriptor():
    from types import SimpleNamespace
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from nodefield.domains.molecular.study import generate_from_reference

    reference = SimpleNamespace(smiles="CCCCCC", atoms=np.zeros(6, dtype=int))
    calls = []

    class Fitted:
        def __init__(self):
            self.domain = SimpleNamespace(conditions=self.conditions)

        def conditions(self, examples):
            calls.append(examples)
            return np.array([[6., 10., 3.]])

        def evaluate_conditions(self, q, *, seed):
            assert q.shape == (4, 3)
            assert np.array_equal(q, np.tile([6., 10., 3.], (4, 1)))
            assert seed == 19
            return {"rows": [{"valid": True, "smiles": "CCCCCC"},
                             {"valid": False, "smiles": None},
                             {"valid": True, "smiles": "CCCCCO"},
                             {"valid": True, "smiles": "CCCCCC"}]}, [None]*4

    q, metrics, candidates = generate_from_reference(Fitted(), reference, samples=4, seed=19)
    assert calls == [[reference]]
    assert q.tolist() == [6., 10., 3.]
    assert metrics["reference_nodes"] == 6
    assert [row["exact_smiles"] for row in metrics["rows"]] == [True, False, False, True]
    assert len(candidates) == 4


def test_random_reference_inherits_saved_split_and_bounds(tmp_path):
    import csv
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from nodefield.domains.molecular.study import molecular_corpus, sample_heldout_reference

    path = tmp_path / "zinc.csv"
    smiles = ["CCCCCC", "CCCCCCC", "CCCCCCCC", "CCCCCCCCC", "CCCCCCCCCC",
              "C1CCCCC1", "C1CCCCCC1", "C1CCCCCCC1", "C1CCCCCCCC1",
              "C1CCCCCCCCC1", "C1CCC(CC1)C", "C1CCC(CC1)CC",
              "CC(C)CCCC", "CC(C)CCCCC", "CC(C)CCCCCC", "CC(C)CCCCCCC",
              "CC(C)(C)CCC", "CC(C)(C)CCCC", "CC(C)(C)CCCCC", "CC(C)(C)CCCCCC",
              "C1=CC=CC=C1", "C1=CC=CC=C1C", "C1=CC=CC=C1CC", "C1=CC=CC=C1CCC"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["smiles"])
        writer.writerows([[s] for s in smiles])
    corpus = molecular_corpus(path, train_count=2, heldout_count=2, min_size=6, max_size=10)
    heldout = {r.smiles for r in corpus.heldout()}
    training = {r.smiles for r in corpus.train()}
    reference = sample_heldout_reference(corpus.provenance, seed=22)
    assert reference.smiles in heldout and reference.smiles not in training
    assert 6 <= len(reference.atoms) <= 10
    assert sample_heldout_reference(corpus.provenance, seed=22).smiles == reference.smiles
    with pytest.raises(ValueError):
        molecular_corpus(path, min_size=10, max_size=6)


def test_molecular_corpus_skips_scaffold_stereo_failure(tmp_path, monkeypatch):
    import csv
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from nodefield.domains.molecular.study import molecular_corpus

    bad = "NN1C(=O)/C(=C/C(Cl)=C/c2ccccc2)SC1=S"
    path = tmp_path / "stereo.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["smiles"])
        writer.writerows([[bad], ["CCCCCC"], ["CCCCCCC"], ["CCCCCCCC"],
                          ["C1CCCCC1"], ["C1CCCCCC1"], ["CC(C)CCC"],
                          ["C1CCCCCCC1"], ["C1CCCCCCCC1"]])
    original = MurckoScaffold.MurckoScaffoldSmiles
    from rdkit import Chem
    bad_canonical = Chem.MolToSmiles(Chem.MolFromSmiles(bad), isomericSmiles=False)
    hits = []

    def scaffold(**kwargs):
        if Chem.MolToSmiles(kwargs["mol"], isomericSmiles=False) == bad_canonical:
            hits.append(True)
            raise RuntimeError("Pre-condition Violation: bad bond stereo")
        return original(**kwargs)

    monkeypatch.setattr(MurckoScaffold, "MurckoScaffoldSmiles", scaffold)
    corpus = molecular_corpus(path, train_count=1, heldout_count=1, min_size=6, max_size=20)
    train, heldout = list(corpus.train()), list(corpus.heldout())
    assert len(hits) == 2
    assert len(train) == len(heldout) == 1
    assert all(case.smiles != bad_canonical for case in train + heldout)


def test_molecular_corpus_counts_are_caps(tmp_path):
    import csv
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from nodefield.domains.molecular.study import molecular_corpus, sample_heldout_reference

    path = tmp_path / "zinc.csv"
    smiles = ["CCCCCC", "CCCCCCC", "CCCCCCCC", "CCCCCCCCC", "CCCCCCCCCC",
              "C1CCCCC1", "C1CCCCCC1", "C1CCCCCCC1", "C1CCCCCCCC1",
              "C1CCCCCCCCC1", "C1CCC(CC1)C", "C1CCC(CC1)CC",
              "CC(C)CCCC", "CC(C)CCCCC", "CC(C)CCCCCC", "CC(C)CCCCCCC",
              "CC(C)(C)CCC", "CC(C)(C)CCCC", "CC(C)(C)CCCCC", "CC(C)(C)CCCCCC"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["smiles"])
        writer.writerows([[s] for s in smiles])
    settings = dict(train_count=10000, heldout_count=100, min_size=6, max_size=10)
    corpus = molecular_corpus(path, streaming=False, **settings)
    train, heldout = list(corpus.train()), list(corpus.heldout())
    assert 2 <= len(train) < 10000
    assert 1 <= len(heldout) < 100
    assert corpus.provenance["train_count"] == len(train)
    assert corpus.provenance["heldout_count"] == len(heldout)
    assert corpus.provenance["requested_train_count"] == 10000
    assert corpus.provenance["requested_heldout_count"] == 100
    assert {c.smiles for c in train}.isdisjoint(c.smiles for c in heldout)
    assert sample_heldout_reference(corpus.provenance, pool_size=1000).smiles in {c.smiles for c in heldout}
    streamed = molecular_corpus(path, streaming=True, **settings)
    assert len(list(streamed.train())) == len(train)
    assert len(list(streamed.heldout())) == len(heldout)


def test_explicit_class_fit_save_load_without_generation(tmp_path):
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.experiments.runner import FittedExperiment
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1)
    model = FittedExperiment.fit(ArtificialStudy(), corpus, config("explicit-api", "linear"))
    assert len(model.training_history) == 4
    saved = model.save(tmp_path)
    assert read_evaluation(saved)["requests"] == 0
    loaded = FittedExperiment.load(saved)
    assert loaded.provenance == model.provenance
    assert loaded.training_history == model.training_history
    queries = list(corpus.heldout())
    metrics, _ = loaded.evaluate(queries)
    assert metrics["requests"] == len(queries)


def test_direct_nodefield_fit_save_load_and_progress(tmp_path, capsys):
    pytest.importorskip("nsppk")
    from nodefield import NodeField
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.experiments.runner import prepare_experiment, create_run_directory, write_run_metadata
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1)
    cfg = config("direct", "linear")
    model, batches = prepare_experiment(ArtificialStudy(), corpus, cfg)
    assert isinstance(model, NodeField)
    history = model.fit(batches, verbose=1)
    output = capsys.readouterr().err
    assert "Train head" in output and "Train node" in output
    assert "loss=" in output
    run = create_run_directory(tmp_path, cfg.name)
    model.save(run / "model.pkl")
    write_run_metadata(run, cfg, history, corpus.provenance, 0.)
    loaded = NodeField.load(run)
    assert isinstance(loaded, NodeField)
    assert type(loaded.domain_adapter) is ArtificialStudy
    q = loaded.domain_adapter.conditions(list(corpus.heldout()))
    assert len(loaded.generate(q)) == len(q)
    assert read_evaluation(run)["requests"] == 0
    # Existing experiment notebooks can also read new direct-model archives.
    assert load_run(run).config == cfg
