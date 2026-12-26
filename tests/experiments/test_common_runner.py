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


@pytest.mark.parametrize("root_only,local_from_root,root_graph_weight,root_projection_steps", [
    (False, None, 1., 0), (False, False, 1., 0), (True, False, 1., 0),
    (False, True, 1., 0), (True, False, 0., 0),
    (True, False, .5, 0), (True, False, .5, 2),
])
def test_molecular_sum_and_exact_inventory(tmp_path, root_only, local_from_root, root_graph_weight, root_projection_steps):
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
    kernel_options = {} if local_from_root is None else {"local_from_root": local_from_root}
    study = MolecularStudy(root_only=root_only, root_graph_weight=root_graph_weight,
                           root_projection_steps=root_projection_steps, **kernel_options)
    fit, history, _ = train_experiment(study, corpus, config("molecule", "sum"))
    q = fit.domain.conditions(held)
    plan = fit.domain.plan(q)
    assert np.array_equal(plan.node_counts, [6])
    assert np.array_equal(plan.edge_counts, [6])
    assert np.array_equal(plan.inventory.sum(axis=1), plan.node_counts)
    assert np.isfinite(plan.additive_goal).all()
    rows = fit.domain.encode(held)[0].nodes
    np.testing.assert_allclose(rows[:, fit.domain.local_dim:].sum(0),
                               plan.additive_goal[0], atol=1e-4, rtol=1e-5)
    assert (fit.domain.raw.node_kernel.local_svd is None) == root_only
    if not root_only:
        shared = fit.domain.raw.node_kernel.local_kernel is fit.domain.raw.node_kernel.root_kernel
        assert shared == (local_from_root is not False)
        assert fit.domain.raw.node_kernel.local_svd is not fit.domain.raw.node_kernel.root_svd
    if root_only:
        assert fit.domain.local_dim == 0
        assert rows.shape[1] == plan.additive_goal.shape[-1]
    proposal = fit.field.propose(q, seed=5)[0]
    np.testing.assert_allclose(proposal.nodes[:, fit.domain.local_dim:].sum(0),
                               plan.additive_goal[0], atol=1e-4, rtol=1e-5)
    if root_projection_steps:
        basis = fit.domain.raw.node_kernel.root_svd.components_
        np.testing.assert_allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-5)
        assert fit.domain.raw.root_bank is None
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
    assert "Train typed graph decoder" in output and "Train NodeField" in output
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


def test_nodefield_restores_best_head_before_node_and_best_node_at_end(monkeypatch):
    import torch
    from dataclasses import replace
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.experiments.runner import prepare_experiment, prepare_validation_batches
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1, validation_per_class=1)
    cfg = replace(config("early-stop", "linear"),
                  training=TrainingSettings(head_steps=10, node_steps=10, patience=2,
                                            validation_interval=1, min_delta=0.))
    model, batches = prepare_experiment(ArtificialStudy(), corpus, cfg)
    val = prepare_validation_batches(model.domain_adapter, corpus, cfg)
    real = model._validation_loss
    # The real validation uses the independent batch factory and restores mode.
    model.head.train()
    assert np.isfinite(real("head", val))
    assert model.head.training
    saved = {}
    checks = {"head": 0, "node": 0}

    def controlled(stage, validation_batches):
        checks[stage] += 1
        i = checks[stage]
        network = model.head if stage == "head" else model.backbone
        if stage == "node":
            assert all(torch.equal(v, saved["head"][k]) for k,v in model.head.state_dict().items())
        if i == 2:
            saved[stage] = {k:v.detach().clone() for k,v in network.state_dict().items()}
        return [1., .5, .6, .7][i - 1]

    monkeypatch.setattr(model, "_validation_loss", controlled)
    history = model.fit(batches, validation_batches=val)
    assert checks == {"head": 4, "node": 4}
    assert len(history) == 8
    for stage, network in (("head", model.head), ("node", model.backbone)):
        rows = [r for r in history if r["stage"]==stage]
        assert rows[-1]["stopped_early"] and rows[-1]["restored_best"]
        assert rows[-1]["best_step"] == 2 and rows[-1]["best_validation_loss"] == .5
        assert all(torch.equal(v, saved[stage][k]) for k,v in network.state_dict().items())
    # Early stopping without an independent validation source must fail.
    with pytest.raises(ValueError, match="validation_batches"):
        model.fit(batches)


def test_molecular_validation_partition_is_disjoint_and_test_is_unchanged(tmp_path):
    import csv
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from nodefield.domains.molecular.study import molecular_corpus
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    path = tmp_path/"zinc.csv"
    smiles = ["C"*n for n in range(6, 20)] + ["C1"+"C"*n+"1" for n in range(5,18)]
    smiles += ["C1"+"C"*n+"1C" for n in range(5,17)]
    with path.open("w", newline="") as f:
        writer=csv.writer(f);writer.writerow(["smiles"]);writer.writerows([[s] for s in smiles])
    settings = dict(train_count=10000, heldout_count=100, min_size=6,max_size=20,streaming=False)
    baseline = molecular_corpus(path,**settings)
    corpus = molecular_corpus(path,validation_count=100,validation_fraction=.35,**settings)
    train,val,test = list(corpus.train()),list(corpus.validation()),list(corpus.heldout())
    assert train and val and test
    groups = [{MurckoScaffold.MurckoScaffoldSmiles(smiles=c.smiles) for c in cases
               if "1" in c.smiles} for cases in (train,val,test)]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    sets = [{c.smiles for c in cases} for cases in (train,val,test)]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert sets[2] == {c.smiles for c in baseline.heldout()}
    assert corpus.provenance["validation_count"] == len(val)


def test_configurable_artificial_grid_uses_all_selected_combinations():
    from itertools import product
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import artificial_corpus
    from nodefield.domains.artificial.grammar import ArtificialCondition
    kwargs = dict(cycle_sizes=[3, 5], path_lengths=range(1, 3), branching_factors=2,
                  branch_lengths=[1, 2, 3], train_per_class=2, validation_per_class=1,
                  heldout_per_class=1, seed=42)
    corpus = artificial_corpus("custom", **kwargs)
    p = corpus.provenance
    train, val, test = [{tuple(c) for c in p[key]} for key in
                        ("train_classes", "validation_classes", "heldout_classes")]
    expected = set(product([3, 5], [1, 2], [2], [1, 2, 3]))
    assert train | val | test == expected
    assert not (train & val or train & test or val & test)
    assert train and val and test
    assert p["condition_class_count"] == len(expected)
    assert p["max_nodes"] == max(ArtificialCondition.from_vector(c).node_count for c in expected)
    assert p["parameter_values"]["branching_factors"] == [2]
    assert len(list(corpus.train())) == len(train)*2
    assert {tuple(g.graph["training_condition"][:4]) for g in corpus.validation()} == val
    assert {tuple(g.graph["training_condition"][:4]) for g in corpus.heldout()} == test
    assert artificial_corpus("custom", **kwargs).provenance == p


def test_custom_artificial_grid_reports_incompatible_selections():
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import artificial_corpus
    with pytest.raises(ValueError, match="all four"):
        artificial_corpus("custom", cycle_sizes=[3, 4])
    with pytest.raises(ValueError, match="distinct parameter combinations"):
        artificial_corpus("custom", cycle_sizes=3, path_lengths=1,
                          branching_factors=2, branch_lengths=1, validation_per_class=1)


def test_artificial_instance_split():
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import artificial_corpus
    corpus = artificial_corpus("custom", split="instance-disjoint", cycle_sizes=4,
                               path_lengths=3, branching_factors=3, branch_lengths=2,
                               train_per_class=2, validation_per_class=1, heldout_per_class=1)
    p = corpus.provenance
    assert p["split"] == "instance-disjoint"
    assert p["train_classes"] == p["validation_classes"] == p["heldout_classes"] == [(4, 3, 3, 2)]
    assert len(list(corpus.train())) == 2
    def labels(source):
        return tuple(next(source()).nodes(data="label"))
    assert labels(corpus.train) == labels(corpus.train)
    assert len({labels(corpus.train), labels(corpus.validation), labels(corpus.heldout)}) == 3

    preset = artificial_corpus("simple", split="instance-disjoint")
    assert preset.validation is None
    assert preset.provenance["train_classes"] == preset.provenance["heldout_classes"]
    with pytest.raises(ValueError, match="split"):
        artificial_corpus(split="invalid")


@pytest.mark.parametrize("split,count", [("instance-disjoint", 12), ("condition-disjoint", 10)])
def test_balanced_artificial_evaluation(split, count):
    from collections import Counter
    pytest.importorskip("nsppk")
    from nodefield.domains.artificial.study import artificial_corpus
    corpus = artificial_corpus("simple", split=split, evaluation_target=10)
    for name, source in [("validation", corpus.validation), ("heldout", corpus.heldout)]:
        counts = Counter(tuple(g.graph["training_condition"][:4]) for g in source())
        assert sum(counts.values()) == corpus.provenance[name + "_count"] == count
        assert len(set(counts.values())) == 1
    with pytest.raises(ValueError, match="evaluation_target"):
        artificial_corpus(evaluation_target=10, validation_per_class=1)


def test_nodefield_device_transfer_and_portable_checkpoint(tmp_path):
    import torch
    from nodefield import NodeField
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.experiments.runner import prepare_experiment

    pytest.importorskip("nsppk")
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1)
    cfg = config("device", "linear")
    model, batches = prepare_experiment(ArtificialStudy(), corpus, cfg)
    model.fit(batches)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    assert model.to(device) is model
    assert model.device.type == device
    path = model.save(tmp_path / "model.pkl")
    assert model.device.type == device
    assert next(model.backbone.parameters()).device.type == device
    saved = NodeField.load(path)
    assert saved.device.type == "cpu"
    assert next(saved.backbone.parameters()).device.type == "cpu"
    assert all(v.device.type == "cpu" for v in saved.context.buffers())
    loaded = NodeField.load(path, device=device)
    assert next(loaded.head.parameters()).device.type == device
    assert all(v.device.type == device for v in loaded.context.buffers())
    for name, value in loaded.backbone.state_dict().items():
        torch.testing.assert_close(value.cpu(), saved.backbone.state_dict()[name])


def test_mps_stochastic_generation_preserves_dropout_on_frozen_model():
    import torch
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.experiments.runner import prepare_experiment

    if not torch.backends.mps.is_available():
        pytest.skip("Requires Apple Metal")
    pytest.importorskip("nsppk")
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1)
    # Sum is unnecessary for the artificial example; the fitted linear map
    # also exercises device transfer and learned context correction.
    cfg = config("mps-draw", "linear")
    model, batches = prepare_experiment(ArtificialStudy(), corpus, cfg)
    model.fit(batches)
    model.to("mps")
    model.backbone.requires_grad_(False)
    for parameter in model.backbone.parameters():
        parameter.grad = None
    q = model.domain_adapter.conditions(list(corpus.heldout())[:1])
    first, = model.propose(q, seed=101)
    repeat, = model.propose(q, seed=101)
    other, = model.propose(q, seed=102)
    np.testing.assert_allclose(first.nodes, repeat.nodes)
    assert not np.allclose(first.nodes, other.nodes)
    assert all(p.grad is None for p in model.backbone.parameters())


def test_molecular_stochastic_inventory_preserves_exact_counts_and_seed():
    from types import SimpleNamespace
    from nodefield.domains.molecular.study import MolecularStudy
    study=MolecularStudy.__new__(MolecularStudy)
    study.q_scale=np.ones(4,dtype=np.float32)
    study.inventory=SimpleNamespace(predict=lambda q: np.tile(
        [5.,1.,1.,0.,0.,0.,0.,0.,0.,5.,1.,0.],(len(q),1)))
    study.local_dim=1
    study.raw=SimpleNamespace(root_projection=lambda q:q[:,2:3])
    study.scaler=SimpleNamespace(mean_=np.zeros(2),scale_=np.ones(2))
    q=np.tile([7.,12.,3.,2.],(32,1)).astype(np.float32)
    fixed=study.plan(q)
    sample=study.plan(q,inventory_noise=.8,rng=np.random.default_rng(4))
    repeat=study.plan(q,inventory_noise=.8,rng=np.random.default_rng(4))
    np.testing.assert_array_equal(sample.inventory,repeat.inventory)
    np.testing.assert_array_equal(sample.node_counts,fixed.node_counts)
    np.testing.assert_array_equal(sample.edge_counts,fixed.edge_counts)
    np.testing.assert_array_equal(sample.inventory.sum(1),fixed.node_counts)
    np.testing.assert_allclose(sample.additive_goal,fixed.additive_goal)
    assert len(np.unique(sample.inventory,axis=0))>1
    assert len(np.unique(fixed.inventory,axis=0))==1


def test_artificial_multicycle_grid_keeps_fifth_parameter_through_fit_and_generation(tmp_path):
    import networkx as nx
    pytest.importorskip("nsppk")
    from nodefield import NodeField
    from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.experiments.runner import prepare_experiment, prepare_validation_batches
    corpus = artificial_corpus("custom", split="instance-disjoint", cycle_sizes=4,
        path_lengths=2, branching_factors=2, branch_lengths=1, num_cycles=[1, 2, 3],
        train_per_class=2, evaluation_target=3)
    assert corpus.provenance["parameter_values"]["num_cycles"] == [1, 2, 3]
    assert corpus.provenance["condition_width"] == 5
    assert corpus.provenance["train_classes"] == [(4, 2, 2, 1, i) for i in (1, 2, 3)]
    study = ArtificialStudy()
    cases = list(corpus.train())
    q = study.conditions(cases)
    assert q.shape == (6, 5)
    for row, graph in zip(q, cases):
        condition = ArtificialCondition.from_vector(row)
        assert len(graph) == condition.node_count
        assert len(nx.cycle_basis(graph)) == condition.num_cycles
        assert ArtificialGrammar(condition).error(graph).valid
    cfg = config("multicycle", "nonlinear")
    model, batches = prepare_experiment(study, corpus, cfg)
    model.fit(batches, validation_batches=prepare_validation_batches(study, corpus, cfg))
    assert study.condition_dim == 5
    model.save(tmp_path / "model.pkl")
    restored = NodeField.load(tmp_path / "model.pkl")
    queries = np.asarray(corpus.provenance["heldout_classes"], dtype=np.float32)
    candidates = restored.generate(queries)
    for row, c in zip(queries, candidates):
        condition = ArtificialCondition.from_vector(row)
        assert c is not None
        assert c.graph.number_of_nodes() == condition.node_count
        assert c.graph.number_of_edges() == condition.edge_count
        assert len(nx.cycle_basis(c.graph)) == condition.num_cycles


def test_preparation_progress_for_molecules_and_artificial_graphs(capsys):
    pytest.importorskip("nsppk")
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from nodefield import AbstractStructureNodeEncoder
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.domains.molecular.study import MolecularStudy
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.experiments.runner import Corpus, prepare_experiment, prepare_validation_batches

    artificial = artificial_corpus("simple", train_per_class=2, validation_per_class=1)
    study = ArtificialStudy(node_transformer=AbstractStructureNodeEncoder(workers=2))
    cfg = config("artificial-preparation", "nonlinear")
    model, batches = prepare_experiment(study, artificial, cfg, verbose=1)
    assert sum(len(b.q) for b in batches()) == artificial.provenance["train_count"]
    prepare_validation_batches(study, artificial, cfg, verbose=1)
    capture = capsys.readouterr()
    assert "Embed graph nodes (AbstractGraph)" in capture.err
    assert "Train set-to-context network" in capture.err
    assert "Encode training graphs" in capture.err
    assert "Encode validation graphs" in capture.err

    cases = [case_from_mol(Chem.MolFromSmiles(s)) for s in
             ("CCCCCC", "CCCCCO", "CCCCCN", "C1CCCCC1", "CCOCNC", "CCCOCC")]
    molecular = Corpus(lambda: iter(cases[:4]), lambda: iter(cases[5:]),
                       {"train_count":4, "validation_count":1}, lambda: iter(cases[4:5]))
    study = MolecularStudy()
    cfg = config("molecular-preparation", "sum")
    _, batches = prepare_experiment(study, molecular, cfg, verbose=1)
    assert sum(len(b.q) for b in batches()) == 4
    assert not study.raw.cache
    prepare_validation_batches(study, molecular, cfg, verbose=1)
    capture = capsys.readouterr()
    assert "Embed molecular nodes (rooted NSPPK)" in capture.err
    assert "Encode training graphs" in capture.err
    assert "Encode validation graphs" in capture.err


def test_generic_artificial_training_never_parses_grammar_and_preserves_learned_counts(monkeypatch):
    from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus
    from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar
    from nodefield.experiments.runner import Corpus, prepare_experiment, prepare_validation_batches
    from nodefield import NodeField
    data=artificial_corpus("custom",split="instance-disjoint",cycle_sizes=[3,4],
        path_lengths=1,branching_factors=2,branch_lengths=1,num_cycles=[1,2],
        train_per_class=3,evaluation_target=4)
    train,valid,held=(list(factory()) for factory in (data.train,data.validation,data.heldout))
    corpus=Corpus(lambda:iter(train),lambda:iter(held),data.provenance,lambda:iter(valid))
    study=ArtificialStudy(learned_planner=True,learn_node_inventory=True,learn_edge_inventory=True,
                          enforce_node_inventory=True,enforce_edge_inventory=True)
    cfg=config("opaque-inventory","nonlinear")

    def forbidden(*args,**kwargs):
        raise AssertionError("Grammar is not a training or generation oracle")

    with monkeypatch.context() as patch:
        patch.setattr(ArtificialCondition,"from_vector",forbidden)
        patch.setattr(ArtificialGrammar,"error",forbidden)
        model,batches=prepare_experiment(study,corpus,cfg)
        assert study.plan.training_count==len(train)
        validation=prepare_validation_batches(study,corpus,cfg)
        model.fit(batches,validation_batches=validation)
        q=study.conditions(held)
        plan=model.planner(q)
        candidates=model.generate(q,use_feasibility=False)
        for i,c in enumerate(candidates):
            assert c is not None
            assert len(c.graph)==plan.node_counts[i]
            assert c.graph.number_of_edges()==plan.edge_counts[i]
            assert study.feasibility_validation_score(q[i],c) is None
            np.testing.assert_array_equal(
                np.bincount([d["label"] for _,d in c.graph.nodes(data=True)],minlength=study.n_labels),
                plan.inventory[i])
            np.testing.assert_array_equal(
                np.bincount([d["label"] for _,_,d in c.graph.edges(data=True)],minlength=study.n_edge_types),
                plan.edge_inventory[i])
    # The exact grammar remains available for independent post-training reporting.
    assert "structural_error" in study.evaluate(q[0],candidates[0])
