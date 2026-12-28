import numpy as np
import pytest

from nodefield.training.prepare import ExperimentConfig
from nodefield import GraphAdapter, MetadataCondition
from nodefield.domains.artificial.study import artificial_condition, artificial_measurements

def artificial_study(**kwargs):
    return GraphAdapter(condition_provider=MetadataCondition(artificial_condition),node_labels=range(9),edge_labels=range(3),evaluator=artificial_measurements,**kwargs)
from nodefield_notebooks.reporting import read_evaluation, latest_run
from nodefield.pipeline import GenerationSettings, TrainingSettings


def config(name, mode):
    return ExperimentConfig(name, capacity=24, embedding_dim=6, width=16, layers=1, heads=2,
        batch_size=4, representation_examples=8, reverse_steps=2, context_mode=mode,
        training=TrainingSettings(head_steps=2, node_steps=2, reverse_weight=.005),
        generation=GenerationSettings(draws=1), cache_encoded=True)








def test_random_reference_inherits_saved_split_and_bounds(tmp_path):
    import csv
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from nodefield_notebooks.molecular_data import molecular_corpus, sample_heldout_reference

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
    assert sample_heldout_reference(corpus.provenance, seed=22, previous_smiles=reference.smiles).smiles == reference.smiles
    next_reference = sample_heldout_reference(corpus.provenance, previous_smiles=reference.smiles)
    assert next_reference.smiles in heldout - {reference.smiles}
    only = sample_heldout_reference(corpus.provenance, pool_size=1)
    assert sample_heldout_reference(corpus.provenance, pool_size=1, previous_smiles=only.smiles).smiles == only.smiles
    with pytest.raises(ValueError):
        molecular_corpus(path, min_size=10, max_size=6)


def test_molecular_corpus_skips_scaffold_stereo_failure(tmp_path, monkeypatch):
    import csv
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from nodefield_notebooks.molecular_data import molecular_corpus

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
    from nodefield_notebooks.molecular_data import molecular_corpus, sample_heldout_reference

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






def test_nodefield_restores_best_head_before_node_and_best_node_at_end(monkeypatch):
    import torch
    from dataclasses import replace
    pytest.importorskip("nsppk")
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.training.prepare import prepare_experiment, prepare_validation_batches
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1, validation_per_class=1)
    cfg = replace(config("early-stop", "linear"),
                  training=TrainingSettings(head_steps=10, node_steps=10, patience=2,
                                            validation_interval=1, min_delta=0.))
    model, batches = prepare_experiment(artificial_study(), corpus, cfg)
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
    from nodefield_notebooks.molecular_data import molecular_corpus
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
    from nodefield_notebooks.artificial_data import artificial_corpus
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
    from nodefield_notebooks.artificial_data import artificial_corpus
    with pytest.raises(ValueError, match="all four"):
        artificial_corpus("custom", cycle_sizes=[3, 4])
    with pytest.raises(ValueError, match="distinct parameter combinations"):
        artificial_corpus("custom", cycle_sizes=3, path_lengths=1,
                          branching_factors=2, branch_lengths=1, validation_per_class=1)


def test_artificial_instance_split():
    pytest.importorskip("nsppk")
    from nodefield_notebooks.artificial_data import artificial_corpus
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
    from nodefield_notebooks.artificial_data import artificial_corpus
    corpus = artificial_corpus("simple", split=split, evaluation_target=10)
    for name, source in [("validation", corpus.validation), ("heldout", corpus.heldout)]:
        counts = Counter(tuple(g.graph["training_condition"][:4]) for g in source())
        assert sum(counts.values()) == corpus.provenance[name + "_count"] == count
        assert len(set(counts.values())) == 1
    with pytest.raises(ValueError, match="evaluation_target"):
        artificial_corpus(evaluation_target=10, validation_per_class=1)












def test_generic_artificial_training_never_parses_grammar_and_preserves_learned_counts(monkeypatch):
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar
    from nodefield.training.prepare import Corpus, prepare_experiment, prepare_validation_batches
    from nodefield import NodeField, GraphAdapter
    data=artificial_corpus("custom",split="instance-disjoint",cycle_sizes=[3,4],
        path_lengths=1,branching_factors=2,branch_lengths=1,num_cycles=[1,2],
        train_per_class=3,evaluation_target=4)
    train,valid,held=(list(factory()) for factory in (data.train,data.validation,data.heldout))
    corpus=Corpus(lambda:iter(train),lambda:iter(held),data.provenance,lambda:iter(valid))
    study=artificial_study(node_inventory="enforce",edge_inventory="enforce")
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
            assert model.feasibility_estimator is None
            np.testing.assert_array_equal(
                np.bincount([d["label"] for _,d in c.graph.nodes(data=True)],minlength=study.n_labels),
                plan.inventory[i])
            np.testing.assert_array_equal(
                np.bincount([d["label"] for _,_,d in c.graph.edges(data=True)],minlength=study.n_edge_types),
                plan.edge_inventory[i])
    # The exact grammar remains available for independent post-training reporting.
    assert "structural_error" in study.evaluate(q[0],candidates[0])


def test_cached_training_batches_are_prepared_once(monkeypatch):
    import torch
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.training import prepare
    from tests._study_fixtures import artificial_study

    torch.set_num_threads(1)
    config = ExperimentConfig("cache-test", capacity=30, embedding_dim=4, width=8,
        layers=1, heads=1, batch_size=4, representation_examples=4,
        reverse_steps=1, context_mode="linear", cache_encoded=True)
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1)
    _, batches = prepare.prepare_experiment(artificial_study(), corpus, config)
    original = prepare._batch
    def unexpected(*args, **kwargs):
        raise AssertionError("A cached batch should not be padded or planned again")
    monkeypatch.setattr(prepare, "_batch", unexpected)
    first, second = list(batches()), list(batches())
    assert len(first) == len(second) > 0
    assert all(a is b for a,b in zip(first,second))
    monkeypatch.setattr(prepare, "_batch", original)


def test_size_bucketed_batches_keep_all_examples_and_reduce_padding():
    from types import SimpleNamespace
    from nodefield.training.prepare import _size_bucketed_batches
    sizes = [3, 9, 4, 8, 3, 9, 4, 8, 2, 8, 2]
    records = [SimpleNamespace(nodes=range(n), key=i) for i,n in enumerate(sizes)]
    ordinary=list(_size_bucketed_batches(iter(records),2,0))
    grouped=list(_size_bucketed_batches(iter(records),2,4))
    assert [r.key for b in ordinary for r in b] == list(range(len(records)))
    assert sorted(r.key for b in grouped for r in b) == list(range(len(records)))
    def padded(batches):
        return sum(len(b)*max(len(r.nodes) for r in b)**2 for b in batches)
    assert padded(grouped) < padded(ordinary)


def test_latest_run_selects_requested_field_without_overwriting_pointer(tmp_path):
    import json
    import os

    directory = tmp_path / "artificial"
    directory.mkdir()

    def make_run(name, field, timestamp, *, dataset=True):
        run = directory / name
        run.mkdir()
        (run / "model.pkl").write_bytes(b"model")
        manifest = run / "manifest.json"
        manifest.write_text(json.dumps({
            "dataset": {"field_model": field} if dataset else {},
            "config": {"field_model": "regression" if dataset else field},
        }))
        os.utime(manifest, (timestamp, timestamp))
        return run

    older = make_run("flow-old", "anchored_flow", 1)
    newer = make_run("flow-new", "anchored_flow", 2)
    regression = make_run("latest-regression", "regression", 3, dataset=False)
    pointer = directory / "latest.json"
    pointer.write_text(json.dumps({"run": regression.name}))
    assert latest_run(tmp_path, "artificial") == regression
    assert latest_run(tmp_path, "artificial", field_model="anchored_flow") == newer
    assert latest_run(tmp_path, "artificial", field_model="regression") == regression
    assert json.loads(pointer.read_text())["run"] == regression.name
    with pytest.raises(FileNotFoundError, match="No saved 'flow'"):
        latest_run(tmp_path, "artificial", field_model="flow")
    pointer.write_text(json.dumps({"run": older.name}))
    assert latest_run(tmp_path, "artificial", field_model="anchored_flow") == older


@pytest.mark.parametrize("cache_encoded", [False, True])
def test_augmentation_hook_preserves_fitting_and_heldout_partition(cache_encoded):
    """Synthetic examples enter training only, after the real-only fit."""
    from dataclasses import replace
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.training.prepare import Corpus, prepare_experiment, prepare_validation_batches
    from tests._study_fixtures import artificial_study

    data = artificial_corpus("simple", train_per_class=2, heldout_per_class=1,
                             validation_per_class=1)
    originals = list(data.train())
    validation = list(data.validation())
    heldout = list(data.heldout())
    corpus = Corpus(lambda: iter(originals), lambda: iter(heldout),
                    dict(data.provenance), lambda: iter(validation))
    cfg = replace(config("augmentation-hook", "linear"), cache_encoded=cache_encoded)
    extra = originals[0].copy()
    calls = []

    def augment(model, original_corpus):
        calls.append(1)
        assert model.planner.training_count == len(originals)
        assert list(original_corpus.train()) == originals
        return [extra, extra.copy()]

    model, batches = prepare_experiment(artificial_study(), corpus, cfg, augment_training=augment)
    assert calls == [1]
    assert corpus.provenance["train_count"] == len(originals)
    assert corpus.provenance["effective_train_count"] == len(originals)+2
    assert model.planner.training_count == len(originals)
    for _ in range(2):
        assert sum(len(batch.q) for batch in batches()) == len(originals)+2
    vb = prepare_validation_batches(model.domain_adapter, corpus, cfg)
    assert sum(len(batch.q) for batch in vb()) == len(validation)
    assert list(corpus.heldout()) == heldout
