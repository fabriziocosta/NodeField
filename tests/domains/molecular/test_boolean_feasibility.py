import numpy as np
import pytest


def test_batched_positive_feasibility_fit_matches_full_support():
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.domains.molecular.features import typed_graph
    from nodefield.domains.molecular.feasibility import fit_molecular_feasibility
    cases = [case_from_mol(Chem.MolFromSmiles(s))
             for s in ["CCCCCC", "CCCCCO", "C1CCCCC1", "CC1CCCCC1"]]
    assert all(c is not None for c in cases)
    graphs = [typed_graph(c.atoms,c.adjacency) for c in cases]
    full = fit_molecular_feasibility(cases, batch_size=4)
    batched = fit_molecular_feasibility(iter(cases), batch_size=2)
    assert batched.training_count == 4
    assert batched.estimator_names == ["valence","cycle","aromatic","structure","cycle_composition"]
    assert np.all(batched.predict(graphs))
    for a,b in zip(full.feasibility_estimators,batched.feasibility_estimators):
        np.testing.assert_array_equal(a.cannot_exist_features_vec,b.cannot_exist_features_vec)
    novel = case_from_mol(Chem.MolFromSmiles("CCCCCN"))
    assert not batched.predict([typed_graph(novel.atoms, novel.adjacency)])[0]


def test_older_model_fits_and_caches_filter_from_original_training_split(tmp_path, monkeypatch):
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("rdkit")
    import json
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.domains.molecular.study import MolecularStudy
    import nodefield.domains.molecular.study as study_module
    cases = [case_from_mol(Chem.MolFromSmiles(s)) for s in ["CCCCCC","CCCCCO"]]
    calls = []
    def fake_cases(path, count, heldout, seed, min_size, max_size, *, validation_fraction):
        calls.append((path,count,heldout,seed,min_size,max_size,validation_fraction))
        return iter(cases)
    monkeypatch.setattr(study_module, "_cases", fake_cases)
    provenance = dict(path="fixture.csv", train_count=2, seed=914, min_size=6, max_size=7,
                      validation_fraction=.15, streaming=False)
    (tmp_path/"manifest.json").write_text(json.dumps(dict(model_sha256="trusted-fixture")))
    study = MolecularStudy()
    first = study.ensure_feasibility(tmp_path,provenance)
    assert first.training_count == 2
    assert calls == [("fixture.csv",2,False,914,6,7,.15)]
    fresh = MolecularStudy()
    second = fresh.ensure_feasibility(tmp_path,provenance)
    assert len(calls) == 1
    for a,b in zip(first.feasibility_estimators,second.feasibility_estimators):
        np.testing.assert_array_equal(a.cannot_exist_features_vec,b.cannot_exist_features_vec)


def test_molecular_deduper_uses_canonical_identity_not_node_order():
    pytest.importorskip("abstractgraph.hashing")
    pytest.importorskip("rdkit")
    import networkx as nx
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol, canonical_molecular_identity
    from nodefield.domains.molecular.features import typed_graph
    from nodefield.domains.molecular.feasibility import make_molecular_deduplicator
    def graph(smiles):
        case=case_from_mol(Chem.MolFromSmiles(smiles))
        return typed_graph(case.atoms,case.adjacency)
    a=graph("CCCCCO")
    b=nx.relabel_nodes(a,{i:100-i for i in a})
    c=graph("CCCCCN")
    assert canonical_molecular_identity(a)==canonical_molecular_identity(b)
    assert canonical_molecular_identity(a)!=canonical_molecular_identity(c)
    deduper=make_molecular_deduplicator()
    assert len(deduper.fit_filter([a,b,c]))==2
    deduper.fit([a])
    assert deduper.filter([b,c])==[c]
