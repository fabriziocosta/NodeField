import numpy as np
import pytest


def test_batched_positive_feasibility_fit_matches_full_support():
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.domains.molecular.features import typed_graph
    from tests._study_fixtures import fit_molecular_support
    cases = [case_from_mol(Chem.MolFromSmiles(s))
             for s in ["CCCCCC", "CCCCCO", "C1CCCCC1", "CC1CCCCC1"]]
    assert all(c is not None for c in cases)
    graphs = [typed_graph(c.atoms,c.adjacency) for c in cases]
    full = fit_molecular_support(cases, batch_size=4)
    batched = fit_molecular_support(iter(cases), batch_size=2)
    assert batched.training_count == 4
    assert batched.estimator_names == ["valence","cycle","aromatic","structure","cycle_composition","path3"]
    assert np.all(batched.predict(graphs))
    for a,b in zip(full.feasibility_estimators,batched.feasibility_estimators):
        np.testing.assert_array_equal(a.cannot_exist_features_vec,b.cannot_exist_features_vec)
    novel = case_from_mol(Chem.MolFromSmiles("CCCCCN"))
    assert not batched.predict([typed_graph(novel.atoms, novel.adjacency)])[0]




def test_molecular_deduper_uses_canonical_identity_not_node_order():
    pytest.importorskip("abstractgraph.hashing")
    pytest.importorskip("rdkit")
    import networkx as nx
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol, canonical_molecular_identity
    from nodefield.domains.molecular.features import typed_graph
    from nodefield.optimization.spaces import IsomorphicGraphDeduplicator
    def graph(smiles):
        case=case_from_mol(Chem.MolFromSmiles(smiles))
        return typed_graph(case.atoms,case.adjacency)
    a=graph("CCCCCO")
    b=nx.relabel_nodes(a,{i:100-i for i in a})
    c=graph("CCCCCN")
    assert canonical_molecular_identity(a)==canonical_molecular_identity(b)
    assert canonical_molecular_identity(a)!=canonical_molecular_identity(c)
    deduper=IsomorphicGraphDeduplicator()
    assert len(deduper.fit_filter([a,b,c]))==2
    deduper.fit([a])
    assert deduper.filter([b,c])==[c]


def test_nodefield_owns_feasibility_fit_and_saved_generation_settings(tmp_path):
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from rdkit import Chem
    from nodefield import NodeField
    from nodefield.domains.molecular.adapter import case_from_mol
    from tests._study_fixtures import molecular_study
    from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment
    from nodefield.pipeline import GenerationSettings, TrainingSettings
    cases=[case_from_mol(Chem.MolFromSmiles(s)) for s in ["CCCCCC","CCCCCO","CCCCCN","C1CCCCC1"]]
    corpus=Corpus(lambda: iter(cases),lambda:iter(cases[:1]),{"source":"test"})
    config=ExperimentConfig("screening",capacity=8,embedding_dim=2,width=16,layers=1,
                            heads=2,batch_size=2,representation_examples=4,context_mode="sum",
                            training=TrainingSettings(head_steps=1,node_steps=1),
                            generation=GenerationSettings(use_feasibility=True,deduplicate=True))
    model,batches=prepare_experiment(molecular_study(),corpus,config)
    model.fit(batches,feasibility_examples=corpus.train())
    assert model.feasibility_estimator.training_count==4
    model.save(tmp_path/"model.pkl")
    restored=NodeField.load(tmp_path/"model.pkl")
    assert restored.feasibility_estimator.training_count==4
    assert restored.settings.generation.use_feasibility
    assert restored.settings.generation.deduplicate
    q=restored.domain_adapter.conditions(cases[:1])[0]
    result=restored.generate_samples(q,n_samples=2,max_attempts=4)
    assert result.deduplicated
    assert result.attempts <= 4
    assert all(restored.feasibility_estimator.predict([c.graph])[0] for c in result.candidates)


def test_local_violation_rows_exactly_decompose_global_counts():
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("rdkit")
    import networkx as nx
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.domains.molecular.features import typed_graph
    from tests._study_fixtures import fit_molecular_support
    cases = [case_from_mol(Chem.MolFromSmiles(s)) for s in
             ["CCCCCC", "CCCCCO", "C1CCCCC1"]]
    estimator = fit_molecular_support(cases)
    graph_cases = cases + [case_from_mol(Chem.MolFromSmiles(s)) for s in
                           ["CCCCCN", "CC1CCCC1", "CC(C)CCC"]]
    gs = [typed_graph(c.atoms, c.adjacency) for c in graph_cases]
    local = estimator.node_violations(gs)
    expected = estimator.violations(gs)
    np.testing.assert_array_equal(np.stack([x.sum(0) for x in local]), expected)
    np.testing.assert_array_equal(expected.sum(1) == 0, estimator.predict(gs))
    assert local[-1].sum() > 0
    assert np.count_nonzero(local[-1].sum(1)) > 0
    # Reverse insertion order and change identifiers. The local attribution
    # is associated to the original base node, not the position of its ID.
    original = gs[-1]
    relabeled = nx.Graph()
    relabeled.add_nodes_from((f"n{u}", original.nodes[u]) for u in reversed(list(original)))
    relabeled.add_edges_from((f"n{u}", f"n{v}", d) for u,v,d in original.edges(data=True))
    values = estimator.node_violations([relabeled])[0]
    np.testing.assert_array_equal(values, local[-1][::-1])
    mask = [True,False,False,True,False,True]
    np.testing.assert_array_equal(estimator.node_violations(gs, mask)[-1], local[-1][:,mask])


def test_three_edge_path_learns_cumulene_support_without_chemistry_rule():
    pytest.importorskip("abstractgraph_ml.feasibility")
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.domains.molecular.features import typed_graph
    from tests._study_fixtures import fit_molecular_support
    from nodefield.representation.graph_support import three_edge_paths
    import networkx as nx

    cases = [case_from_mol(Chem.MolFromSmiles(s), min_size=1)
             for s in ("CCCCCC", "CC=C=CC", "CC=CC=CC", "C1CCCCC1")]
    novel = case_from_mol(Chem.MolFromSmiles("C=C=C=CCC"), min_size=1)
    estimator = fit_molecular_support(cases, only_path=True)
    graphs = [typed_graph(c.atoms, c.adjacency) for c in cases]
    graph = typed_graph(novel.atoms, novel.adjacency)
    assert estimator.estimator_names == ["path3"]
    assert estimator.predict(graphs).all()
    assert not estimator.predict([graph])[0]
    assert estimator.node_violations([graph])[0].sum() > 0
    # Including the cumulene in the training data changes the decision.
    learned = fit_molecular_support(cases + [novel], only_path=True)
    assert learned.predict([graph])[0]
    assert len(three_edge_paths(nx.path_graph(4))) == 1
    assert len(three_edge_paths(nx.cycle_graph(4))) == 4
