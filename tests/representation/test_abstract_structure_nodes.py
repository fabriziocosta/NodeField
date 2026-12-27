import pickle
import networkx as nx
import numpy as np

from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder


def test_cached_unlabeled_node_features_follow_actual_node_order():
    g=nx.cycle_graph(4);g.add_edge(0,4);g.add_edge(4,5)
    nx.set_node_attributes(g,"ignored","label")
    perm=[3,0,5,1,4,2]
    h=nx.Graph()
    h.add_nodes_from((i,{"label":"different"}) for i in perm)
    h.add_edges_from(g.edges())
    encoder=AbstractStructureNodeEncoder(nbits=8,cache_size=8)
    original,reordered=encoder.transform([g,h])
    assert original.shape==(6,256)
    np.testing.assert_array_equal(original.toarray()[perm],reordered.toarray())
    assert len(encoder.cache)==1
    # Also check uncached vectorizer rather than only cached row permutation.
    fresh=AbstractStructureNodeEncoder(nbits=8,cache_size=0).transform([h])[0]
    np.testing.assert_array_equal(reordered.toarray(),fresh.toarray())
    assert not encoder.__getstate__()["cache"]


def test_artificial_study_accepts_supplied_node_transformer():
    from tests._study_fixtures import artificial_study
    from nodefield.domains.artificial.grammar import ArtificialCondition
    from nodefield_notebooks.artificial_grid import training_graph
    from nodefield.training.prepare import ExperimentConfig
    rng=np.random.default_rng(44)
    graphs=[training_graph(ArtificialCondition(n,2,2,1),rng) for n in (3,4,5,6)]
    transformer=AbstractStructureNodeEncoder(nbits=8)
    study=artificial_study(node_transformer=transformer)
    study.fit(graphs,ExperimentConfig("test",embedding_dim=4))
    embedded=study.embeddings(graphs)
    assert study.kernel is transformer
    assert all(x.shape==(len(g),4) for x,g in zip(embedded,graphs))
    assert all(np.isfinite(x).all() for x in embedded)


def test_molecular_custom_node_transformer_keeps_raw_nsppk_request():
    import pytest
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from abstractgraph.vectorize import AbstractGraphNodeTransformer
    from nodefield.representation.abstract_structure_nodes import structural_operator
    from nodefield.domains.molecular.adapter import case_from_mol
    from tests._study_fixtures import molecular_study
    from nodefield.training.prepare import ExperimentConfig
    cases=[case_from_mol(Chem.MolFromSmiles(s),min_size=3,max_size=8)
           for s in ("CCC","CCO","CCN","CC(C)O","C1CC1","CC(=O)O")]
    assert all(c is not None for c in cases)
    transform=AbstractGraphNodeTransformer(nbits=8,decomposition_function=structural_operator(),
                                           return_dense=False,n_jobs=1)
    study=molecular_study(node_transformer=transform)
    with pytest.raises(ValueError,match="Exact sum"):
        study.fit(cases,ExperimentConfig("custom",embedding_dim=4,context_mode="sum"))
    study.fit(cases,ExperimentConfig("custom",embedding_dim=4,context_mode="nonlinear"))
    study.fit_request_planner(cases,ExperimentConfig("custom",embedding_dim=4,context_mode="nonlinear"))
    q=study.conditions(cases)
    records=study.encode(cases)
    assert study.node_dim==4 and study.local_dim==4
    assert study.plan(q).additive_goal is None
    np.testing.assert_array_equal(study.plan(q).reverse_target,q)
    assert all(r.nodes.shape==(len(c.atoms),4) for r,c in zip(records,cases))
    np.testing.assert_array_equal(np.stack([r.condition for r in records]),q)


def test_direct_abstractgraph_transformer_with_opaque_condition_and_learned_counts():
    from abstractgraph.vectorize import AbstractGraphNodeTransformer
    from nodefield.representation.abstract_structure_nodes import structural_operator
    from tests._study_fixtures import artificial_study
    from nodefield.domains.artificial.grammar import ArtificialCondition
    from nodefield_notebooks.artificial_grid import training_graph
    from nodefield.training.prepare import ExperimentConfig,_batch
    rng=np.random.default_rng(46)
    graphs=[training_graph(ArtificialCondition(n,2,2,1),rng) for n in (3,4,5,6,7,8)]
    # External values: opaque to the domain and planner; no grammar metadata.
    for g in graphs:
        n=len(g);g.graph.clear();g.graph["q"]=np.array([n**2,n*.31+3,(-1)**n],np.float32)
    direct=AbstractGraphNodeTransformer(nbits=8,decomposition_function=structural_operator(),
                                        return_dense=True,n_jobs=1)
    study=artificial_study(node_transformer=direct,condition_getter=lambda g:g.graph["q"])
    cfg=ExperimentConfig("opaque",capacity=20,embedding_dim=4,context_mode="linear")
    study.fit(graphs,cfg)
    # Streaming corpora expose their size through provenance, not the generator.
    from unittest.mock import patch
    with patch("tqdm.auto.tqdm") as progress:
        study.fit_request_planner((g for g in graphs), cfg, total=len(graphs), verbose=1)
        assert progress.call_args.kwargs["total"] == len(graphs)
        progress.return_value.__enter__.return_value.update.assert_called_once_with(len(graphs))
    batch=_batch(study,graphs,cfg)
    assert study.condition_dim==3
    assert batch.q.shape==(6,3)
    assert batch.goal is None
    np.testing.assert_array_equal(batch.node_counts.numpy(),[len(g) for g in graphs])
    np.testing.assert_array_equal(batch.reverse_target.numpy(),study.conditions(graphs))


def test_labeled_factory_preserves_chemical_labels():
    from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer
    a=nx.path_graph(4);b=nx.path_graph(4)
    nx.set_node_attributes(a,"C","label");nx.set_node_attributes(b,"O","label")
    nx.set_edge_attributes(a,"single","label");nx.set_edge_attributes(b,"single","label")
    t=labeled_abstract_node_transformer(workers=1,nbits=8)
    x,y=t.transform([a,b])
    assert x.shape==y.shape==(4,256)
    assert (x!=y).nnz>0


def test_parallel_multicycle_features_preserve_original_coordinates():
    from nodefield_notebooks.artificial_grid import training_graph
    from nodefield.domains.artificial.grammar import ArtificialCondition
    rng = np.random.default_rng(13)
    graphs = [training_graph(ArtificialCondition(4, 2, 3, 1, n), rng)
              for n in (1, 2, 2, 3, 1, 2)]
    serial = AbstractStructureNodeEncoder(nbits=8, workers=1)
    parallel = AbstractStructureNodeEncoder(nbits=8, workers=2)
    a = serial.transform(graphs)
    b = parallel.transform(graphs)
    assert len(a) == len(b) == len(graphs)
    for x, y, g in zip(a, b, graphs):
        assert x.shape == y.shape == (len(g), 256)
        np.testing.assert_array_equal(x.toarray(), y.toarray())


def test_fast_sparse_rows_match_ecosystem_transformer():
    import networkx as nx
    import numpy as np
    from abstractgraph.operators import add, cycle, neighborhood, union_of_shortest_paths
    from abstractgraph.vectorize import AbstractGraphNodeTransformer
    from nodefield.representation.abstract_structure_nodes import _fast_node_rows
    transform = AbstractGraphNodeTransformer(nbits=6,
        decomposition_function=add(neighborhood(radius=1), cycle(),
            union_of_shortest_paths(length=(1,4)), dedup=False),
        return_dense=False,n_jobs=1)
    for graph in (nx.path_graph(9), nx.cycle_graph(8), nx.complete_graph(5), nx.barbell_graph(4,2)):
        nx.set_node_attributes(graph, {u:str(u%3) for u in graph}, "label")
        nx.set_edge_attributes(graph, "e", "label")
        expected = transform.transform([graph])[0]
        actual = _fast_node_rows(transform,graph)
        np.testing.assert_array_equal(actual.toarray(),expected.toarray())
