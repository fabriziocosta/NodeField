import networkx as nx
import numpy as np

from nodefield import DistancePairNodeTransformer, NodeSumCondition, distance_pair_features
from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer


def test_pairs_have_explicit_distance_blocks_and_participation_counts():
    graph=nx.path_graph(7)
    nx.set_node_attributes(graph,"C","label")
    x=distance_pair_features(graph,max_distance=6,nbits=4)
    assert x.shape==(7,96)
    # Exactly two copies of each unordered pair, one per endpoint.
    assert np.asarray(x.sum(axis=0)).reshape(6,16).sum(axis=1).tolist()==[12,10,8,6,4,2]
    assert np.asarray(x[0].toarray()).reshape(6,16).sum(axis=1).tolist()==[1]*6


def test_pair_features_are_row_equivariant_and_unlabeled_option_ignores_labels():
    graph=nx.path_graph(5)
    nx.set_node_attributes(graph,{u:str(u) for u in graph},"label")
    nx.set_edge_attributes(graph,"single","label")
    permutation=[4,2,0,3,1]
    h=nx.Graph()
    h.add_nodes_from((u,graph.nodes[u]) for u in permutation)
    h.add_edges_from(graph.edges(data=True))
    for signature in ("label","degree","neighborhood"):
        a=distance_pair_features(graph,endpoint_context=signature,use_labels=True)
        b=distance_pair_features(h,endpoint_context=signature,use_labels=True)
        np.testing.assert_array_equal(a.toarray()[permutation],b.toarray())
        unlabeled=distance_pair_features(graph,endpoint_context=signature,use_labels=False)
        nx.set_node_attributes(h,"other","label")
        nx.set_edge_attributes(h,"double","label")
        np.testing.assert_array_equal(unlabeled.toarray()[permutation],
            distance_pair_features(h,endpoint_context=signature,use_labels=False).toarray())
        nx.set_node_attributes(h,{u:str(u) for u in h},"label")
        nx.set_edge_attributes(h,"single","label")


def test_augmented_transformer_preserves_raw_counts_and_additive_condition():
    g=nx.cycle_graph(6); nx.set_node_attributes(g,"C","label")
    nx.set_edge_attributes(g,"single","label")
    base=labeled_abstract_node_transformer(nbits=6)
    model=DistancePairNodeTransformer(base,max_distance=3,pair_nbits=4,pair_weight=.5)
    provider=NodeSumCondition(model).fit([g])
    raw=model.transform([g])[0]
    assert raw.shape==(6,64+48)
    np.testing.assert_array_equal(raw[:,:64].toarray(),base.transform([g])[0].toarray())
    np.testing.assert_array_equal(provider.transform([g]),np.asarray(raw.sum(axis=0)))
    np.testing.assert_array_equal(provider.transform([g])[0,:2],[6,12])


def test_fragment_shells_collect_remote_features_without_root_order():
    from scipy.sparse import csr_matrix
    from nodefield import distance_fragment_shells
    g=nx.path_graph(4)
    features=csr_matrix(np.eye(4,dtype=np.float32))
    r=distance_fragment_shells(g,features,max_distance=3,nbits=2).toarray()
    np.testing.assert_array_equal(r[0].reshape(3,4),np.eye(4)[1:])
    np.testing.assert_array_equal(r[1].reshape(3,4),
                                  [np.eye(4)[0]+np.eye(4)[2],np.eye(4)[3],np.zeros(4)])
    p=[3,0,1,2]
    h=nx.Graph();h.add_nodes_from(p);h.add_edges_from(g.edges())
    np.testing.assert_array_equal(distance_fragment_shells(h,features[p],max_distance=3,nbits=2).toarray(),r[p])


def test_operator_pairs_use_actual_abstractgraph_combination_with_labeled_endpoints():
    from nodefield import operator_distance_pair_features
    graph=nx.path_graph(7)
    nx.set_node_attributes(graph,"C","label")
    nx.set_edge_attributes(graph,"single","label")
    features=operator_distance_pair_features(graph,max_distance=6,nbits=8)
    assert features.shape==(7,6*256)
    assert np.asarray(features.sum(axis=0)).reshape(6,256).sum(axis=1).tolist()==[12,10,8,6,4,2]
    h=graph.copy();h.nodes[0]["label"]="O"
    assert (features!=operator_distance_pair_features(h,max_distance=6,nbits=8)).nnz
    unlabeled=operator_distance_pair_features(graph,max_distance=6,nbits=8,use_labels=False)
    np.testing.assert_array_equal(unlabeled.toarray(),
        operator_distance_pair_features(h,max_distance=6,nbits=8,use_labels=False).toarray())
    p=[6,4,2,0,5,3,1]
    reordered=nx.Graph();reordered.add_nodes_from((u,graph.nodes[u]) for u in p)
    reordered.add_edges_from(graph.edges(data=True))
    np.testing.assert_array_equal(features.toarray()[p],
        operator_distance_pair_features(reordered,max_distance=6,nbits=8).toarray())


def test_multiscale_intervals_partition_pairs_for_both_constructors():
    from nodefield import operator_distance_pair_features, abstractgraph_pair_operators
    graph=nx.path_graph(8)
    nx.set_node_attributes(graph,"C","label")
    nx.set_edge_attributes(graph,"single","label")
    intervals=((1,1),(2,4),(5,7))
    for f in (distance_pair_features,operator_distance_pair_features):
        x=f(graph,intervals=intervals,nbits=8)
        assert x.shape==(8,768)
        np.testing.assert_array_equal(np.asarray(x.sum(axis=0)).reshape(3,256).sum(1),[14,30,12])
    assert len(abstractgraph_pair_operators(intervals))==3


def test_single_operator_range_matches_explicit_compositions_per_interval():
    from abstractgraph.graphs import AbstractGraph,get_mapped_subgraph
    from abstractgraph.vectorize import graph_hash_label_function_factory
    from nodefield import abstractgraph_pair_operators,operator_distance_pair_features
    g=nx.cycle_graph(8);g.add_edge(0,4)
    nx.set_node_attributes(g,{u:("O" if u in (1,5) else "C") for u in g},"label")
    nx.set_edge_attributes(g,"single","label");g.edges[0,4]["label"]="double"
    intervals=((1,1),(2,3),(3,4),(5,7));bits=8
    expected=np.zeros((len(g),len(intervals)*(1<<bits)))
    label=graph_hash_label_function_factory(nbits=bits)
    for i,operator in enumerate(abstractgraph_pair_operators(intervals)):
        abstract=AbstractGraph(graph=g);abstract.create_default_interpretation_node()
        result=operator(abstract)
        for _,attrs in result.interpretation_graph.nodes(data=True):
            col=i*(1<<bits)+label(attrs)
            for u in get_mapped_subgraph(attrs):expected[u,col]+=1
    np.testing.assert_array_equal(expected,
        operator_distance_pair_features(g,nbits=bits,intervals=intervals).toarray())


def test_operator_can_coarsen_bond_labels_but_preserve_node_labels():
    from nodefield import operator_distance_pair_features
    g=nx.path_graph(5);nx.set_node_attributes(g,"C","label");nx.set_edge_attributes(g,"single","label")
    h=g.copy();h.edges[0,1]["label"]="double"
    x=operator_distance_pair_features(g,nbits=12)
    assert (x!=operator_distance_pair_features(h,nbits=12)).nnz>0
    a=operator_distance_pair_features(g,nbits=12,use_edge_labels=False)
    b=operator_distance_pair_features(h,nbits=12,use_edge_labels=False)
    np.testing.assert_array_equal(a.toarray(),b.toarray())
    h.nodes[0]["label"]="O"
    assert (a!=operator_distance_pair_features(h,nbits=12,use_edge_labels=False)).nnz>0


def test_parallel_operator_transform_matches_batched_original_and_serial_pairs():
    from nodefield import operator_distance_pair_features
    from scipy.sparse import hstack
    graphs=[nx.path_graph(n) for n in (4,5,6,7,8)]
    for graph in graphs:
        nx.set_node_attributes(graph,{u:'O' if u%3==0 else 'C' for u in graph},'label')
        nx.set_edge_attributes(graph,'single','label')
    base=labeled_abstract_node_transformer(nbits=6,workers=2)
    wrapper=DistancePairNodeTransformer(base,intervals=((1,1),(2,4),(5,7)),pair_nbits=8)
    original=base.transform(graphs)
    result=wrapper.transform(graphs)
    for graph,raw,actual in zip(graphs,original,result):
        expected=hstack((raw,operator_distance_pair_features(graph,intervals=wrapper.intervals,nbits=8))).toarray()
        np.testing.assert_array_equal(actual.toarray(),expected)
    assert base.n_jobs==2
    np.testing.assert_array_equal(wrapper.transform(graphs[:1])[0].toarray(),result[0].toarray())
