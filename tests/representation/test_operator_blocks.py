import networkx as nx
import numpy as np
from nodefield import OperatorBlockNodeTransformer,operator_node_features,unlabeled_shortest_path_operators,NodeSumCondition
from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer


def test_shortest_path_union_participation_includes_internal_nodes_and_is_unlabeled():
    g=nx.path_graph(5)
    nx.set_node_attributes(g,{u:str(u) for u in g},"label")
    nx.set_edge_attributes(g,"single","label")
    op=unlabeled_shortest_path_operators(((2,2),))[0]
    a=operator_node_features(g,op,nbits=8)
    np.testing.assert_array_equal(np.asarray(a.sum(1)).ravel(),[1,2,3,2,1])
    h=g.copy()
    nx.set_node_attributes(h,"O","label")
    nx.set_edge_attributes(h,"double","label")
    assert (a!=operator_node_features(h,op,nbits=8)).nnz==0
    c=nx.cycle_graph(4)
    # Opposite vertices have two equal shortest paths each; the union is
    # the entire 4-cycle, not an arbitrarily chosen single path. The
    # actual operator also deduplicates the identical mapped union from
    # the two opposite endpoint pairs.
    np.testing.assert_array_equal(np.asarray(operator_node_features(c,op,nbits=8).sum(1)).ravel(),[1]*4)


def test_generic_operator_blocks_preserve_base_features_and_sum_projection_contract():
    g=nx.path_graph(5)
    nx.set_node_attributes(g,"C","label")
    nx.set_edge_attributes(g,"single","label")
    base=labeled_abstract_node_transformer(nbits=6)
    ops=unlabeled_shortest_path_operators(((1,1),(2,3)))
    wrapper=OperatorBlockNodeTransformer(base,ops,nbits=8)
    provider=NodeSumCondition(wrapper).fit([g])
    raw=wrapper.transform([g])[0]
    assert raw.shape==(5,64+512)
    np.testing.assert_array_equal(raw[:,:64].toarray(),base.transform([g])[0].toarray())
    np.testing.assert_array_equal(provider.transform([g]),np.asarray(raw.sum(0)))
    p=[4,2,0,1,3]
    h=nx.Graph();h.add_nodes_from((v,g.nodes[v]) for v in p);h.add_edges_from(g.edges(data=True))
    np.testing.assert_array_equal(wrapper.transform([h])[0].toarray(),raw.toarray()[p])
