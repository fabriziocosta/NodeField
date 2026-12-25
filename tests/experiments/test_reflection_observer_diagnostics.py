from types import SimpleNamespace
import numpy as np
import pytest

from nodefield.experiments.shared.reflection_observer_scaling import balanced_condition_pool
from nodefield.experiments.shared.reflection_rich_feedback import ConcreteDescriptorVerifier


def test_balanced_nested_real_pool_uses_only_given_classes():
    classes=np.arange(12,dtype=np.float32).reshape(3,4)
    a=balanced_condition_pool(classes,10,np.random.default_rng(7))
    b=balanced_condition_pool(classes,100,np.random.default_rng(7))
    np.testing.assert_array_equal(a,b[:10])
    assert set(map(tuple,b))==set(map(tuple,classes))
    for start in range(0,99,3):
        assert set(map(tuple,b[start:start+3]))==set(map(tuple,classes))


def test_concrete_descriptor_verifier_is_actual_root_sum_error():
    class Encoder:
        def transform(self,graphs):
            return graphs
    ref=np.array([[1.,0.],[1.,2.]])
    other=np.array([[3.,0.],[0.,2.]])
    q=np.array([[4.,1.,3.,2.]])
    verifier=ConcreteDescriptorVerifier(Encoder(),q,[ref])
    scores=verifier(q[0],[SimpleNamespace(graph=ref),SimpleNamespace(graph=other)])
    assert scores[0]==0
    assert scores[1]==pytest.approx(1/8)


def test_generated_critic_features_repeat_only_requested_condition_on_active_nodes():
    from nodefield.experiments.shared.reflection_generated_observer import critic_tensors
    domain=SimpleNamespace(node_dim=2,q_scale=np.array([4,2],dtype=np.float32),
                           embeddings=lambda graphs:graphs)
    x,m=critic_tensors(domain,[np.array([[.1,.2],[.3,.4]],np.float32)],
                       np.array([[2,1]],np.float32),capacity=3)
    np.testing.assert_allclose(x.numpy()[0,:2,2:],[[.5,.5],[.5,.5]])
    assert m.tolist()==[[True,True,False]]
    assert not x.numpy()[0,2].any()


def test_abstract_decomposition_ignores_semantic_labels_and_node_ids():
    import networkx as nx
    from nodefield.experiments.shared.reflection_abstract_structure import (
        structural_decomposition, structural_distance,
    )
    g=nx.cycle_graph(4);g.add_edge(0,4);g.add_edge(4,5)
    h=nx.relabel_nodes(g,{i:chr(65+i) for i in g})
    nx.set_node_attributes(g,"first","label")
    nx.set_node_attributes(h,"second","label")
    nx.set_edge_attributes(g,0,"label")
    nx.set_edge_attributes(h,42,"label")
    a,b=structural_decomposition(g),structural_decomposition(h)
    assert structural_distance(a,b)==0
    assert structural_distance(a,structural_decomposition(nx.path_graph(6)))>0


def test_shortest_path_union_vectorization_matches_abstractgraph_operator():
    import networkx as nx
    from abstractgraph.operators import union_of_shortest_paths_decomposition_function
    from nodefield.experiments.shared.reflection_abstract_structure import shortest_union_statistics
    g=nx.cycle_graph(4);g.add_edge(0,4)
    nodes,_,_,_,masks,edges=shortest_union_statistics(g)
    expected=union_of_shortest_paths_decomposition_function(g,min_len=1,max_len=10)
    actual=[set(np.asarray(nodes)[m]) for m in masks]
    assert actual==[set(c) for c in expected]
    assert edges.tolist()==[g.subgraph(c).number_of_edges() for c in expected]
