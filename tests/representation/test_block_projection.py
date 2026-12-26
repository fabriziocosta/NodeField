import numpy as np
from scipy.sparse import csr_matrix
from nodefield import BlockTruncatedSVD


def test_block_projection_is_orthogonal_additive_and_retains_low_variance_family():
    rng=np.random.default_rng(5)
    raw=csr_matrix(np.c_[rng.normal(size=(20,5))*100,rng.normal(size=(20,4))])
    projection=BlockTruncatedSVD(4,block_sizes=(5,4),random_state=3).fit(raw)
    assert projection.allocation_.tolist()==[2,2]
    np.testing.assert_allclose(projection.components_@projection.components_.T,np.eye(4),atol=1e-6)
    assert np.all(projection.components_[:2,5:]==0)
    assert np.all(projection.components_[2:,:5]==0)
    np.testing.assert_allclose(projection.transform(raw).sum(0),
                               projection.transform(csr_matrix(raw.sum(0)))[0],atol=1e-8)


def test_block_projection_preserves_node_sum_context_with_real_transformer():
    import networkx as nx
    from functools import partial
    from nodefield import GraphAdapter, NodeSumCondition, DistancePairNodeTransformer
    from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer
    from nodefield.training.prepare import ExperimentConfig
    graphs=[nx.path_graph(4),nx.cycle_graph(5),nx.star_graph(4)]
    for g in graphs:
        nx.set_node_attributes(g,"C","label")
        nx.set_edge_attributes(g,"single","label")
    tf=DistancePairNodeTransformer(labeled_abstract_node_transformer(nbits=5),max_distance=3,pair_nbits=3)
    adapter=GraphAdapter(condition_provider=NodeSumCondition(tf),node_labels=("C",),edge_labels=("single",),
                         node_representation="abstract",node_transformer=tf,feedback="direct",
                         projection_factory=partial(BlockTruncatedSVD,block_sizes=(32,24)))
    adapter.fit(graphs,ExperimentConfig("block-sum",embedding_dim=4,context_mode="sum"))
    assert adapter.node_dim==7 and adapter.local_dim==4
    for r in adapter.encode(graphs):
        np.testing.assert_allclose(r.nodes[:,4:].sum(0),adapter._sum_goal(r.condition[None],np.array([len(r.nodes)]))[0],atol=2e-4)
