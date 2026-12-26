import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from nodefield_notebooks.embedding_dimension import _energy, paired_bootstrap, summarize


def test_projection_energy_is_bounded_and_recovers_full_rank():
    x=csr_matrix([[1.,0.],[0.,2.],[3.,1.]])
    one=TruncatedSVD(1,random_state=1).fit(x)
    two=TruncatedSVD(2,random_state=1).fit(x)
    assert 0<_energy(one,x)<1
    assert np.isclose(_energy(two,x),1.)


def test_dimension_summary_and_paired_bootstrap(tmp_path):
    for d in (8,32):
        path=tmp_path/"molecular"/f"d{d}"
        path.mkdir(parents=True)
        (path/"metrics.json").write_text(json.dumps({"dimension":d}))
        table=pd.DataFrame(dict(query=[0,0,1,1],relative_l2=[.1,.2,.3,.4],
                                valid=[True,False,True,True]))
        if d==8:
            table["relative_l2"]+=.1
        for split in ("test","validation"):
            table.to_csv(path/f"{split}_draws.csv",index=False)
        table.iloc[::2].to_csv(path/"test_true_nodes.csv",index=False)
        pd.DataFrame(dict(query=[0,1],unique_typed=[1,2])).to_csv(path/"test_diversity.csv",index=False)
    q=summarize(tmp_path)
    assert np.allclose(q.generated_valid,[.75,.75])
    assert np.allclose(q.generated_any_valid,[1.,1.])
    assert np.allclose(q.generated_relative_l2,[.35,.25])
    p=paired_bootstrap(tmp_path,replicates=100)
    diff=p[p.metric=="relative_l2"].iloc[0]
    assert np.isclose(diff.difference,.1)
    assert np.isclose(diff.lower,.1)
    assert np.isclose(diff.upper,.1)


def test_ring_oxygen_distinguishes_cyclic_and_exocyclic_oxygen():
    import networkx as nx
    from nodefield_notebooks.oxygen_ring_study import graph_ring_properties
    graph=nx.cycle_graph(5)
    graph.add_edge(0,5)
    nx.set_node_attributes(graph,"C","label")
    graph.nodes[5]["label"]="O"
    assert graph_ring_properties(graph)==dict(rank=1,oxygen=1,ring_oxygen=0,size=6)
    graph.nodes[5]["label"]="C"
    graph.nodes[1]["label"]="O"
    assert graph_ring_properties(graph)==dict(rank=1,oxygen=1,ring_oxygen=1,size=6)
    assert graph_ring_properties(nx.relabel_nodes(graph,{i:i+20 for i in graph}))==graph_ring_properties(graph)


def test_generic_abstract_graph_sum_matches_projected_node_sum():
    import networkx as nx
    from abstractgraph.operators import add, neighborhood, cycle
    from nodefield import GraphAdapter, NodeSumCondition
    from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer
    from nodefield.training.prepare import ExperimentConfig

    graphs=[nx.path_graph(4),nx.cycle_graph(5),nx.star_graph(4)]
    for graph in graphs:
        nx.set_node_attributes(graph,"C","label")
        nx.set_edge_attributes(graph,"single","label")
    transformer=labeled_abstract_node_transformer(nbits=6,workers=1,
        decomposition_function=add(neighborhood(radius=1),cycle(),dedup=False))
    provider=NodeSumCondition(transformer)
    adapter=GraphAdapter(condition_provider=provider,node_labels=("C",),edge_labels=("single",),
                         node_representation="abstract",node_transformer=transformer,
                         node_scaling="standard",feedback="direct")
    config=ExperimentConfig("sum-test",capacity=6,embedding_dim=3,context_mode="sum",
                             representation_examples=3)
    adapter.fit(graphs,config)
    records=adapter.encode(graphs)
    assert adapter.node_dim==6 and adapter.local_dim==3
    np.testing.assert_allclose(adapter.conditions(graphs),np.stack([r.condition for r in records]))
    for r in records:
        goal=adapter._sum_goal(r.condition[None],np.array([len(r.nodes)]))[0]
        np.testing.assert_allclose(r.nodes[:,3:].sum(axis=0),goal,atol=2e-4)
    # The non-warm path computes descriptors and node features in the same pass.
    fresh=adapter.encode([graphs[1]])[0]
    np.testing.assert_allclose(fresh.nodes,records[1].nodes)
    np.testing.assert_allclose(fresh.condition,records[1].condition)
