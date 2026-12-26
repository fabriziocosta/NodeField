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
