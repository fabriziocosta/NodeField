import itertools
import networkx as nx
import numpy as np
from nodefield.reconstruction.typed_reconstruction import _screen_pairs, solve_generic


def test_screening_preserves_optimal_connected_graph_by_enumeration():
    rng = np.random.default_rng(88)
    n, e = 5, 5
    i, j = np.triu_indices(n,1)
    for _ in range(10):
        cost = rng.normal(size=len(i))
        target = rng.uniform(1,3,n)
        weight=.5
        keep = _screen_pairs(i,j,n,cost,target,e,weight)
        best, restricted = np.inf,np.inf
        for subset in itertools.combinations(range(len(i)),e):
            ix=np.asarray(subset)
            graph=nx.Graph()
            graph.add_nodes_from(range(n))
            graph.add_edges_from(zip(i[ix],j[ix]))
            if not nx.is_connected(graph):
                continue
            value=cost[ix].sum()+weight*np.abs(np.array([graph.degree(u) for u in range(n)])-target).sum()
            best=min(best,value)
            if keep[ix].all(): restricted=min(restricted,value)
        assert restricted == best


def test_confident_large_graph_is_screened_without_losing_edges_or_connectivity():
    n=40
    p=np.full((n,n),.001)
    for u,v in nx.cycle_graph(n).edges():
        p[u,v]=p[v,u]=.99
    prob=np.stack([1-p,p],axis=-1)
    actual,diag=solve_generic(prob,np.full(n,2),n)
    assert diag["candidate_pairs"] < diag["full_pairs"]//4
    assert nx.is_connected(nx.from_numpy_array(actual))
    assert np.all((actual>0).sum(1)==2)


def test_greedy_head_ablation_never_calls_milp_and_preserves_types(monkeypatch):
    from nodefield.reconstruction import connected_milp
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
    from nodefield.contracts import NodeProposal
    def forbidden(*args, **kwargs):
        raise AssertionError("MILP disabled")
    monkeypatch.setattr(connected_milp,"solve_connected_milp", forbidden)
    n=4
    p=np.zeros((n,n,3))
    p[...,0]=.9
    p[...,2]=.1
    for u,v in nx.path_graph(n).edges():
        p[u,v]=p[v,u]=[.01,.01,.98]
    proposal=NodeProposal(np.zeros((n,2)),np.ones((n,1)),np.full(n,2.),p,n,3,np.array([1.]),np.array([n]))
    decoder=GenericTypedDecoder(strategy="greedy",node_labels=("C",),edge_labels=("single","double"))
    c=decoder(proposal)
    assert c.diagnostics["milp_calls"] == 0
    assert nx.is_connected(c.graph) and c.graph.number_of_edges()==3
    assert all(d["label"] == "double" for _,_,d in c.graph.edges(data=True))
