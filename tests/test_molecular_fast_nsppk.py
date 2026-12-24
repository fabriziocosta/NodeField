"""Strict regression of the specialized molecular NSPPK path."""
import networkx as nx
import numpy as np
from nsppk import NSPPK, NodeNSPPK, get_structural_node_vectors
from scipy.sparse import vstack
from sklearn.decomposition import TruncatedSVD
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import CombinedRootNodeKernel, StructuralRootKernel
from conditional_node_field_graph_generator.nsppk_features import (fast_graph_transform, fast_local_and_root_rows,
    fast_local_rows, fast_root_rows, supports_local_kernel, supports_graph_kernel,
    clear_hash_caches, hash_cache_info)
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import GRAPH_KERNEL, NODE_KERNEL, parse_case, typed_graph


def reference_graph_and_node_kernels(graphs):
    return NSPPK(**GRAPH_KERNEL).fit(graphs[:1]),NodeNSPPK(**NODE_KERNEL).fit(graphs[:1])


def labeled(g):
    nx.set_node_attributes(g,{u:['C','O','N'][i%3] for i,u in enumerate(g)},'label')
    nx.set_edge_attributes(g,{(u,v):['single','double','triple'][i%3] for i,(u,v) in enumerate(g.edges)},'label')
    return g


def examples():
    # Multiple equal-length shortest paths, cycles, disconnected parts and
    # tiny components test trailing zeros and connector union membership.
    gs=[labeled(nx.path_graph(9)),labeled(nx.cycle_graph(8)),
        labeled(nx.complete_graph(5)),labeled(nx.grid_2d_graph(3,3)),
        labeled(nx.disjoint_union(nx.path_graph(5),nx.empty_graph(1))),
        labeled(nx.empty_graph(1))]
    gs.append(nx.relabel_nodes(gs[2],{u:f'node_{u}' for u in gs[2]}))
    for s in ('CC1=CC=CC=C1O','C1CC2CCC1CC2','CCOC(=O)C1=CC=CC=C1N','CCN(CC)CC','CC#CCN'):
        c=parse_case(s)
        if c is not None:gs.append(typed_graph(c.atoms,c.adjacency))
    return gs


def test_exact_graph_root_local_rows_and_cache():
    gs=examples();gk,nk=reference_graph_and_node_kernels(gs)
    assert supports_graph_kernel(gk) and supports_local_kernel(nk)
    refs=StructuralRootKernel().reference_transform(gs)
    lref=nk.transform(gs);qref=gk.transform(gs)
    clear_hash_caches()
    local,roots=fast_local_and_root_rows(gs)
    for a,b in zip(refs,roots):np.testing.assert_array_equal(a.toarray(),b.toarray())
    for a,b in zip(lref,local):np.testing.assert_array_equal(a.toarray(),b.toarray())
    np.testing.assert_array_equal(qref.toarray(),fast_graph_transform(gs,gk).toarray())
    for a,b in zip(refs,fast_root_rows(gs)):np.testing.assert_array_equal(a.toarray(),b.toarray())
    for a,b in zip(lref,fast_local_rows(gs)):np.testing.assert_array_equal(a.toarray(),b.toarray())
    assert hash_cache_info()['_pair_signature']['hits']>0
    # No feature/provenance attributes should leak into the caller's graph.
    assert all('_bfs_cache' not in g.graph for g in gs)
    assert all(set(attr)=={'label'} for g in gs for _,attr in g.nodes(data=True))


def test_fitted_node_projection_and_exact_graph_sum_unchanged():
    gs=examples();gk,local=reference_graph_and_node_kernels(gs);root=StructuralRootKernel()
    roots=root.reference_transform(gs);locals_=local.transform(gs)
    ls=TruncatedSVD(n_components=4,random_state=2).fit(vstack(locals_))
    rs=TruncatedSVD(n_components=5,random_state=2).fit(gk.transform(gs))
    kernel=CombinedRootNodeKernel(local,root,ls,rs)
    a=kernel.reference_transform(gs);b,q=kernel.transform_with_graph(gs)
    for x,y in zip(a,b):np.testing.assert_array_equal(x.toarray(),y.toarray())
    np.testing.assert_array_equal(q.toarray(),gk.transform(gs).toarray())
    for x,y in zip(a,kernel.transform(gs)):np.testing.assert_array_equal(x.toarray(),y.toarray())


def test_unsupported_kernel_or_graph_uses_reference():
    gs=[nx.path_graph(5),nx.cycle_graph(6)]  # absent labels -> reference defaults
    gk,nk=reference_graph_and_node_kernels(gs)
    q=gk.transform(gs)
    np.testing.assert_array_equal(fast_graph_transform(gs,gk).toarray(),q.toarray())
    for a,b in zip(StructuralRootKernel().reference_transform(gs),fast_root_rows(gs)):
        np.testing.assert_array_equal(a.toarray(),b.toarray())
    for a,b in zip(nk.transform(gs),fast_local_rows(gs)):
        np.testing.assert_array_equal(a.toarray(),b.toarray())
    other=NSPPK(**{**GRAPH_KERNEL,'radius':1}).fit(gs[:1])
    assert not supports_graph_kernel(other)
    np.testing.assert_array_equal(fast_graph_transform(gs,other).toarray(),other.transform(gs).toarray())


def test_optional_pair_tuple_and_aggregate_graph_modes_are_exact():
    gs=examples();gk,nk=reference_graph_and_node_kernels(gs)
    q=gk.transform(gs);r=StructuralRootKernel().reference_transform(gs);l=nk.transform(gs)
    for options in ({'pair_batch':True},{'aggregate_graph':True}):
        np.testing.assert_array_equal(fast_graph_transform(gs,gk,**options).toarray(),q.toarray())
    local,roots=fast_local_and_root_rows(gs,pair_batch=True)
    for a,b in zip(local,l):np.testing.assert_array_equal(a.toarray(),b.toarray())
    for a,b in zip(roots,r):np.testing.assert_array_equal(a.toarray(),b.toarray())
    cache=hash_cache_info()['_root_pair_codes']
    assert 0<cache['currsize']<=8192
