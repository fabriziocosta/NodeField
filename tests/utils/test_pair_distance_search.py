import numpy as np
from scipy.sparse.csgraph import connected_components
from nodefield_notebooks.pair_distance_search import refine_adjacency


def test_distance_guided_search_preserves_graph_inventory_and_connectivity():
    n = 5
    a = np.zeros((n, n), dtype=int)
    for u, v, code in [(0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 4, 2), (4, 0, 1)]:
        a[u, v] = a[v, u] = code
    initial = a.copy()
    p = np.random.default_rng(4).uniform(.01, 1, (n, n, 3))
    p /= p.sum(-1, keepdims=True)
    d = np.log(np.full((10, 7), 1/7))
    b, info = refine_adjacency(a, p, np.full(n, 2), d, weight=.5, budget=50, seed=202)
    assert connected_components(b > 0)[0] == 1
    assert np.array_equal(a, initial)
    assert np.array_equal(b, b.T)
    assert not np.any(np.diag(b))
    assert np.array_equal(np.sort(a[np.triu_indices(n, 1)]), np.sort(b[np.triu_indices(n, 1)]))
    assert info['scored'] <= 50 and info['learned_improvement'] >= 0
    c, _ = refine_adjacency(a, p, np.full(n, 2), d, weight=.5, budget=50, seed=202)
    assert np.array_equal(b, c)


def test_role_test_respects_typed_automorphisms():
    import networkx as nx
    from nodefield_notebooks.anchor_identifiability import _same_rooted_role
    g=nx.path_graph(5)
    nx.set_node_attributes(g,'C','label')
    nx.set_edge_attributes(g,'single','label')
    assert _same_rooted_role(g,0,4)
    assert not _same_rooted_role(g,0,1)
    g.nodes[1]['label']='O'
    assert not _same_rooted_role(g,0,4)
