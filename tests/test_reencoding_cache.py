import networkx as nx
import numpy as np
import pytest

from conditional_node_field_graph_generator.reencoding_cache import IsomorphicEncoderCache


def adjacency(g):
    return nx.to_numpy_array(g, dtype=int, weight=None)


def features(m):
    # Edge kinds are respected; rooted triangle and weighted-degree features.
    present = (m != 0).astype(int)
    x = np.stack([m.sum(-1), present.sum(-1),
                  np.diagonal(present @ present @ present, axis1=1, axis2=2)], axis=-1)
    return x, present.sum((1, 2))[:, None]


def test_exact_and_isomorphic_hits_in_same_and_subsequent_batch():
    a = adjacency(nx.path_graph(5))
    a[1, 2] = a[2, 1] = 2
    p = np.array([3, 0, 4, 1, 2])
    b = a[np.ix_(p, p)]
    cache = IsomorphicEncoderCache(features, max_entries=2)
    inputs = np.stack([a, b, a])
    wanted = features(inputs)
    actual = cache(inputs)
    np.testing.assert_array_equal(actual[0], wanted[0])
    np.testing.assert_array_equal(actual[1], wanted[1])
    info = cache.cache_info()
    assert (info.requested, info.encoded, info.exact_hits, info.isomorphic_hits) == (3, 1, 1, 1)
    actual[0][:] = -1000  # Results cannot corrupt cached values.
    np.testing.assert_array_equal(cache(b[None])[0], features(b[None])[0])
    assert cache.cache_info().encoded == 1


def test_groups_and_edge_types_and_hash_collisions(monkeypatch):
    monkeypatch.setattr(IsomorphicEncoderCache, "_bucket", staticmethod(lambda g: "collision"))
    a = adjacency(nx.path_graph(5))
    p = [0, 3, 2, 1, 4]
    b = a[np.ix_(p, p)]
    c = a.copy()
    c[0, 1] = c[1, 0] = 2
    cache = IsomorphicEncoderCache(features, node_groups=range(5))
    matrices = np.stack([a, b, c])
    np.testing.assert_array_equal(cache(matrices)[0], features(matrices)[0])
    # Unique vertex groups forbid any nonidentity assignment.
    assert cache.cache_info().encoded == 3
    cache = IsomorphicEncoderCache(features)
    a2 = adjacency(nx.star_graph(4))
    matrices = np.stack([a, b, c, a2])
    np.testing.assert_array_equal(cache(matrices)[0], features(matrices)[0])
    assert cache.cache_info().encoded == 3


def test_eviction_and_schema_and_readonly():
    a, b = adjacency(nx.path_graph(4)), adjacency(nx.star_graph(3))
    def encoder(x):
        assert not x.flags.writeable
        return features(x)[0]
    cache = IsomorphicEncoderCache(encoder, max_entries=1)
    np.testing.assert_array_equal(cache(np.stack([a, b])), features(np.stack([a, b]))[0])
    assert cache.cache_info().entries == 1 and cache.cache_info().evicted == 1
    cache(a[None])
    assert cache.cache_info().encoded == 3
    cache.clear()
    assert cache.cache_info().encoded == 0
    with pytest.raises(ValueError, match="fixed number"):
        cache(adjacency(nx.path_graph(5))[None])
    with pytest.raises(ValueError, match="symmetric integer"):
        cache(np.ones((1, 4, 4)))
    cache.encoder = lambda x: features(x)[0]
    cache(a[None])
    cache.encoder = lambda x: features(x)
    with pytest.raises(ValueError, match="schema"):
        cache(b[None])
    assert cache.cache_info().encoded == 1


def test_cache_does_not_change_search_objective():
    from conditional_node_field_graph_generator.reencoding import reencode_adjacency
    a = adjacency(nx.path_graph(6))
    target = features(adjacency(nx.star_graph(5))[None])[0][0]
    # Slot-dependent edge priors are allowed in OBJECTIVE even though
    # the underlying encoder is equivariant. The cache remaps features.
    p = np.random.default_rng(42).uniform(.1, .9, size=a.shape)
    kwargs = dict(edge_probabilities=p, edge_weight=.1,
                  max_evaluations=200, seed=3, allow_node_reassignment=True,
                  max_iterations=6, target_loss=None)
    encode = lambda x: features(x)[0]
    plain = reencode_adjacency(a, target, encode, **kwargs)
    cache = IsomorphicEncoderCache(encode)
    cached = reencode_adjacency(a, target, cache, **kwargs)
    assert cached.evaluated == plain.evaluated
    np.testing.assert_array_equal(cached.adjacency, plain.adjacency)
    assert cached.final_loss == pytest.approx(plain.final_loss)
    assert cache.cache_info().encoded < cached.evaluated


def test_match_budget_falls_back_to_exact_encoding_and_large_graphs():
    a = adjacency(nx.path_graph(6))
    p = [1, 3, 2, 4, 0, 5]
    b = a[np.ix_(p, p)]
    matrices = np.stack([a, b, b])
    cache = IsomorphicEncoderCache(features, max_match_checks=1)
    np.testing.assert_array_equal(cache(matrices)[0], features(matrices)[0])
    info = cache.cache_info()
    assert info.encoded == 2 and info.exact_hits == 1 and info.budget_fallbacks > 0
    cache = IsomorphicEncoderCache(features, max_isomorphism_nodes=5)
    np.testing.assert_array_equal(cache(matrices)[0], features(matrices)[0])
    assert cache.cache_info().encoded == 2 and cache.cache_info().isomorphic_hits == 0


def test_group_preserving_mapping_with_static_typed_atom_features():
    groups = np.array([0, 0, 1, 1, 1, 0])
    a = adjacency(nx.path_graph(6))
    a[1, 2] = a[2, 1] = 2
    def atom_features(x):
        # Immutable atom classes affect each receiver's local features.
        node = np.broadcast_to(groups, x.shape[:2])
        return np.stack([node, x.sum(-1), x @ groups], axis=-1)
    p = [5, 0, 4, 2, 3, 1]
    b = a[np.ix_(p, p)]
    c = a[np.ix_([2, 1, 0, 3, 4, 5], [2, 1, 0, 3, 4, 5])]
    cache = IsomorphicEncoderCache(atom_features, node_groups=groups.tolist())
    mats = np.stack([a, b, c])
    np.testing.assert_array_equal(cache(mats), atom_features(mats))
    assert cache.cache_info().isomorphic_hits == 1
    assert cache.cache_info().encoded == 2


def test_large_matrix_exact_keys_keep_binary_and_typed_graphs_separate():
    a = adjacency(nx.path_graph(70))
    b = a.copy()
    b[2, 3] = b[3, 2] = 2
    c = a.copy()
    c[4, 6] = c[6, 4] = 1
    mats = np.stack([a, b, a, c, b])
    cache = IsomorphicEncoderCache(features)
    np.testing.assert_array_equal(cache(mats)[0], features(mats)[0])
    assert cache.cache_info().encoded == 3
    assert cache.cache_info().exact_hits == 2
