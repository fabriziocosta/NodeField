import networkx as nx
import numpy as np
import pytest

from conditional_node_field_graph_generator.extensions.demo.reencoding_nsppk_experiment import (
    condition_batch, graph_atlas, graph_id_function, split_catalogue, triangles,
)


def test_atlas_identity_split_and_conditioning_requests():
    pool = graph_atlas()
    assert len(pool) == 339
    train, held = split_catalogue(pool, 31)
    assert not set(train) & set(held)
    assert set(train) | set(held) == set(pool)
    assert (train, held) == split_catalogue(pool, 31)
    strata = lambda ids: {(pool[k].number_of_edges(), triangles(pool[k])) for k in ids}
    assert strata(train) == strata(held) == strata(pool)
    cond = condition_batch([9] * 5, range(5))
    assert cond.graph_embeddings.shape == (5, 1)
    assert cond.node_counts.tolist() == [7] * 5
    assert cond.edge_counts.tolist() == [9] * 5
    assert cond.graph_embeddings[:, 0].tolist() == list(range(5))


def test_atlas_lookup_exact_despite_vertex_relabeling():
    pool = graph_atlas()
    identify = graph_id_function(pool)
    rng = np.random.default_rng(4)
    for key in rng.choice(list(pool), 24, replace=False):
        p = rng.permutation(7)
        g = nx.relabel_nodes(pool[key], dict(enumerate(p)), copy=True)
        assert identify(g) == key


def test_actual_nsppk_cache_small_replay():
    pytest.importorskip("nsppk")
    from conditional_node_field_graph_generator.extensions.demo.reencoding_cache_experiment import benchmark
    rows = benchmark(seed=31, n=7, n_shapes=3, repetitions=3, timing_repeats=1)
    repeated, unique = rows
    assert repeated["requested"] == 9 and repeated["encoded"] == 3
    assert unique["requested"] == unique["encoded"] == 9
    assert max(r["max_absolute_difference"] for r in rows) <= 1e-10


def test_bounded_stress_beyond_legacy_limit():
    from conditional_node_field_graph_generator.extensions.demo.reencoding_large_stress import stress
    row = stress(7, 70, evaluations=16)
    assert row["nodes"] == 70 and row["evaluated"] <= 16
    assert row["final_loss"] <= row["initial_loss"]


@pytest.mark.parametrize("n", [97, 129, 257])
def test_large_packed_connectivity_matches_networkx(n):
    from conditional_node_field_graph_generator.reencoding import _connected
    rng = np.random.default_rng(8)
    graph = nx.from_prufer_sequence(rng.integers(0, n, n - 2))
    a = nx.to_numpy_array(graph, dtype=int, weight=None)
    i, j = np.where(np.triu(a, 1))
    a[i, j] = a[j, i] = rng.integers(1, 6, size=len(i))
    assert _connected(a)
    for _ in range(4):
        u, v = int(rng.integers(n)), int(rng.integers(n))
        if u != v:
            a[u, v] = a[v, u] = 0 if a[u, v] else 2
        assert _connected(a) == nx.is_connected(nx.from_numpy_array(a))
    a[-1, :] = a[:, -1] = 0
    assert not _connected(a)
