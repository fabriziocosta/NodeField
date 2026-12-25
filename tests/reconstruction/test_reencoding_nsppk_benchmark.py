import networkx as nx
import numpy as np
import pytest


def test_bounded_stress_beyond_legacy_limit():
    from nodefield.experiments.shared.reencoding_large_stress import stress
    row = stress(7, 70, evaluations=16)
    assert row["nodes"] == 70 and row["evaluated"] <= 16
    assert row["final_loss"] <= row["initial_loss"]


@pytest.mark.parametrize("n", [97, 129, 257])
def test_large_packed_connectivity_matches_networkx(n):
    from nodefield.reconstruction.reencoding import _connected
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
