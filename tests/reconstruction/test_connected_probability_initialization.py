from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from nodefield.reconstruction.direct_graph_decoder import connected_probability_initialization


def test_initializer_exact_connectivity_and_reproducibility():
    rng = np.random.default_rng(53)
    for n in (1, 2, 8, 32, 96):
        p = rng.uniform(size=(n, n))
        for count in (n - 1, min(n * (n - 1) // 2, n + 7)):
            a = connected_probability_initialization(p, count)
            assert np.array_equal(a, a.T)
            assert not np.diag(a).any()
            assert a.sum() == 2 * count
            assert nx.is_connected(nx.from_numpy_array(a))
            np.testing.assert_array_equal(a, connected_probability_initialization(p, count))


def test_initializer_matches_exhaustive_connected_edge_only_optimum():
    rng = np.random.default_rng(7)
    n = 5
    pairs = list(combinations(range(n), 2))
    ii, jj = np.triu_indices(n, 1)
    for i in range(12):
        p = rng.uniform(.05, .95, (n, n))
        score = (p + p.T) / 2.
        logit = np.log(score / (1 - score))
        req, forbid = np.zeros((n, n), dtype=bool), np.zeros((n, n), dtype=bool)
        if i % 2:
            req[0, 1] = req[1, 0] = True
            forbid[3, 4] = forbid[4, 3] = True
        count = 4 + i % 3
        best = -np.inf
        for edges in combinations(pairs, count):
            candidate = nx.Graph()
            candidate.add_nodes_from(range(n))
            candidate.add_edges_from(edges)
            a = nx.to_numpy_array(candidate, dtype=bool)
            if not nx.is_connected(candidate) or not a[req].all() or a[forbid].any():
                continue
            best = max(best, float(logit[ii, jj] @ a[ii, jj]))
        got = connected_probability_initialization(p, count, required_pairs=req, forbidden_pairs=forbid)
        assert np.all(got[req]) and not np.any(got[forbid])
        assert logit[ii, jj] @ got[ii, jj] == pytest.approx(best)


def test_initializer_invalid_requests():
    p = np.full((5, 5), .5)
    with pytest.raises(ValueError, match="Edge count"):
        connected_probability_initialization(p, 3)
    with pytest.raises(ValueError, match="probability matrix"):
        connected_probability_initialization(p * 3, 4)
    required = np.zeros((5, 5), dtype=bool)
    required[0, 1] = required[1, 0] = True
    with pytest.raises(ValueError, match="both required"):
        connected_probability_initialization(p, 4, required_pairs=required, forbidden_pairs=required)
    disallowed = np.zeros((5, 5), dtype=bool)
    disallowed[4, :4] = disallowed[:4, 4] = True
    with pytest.raises(ValueError, match="connected"):
        connected_probability_initialization(p, 4, forbidden_pairs=disallowed)
    required[:3, :3] = True
    np.fill_diagonal(required, False)
    with pytest.raises(ValueError, match="Not enough"):
        connected_probability_initialization(p, 4, required_pairs=required)
    with pytest.raises(ValueError, match="boolean mask"):
        connected_probability_initialization(p, 4, required_pairs=required.astype(int))
