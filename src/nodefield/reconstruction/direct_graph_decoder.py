"""Direct probability-based adjacency decoding helpers."""

from collections.abc import Sequence

import numpy as np












def connected_probability_initialization(
    edge_probabilities,
    target_edge_count,
    *,
    required_pairs=None,
    forbidden_pairs=None,
):
    """Construct a connected binary graph with a hard edge count.

    Args:
        edge_probabilities: Finite N-by-N values in [0,1]. The two entries
            for each undirected pair are averaged.
        target_edge_count: Exact count of undirected edges.
        required_pairs: Optional symmetric boolean N-by-N mask identifying
            required edges, e.g. an already supplied substructure.
        forbidden_pairs: Optional symmetric boolean N-by-N mask identifying
            excluded edges.

    Returns:
        A symmetric int8 N-by-N adjacency matrix with no loops. A maximum
        spanning forest connects the components of the required edges,
        followed by the highest-probability remaining optional edges. Both
        connectivity and the exact edge count are guaranteed when feasible;
        infeasible requests raise ValueError. Tie-breaking is deterministic.

    For edge-only additive weights (probability or log-odds, which give
    the same ordering), this greedy construction is optimal subject to
    connectivity, count and pair masks. Contract required components. A
    maximum spanning tree of the remaining allowed graph can be exchanged
    into any connected fixed-size solution without decreasing its weight
    by the spanning-tree cut property. The remaining edges can therefore
    be chosen greedily.

    This is a fast edge-probability-only initializer for the re-encoder, not
    a degree-constrained or chemical decoder. In particular, do not treat
    required edge counts and connectivity alone as chemistry validity.
    The ordinary direct and ILP decoding paths are unchanged.
    """
    p = np.asarray(edge_probabilities, dtype=float)
    if (
        p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] < 1
        or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
    ):
        raise ValueError("Expected a finite square probability matrix in [0,1].")
    n = len(p)
    if (
        isinstance(target_edge_count, bool)
        or not isinstance(target_edge_count, (int, np.integer))
        or target_edge_count < n - 1
        or target_edge_count > n * (n - 1) // 2
    ):
        raise ValueError("Edge count is infeasible for a connected simple graph.")
    count = int(target_edge_count)

    def mask(value, name):
        if value is None:
            return np.zeros((n, n), dtype=bool)
        a = np.asarray(value)
        if (
            a.dtype != bool or a.shape != p.shape
            or not np.array_equal(a, a.T) or np.diag(a).any()
        ):
            raise ValueError(f"{name} must be a symmetric boolean mask without loops.")
        return a

    required = mask(required_pairs, "required_pairs")
    forbidden = mask(forbidden_pairs, "forbidden_pairs")
    if (required & forbidden).any():
        raise ValueError("A pair cannot be both required and forbidden.")
    ii, jj = np.triu_indices(n, 1)
    mand = required[ii, jj]
    allowed = ~forbidden[ii, jj]
    if int(mand.sum()) > count or int(allowed.sum()) < count:
        raise ValueError("Edge count is infeasible given required and forbidden pairs.")
    parent = np.arange(n)
    sizes = np.ones(n, dtype=int)
    components = n

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def unite(u, v):
        nonlocal components
        u, v = root(u), root(v)
        if u == v:
            return False
        if sizes[u] < sizes[v]:
            u, v = v, u
        parent[v] = u
        sizes[u] += sizes[v]
        components -= 1
        return True

    selected = mand.copy()
    for k in np.flatnonzero(mand):
        unite(ii[k], jj[k])
    edge_count = int(selected.sum())
    if edge_count + components - 1 > count:
        raise ValueError("Not enough edges to connect all required components.")

    # Upper-triangle order is a deterministic tie-break across equal scores.
    scores = (p[ii, jj] + p[jj, ii]) / 2.
    order = np.argsort(-scores, kind="stable")
    order = order[allowed[order] & ~mand[order]]
    for k in order:
        if components == 1:
            break
        if unite(ii[k], jj[k]):
            selected[k] = True
            edge_count += 1
    if components != 1:
        raise ValueError("Allowed pairs cannot form a connected graph.")
    if edge_count < count:
        extras = order[~selected[order]][:count - edge_count]
        selected[extras] = True
        edge_count += len(extras)
    if edge_count != count:
        raise ValueError("Cannot achieve the requested edge count.")
    a = np.zeros((n, n), dtype=np.int8)
    a[ii[selected], jj[selected]] = a[jj[selected], ii[selected]] = 1
    return a
