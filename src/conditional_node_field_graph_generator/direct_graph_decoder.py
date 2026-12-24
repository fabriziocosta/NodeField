"""Direct probability-based adjacency decoding helpers."""

from collections.abc import Sequence

import numpy as np


def edge_candidates(active_indices: np.ndarray, prob_matrix: np.ndarray):
    candidates = []
    for local_i, i in enumerate(active_indices):
        for j in active_indices[local_i + 1 :]:
            probability = float((prob_matrix[i, j] + prob_matrix[j, i]) / 2.0)
            candidates.append((probability, int(i), int(j)))
    return candidates


def select_top_k(candidates, desired_edge_count: int):
    target = min(max(0, int(desired_edge_count)), len(candidates))
    return sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[:target]


def select_by_threshold(candidates, threshold: float):
    return [edge for edge in candidates if edge[0] >= float(threshold)]


def select_degree_aware(
    candidates,
    active_indices: np.ndarray,
    target_degrees: Sequence[int],
    desired_edge_count: int,
):
    target_edge_count = min(max(0, int(desired_edge_count)), len(candidates))
    if target_edge_count == 0:
        return []

    target_degrees = np.asarray(target_degrees, dtype=int)
    edge_by_key = {}
    candidates_by_node = {int(node): [] for node in active_indices}
    for probability, i, j in candidates:
        i, j = int(i), int(j)
        edge = (float(probability), min(i, j), max(i, j))
        edge_by_key[(edge[1], edge[2])] = edge
        if i in candidates_by_node:
            candidates_by_node[i].append(edge)
        if j in candidates_by_node:
            candidates_by_node[j].append(edge)

    selected_by_key = {}
    positive_target_nodes = {
        int(node)
        for node in active_indices
        if int(node) < target_degrees.shape[0] and target_degrees[int(node)] > 0
    }
    for node in active_indices:
        node = int(node)
        if node >= target_degrees.shape[0]:
            continue
        quota = max(0, int(target_degrees[node]))
        ranked_edges = sorted(
            (
                edge
                for edge in candidates_by_node.get(node, [])
                if (edge[1] if edge[2] == node else edge[2]) in positive_target_nodes
            ),
            key=lambda item: (-item[0], item[1], item[2]),
        )
        for edge in ranked_edges[:quota]:
            selected_by_key[(edge[1], edge[2])] = edge

    selected_edges = list(selected_by_key.values())
    selected_degrees = np.zeros(target_degrees.shape[0], dtype=int)
    for _probability, i, j in selected_edges:
        selected_degrees[i] += 1
        selected_degrees[j] += 1

    while len(selected_edges) > target_edge_count:
        def removal_key(edge_idx):
            probability, i, j = selected_edges[edge_idx]
            current_error = (
                abs(int(selected_degrees[i]) - int(target_degrees[i]))
                + abs(int(selected_degrees[j]) - int(target_degrees[j]))
            )
            removed_error = (
                abs(int(selected_degrees[i]) - 1 - int(target_degrees[i]))
                + abs(int(selected_degrees[j]) - 1 - int(target_degrees[j]))
            )
            return (
                removed_error - current_error,
                probability,
                -i,
                -j,
            )

        removable_idx = min(range(len(selected_edges)), key=removal_key)
        _probability, i, j = selected_edges.pop(removable_idx)
        selected_degrees[i] -= 1
        selected_degrees[j] -= 1

    selected_edges.sort(key=lambda item: (-item[0], item[1], item[2]))
    if len(selected_edges) >= target_edge_count:
        return selected_edges

    selected_keys = {(i, j) for _, i, j in selected_edges}
    while len(selected_edges) < target_edge_count:
        remaining_edges = [
            edge
            for key, edge in edge_by_key.items()
            if key not in selected_keys
        ]
        if not remaining_edges:
            break

        def addition_key(edge):
            probability, i, j = edge
            current_error = (
                abs(int(selected_degrees[i]) - int(target_degrees[i]))
                + abs(int(selected_degrees[j]) - int(target_degrees[j]))
            )
            added_error = (
                abs(int(selected_degrees[i]) + 1 - int(target_degrees[i]))
                + abs(int(selected_degrees[j]) + 1 - int(target_degrees[j]))
            )
            return (
                added_error - current_error,
                -probability,
                i,
                j,
            )

        edge = min(remaining_edges, key=addition_key)
        key = (edge[1], edge[2])
        selected_edges.append(edge)
        selected_keys.add(key)
        selected_degrees[edge[1]] += 1
        selected_degrees[edge[2]] += 1
    selected_edges.sort(key=lambda item: (-item[0], item[1], item[2]))
    return selected_edges


def adjacency_from_edges(n_nodes: int, selected_edges) -> np.ndarray:
    adjacency = np.zeros((int(n_nodes), int(n_nodes)), dtype=float)
    for _, i, j in selected_edges:
        adjacency[i, j] = adjacency[j, i] = 1.0
    return adjacency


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
