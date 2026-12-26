"""Domain-neutral typed graph construction and learned-prior re-encoding."""

from __future__ import annotations

import time
import numpy as np
import networkx as nx
from scipy.optimize import Bounds, linear_sum_assignment
from nodefield.reconstruction.direct_graph_decoder import connected_probability_initialization


def solve_generic(
    prob,
    degree,
    e,
    time_limit=2.0,
    degree_weight=0.5,
    typed=True,
    *,
    pair_groups=None,
    pair_counts=None,
):
    """Connected fixed-count typed graph selected from learned probabilities."""
    prob = np.asarray(prob, float)
    n = len(prob)
    i, j = np.triu_indices(n, 1)
    m = len(i)
    if (
        prob.ndim != 3
        or prob.shape[:2] != (n, n)
        or prob.shape[-1] < 2
        or not np.isfinite(prob).all()
    ):
        raise ValueError("Expected finite dense typed probabilities (N, N, edge types + 1)")
    if n == 1 and e == 0:
        return np.zeros((1, 1), np.int8), dict(milp_calls=0, fallback=False)
    if n < 2 or not n - 1 <= e <= m or int(e) != e:
        raise ValueError("Requested edge count is incompatible with a simple connected graph")
    p = 0.5 * (prob[i, j] + prob[j, i])
    best = 1 + p[:, 1:].argmax(1)
    edge_p = 1 - p[:, 0]
    degree = np.clip(np.asarray(degree, float), 1, n - 1)
    # Learned existence and most likely label both contribute to cost.
    odds = np.log(np.maximum(p[np.arange(m), best] if typed else edge_p, 1e-8)) - np.log(
        np.maximum(p[:, 0], 1e-8)
    )
    if not typed:
        best = np.ones_like(best)
    cost = np.r_[-odds, np.full(n, degree_weight)]
    rows = []

    def add(idx, val, lo, hi):
        rows.append((np.asarray(idx, int), np.asarray(val, float), lo, hi))

    for v in range(n):
        near = np.flatnonzero((i == v) | (j == v))
        add(near, np.ones(len(near)), 1, np.inf)
        add(np.r_[near, m + v], np.r_[np.ones(len(near)), -1.0], -np.inf, degree[v])
        add(np.r_[near, m + v], np.r_[np.ones(len(near)), 1.0], degree[v], np.inf)
    add(np.arange(m), np.ones(m), e, e)
    if pair_counts is not None:
        groups = np.asarray(pair_groups, int)
        if groups.shape != (n,):
            raise ValueError("Pair inventory requires a group per vertex")
        left = np.minimum(groups[i], groups[j])
        right = np.maximum(groups[i], groups[j])
        if sum(pair_counts.values()) != e:
            raise ValueError("Pair inventory must sum to requested edge count")
        for (u, v), count in pair_counts.items():
            ix = np.flatnonzero((left == u) & (right == v))
            add(ix, np.ones(len(ix)), count, count)
    from nodefield.reconstruction.connected_milp import solve_connected_milp

    result = solve_connected_milp(
        i=i,
        j=j,
        n=n,
        variables=np.arange(m)[:, None],
        edge_values=best[:, None],
        cost=cost,
        bounds=Bounds(np.zeros(m + n), np.r_[np.ones(m), np.full(n, n)]),
        integrality=np.r_[np.ones(m), np.zeros(n)],
        rows=rows,
        deadline=time.perf_counter() + time_limit,
        max_iterations=12,
        relative_gap=0.01,
        validity=lambda a: np.count_nonzero(a[i, j]) == e,
    )
    calls = result.calls
    if result.adjacency is not None:
        return result.adjacency, dict(milp_calls=calls, fallback=False)
    # Generic edge-only connected initialization, not a grammar construction.
    matrix = np.zeros((n, n))
    matrix[i, j] = matrix[j, i] = edge_p
    a = connected_probability_initialization(matrix, int(e)).astype(np.int8)
    a[i, j] *= best.astype(np.int8)
    a[j, i] = a[i, j]
    return a, dict(milp_calls=calls, fallback=True)


def graph_from_typed(a, labels, edge_labeler=None):
    g = nx.Graph()
    g.add_nodes_from((i, {"label": int(x)}) for i, x in enumerate(labels))
    g.add_edges_from(
        (
            int(u),
            int(v),
            {
                "label": int(edge_labeler(u, v, labels, a))
                if edge_labeler is not None
                else int(a[u, v] - 1)
            },
        )
        for u, v in zip(*np.where(np.triu(a, 1) > 0))
    )
    return g






from dataclasses import dataclass
from nodefield.contracts import NodeProposal, GraphCandidate


@dataclass(frozen=True)
class GenericTypedDecoder:
    time_limit: float = 2.0
    enforce_node_inventory: bool = False
    enforce_edge_inventory: bool = True
    node_labels: tuple | None = None
    edge_labels: tuple | None = None
    @staticmethod
    def _assign_types(prob, counts):
        """MAP assignment of types under an optional exact count inventory."""
        prob = np.asarray(prob, dtype=float)
        counts = np.asarray(counts, dtype=int)
        if counts.shape != (prob.shape[-1],) or np.any(counts < 0) or counts.sum() != len(prob):
            raise ValueError("Category inventory does not match proposal probabilities")
        slots = np.repeat(np.arange(len(counts)), counts)
        i, j = linear_sum_assignment(-np.log(np.maximum(prob[:, slots], 1e-12)))
        result = np.empty(len(prob), dtype=int)
        result[i] = slots[j]
        return result

    def decode_raw(self, proposal: NodeProposal):
        """Unrestricted connected typed construction in either domain."""
        labels = proposal.node_probabilities.argmax(-1)
        if self.enforce_node_inventory:
            labels = self._assign_types(proposal.node_probabilities, proposal.inventory)
        a, diag = solve_generic(
            proposal.edge_probabilities,
            proposal.degrees,
            proposal.edge_count,
            time_limit=self.time_limit,
        )
        edge_inventory = getattr(proposal, "edge_inventory", None)
        if self.enforce_edge_inventory and edge_inventory is not None:
            # The generic topology has no chemistry-specific restrictions on
            # edge labels. Allocate them on the chosen connected edge set.
            u, v = np.where(np.triu(a, 1) > 0)
            prob = .5 * (proposal.edge_probabilities[u, v, 1:] +
                         proposal.edge_probabilities[v, u, 1:])
            assigned = self._assign_types(prob, edge_inventory) + 1
            a[u, v] = a[v, u] = assigned
        graph = graph_from_typed(a, labels)
        node_labels = getattr(self, "node_labels", None)
        edge_labels = getattr(self, "edge_labels", None)
        if node_labels is not None:
            nx.set_node_attributes(graph, {i: node_labels[int(t)] for i, t in enumerate(labels)}, "label")
        if edge_labels is not None:
            for _, _, data in graph.edges(data=True):
                data["label"] = edge_labels[data["label"]]
        return GraphCandidate(graph, proposal, diag)

    def __call__(self, proposal: NodeProposal):
        return self.decode_raw(proposal)
