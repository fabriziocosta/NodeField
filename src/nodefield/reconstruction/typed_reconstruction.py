"""Domain-neutral typed graph construction and learned-prior re-encoding."""

from __future__ import annotations

import time
import numpy as np
import networkx as nx
from scipy.optimize import Bounds, linear_sum_assignment
from scipy.special import expit
from nodefield.reconstruction.direct_graph_decoder import connected_probability_initialization


def _screen_pairs(i, j, n, edge_cost, degree, e, weight):
    """Remove pairs provably unable to improve a connected incumbent.

    The cheapest e-1 other edges plus a candidate's cost lower-bounds
    every solution using that pair, even before enforcing connectivity.
    The node-degree penalty is at least weight * |2e - sum(target degrees)|.
    This is objective-bound screening, not a fixed k-nearest-edge heuristic.
    """
    scores = np.zeros((n,n))
    scores[i,j] = scores[j,i] = expit(-edge_cost)
    incumbent = connected_probability_initialization(scores, int(e))
    chosen = incumbent[i,j] > 0
    residual = incumbent.sum(1)-degree
    upper = edge_cost[chosen].sum() + weight * np.abs(residual).sum()
    def bound(cost, constant):
        order = np.sort(cost)
        return np.maximum(order[:e].sum(), order[:e-1].sum()+cost) + constant
    lower = bound(edge_cost, weight * abs(2*e-degree.sum()))
    # A subgradient of the degree penalty at the incumbent is a valid
    # supporting hyperplane: w*|d-target| >= price*(d-target).
    # The resulting edge costs give a stronger bound when the decoder is
    # confident about a topology, even for much larger graph sizes.
    price = weight * np.sign(residual)
    lower = np.maximum(lower, bound(edge_cost+price[i]+price[j], -price@degree))
    tolerance = 1e-9 * (1 + abs(upper) + np.abs(edge_cost).sum())
    return (lower <= upper+tolerance) | chosen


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
    edge_screening=True,
    strategy="milp",
    typed_odds=None,
):
    """Connected fixed-count typed graph selected from learned probabilities."""
    if strategy not in ("milp", "greedy"):
        raise ValueError("Choose milp or greedy decoder")
    if strategy == "greedy" and pair_counts is not None:
        raise ValueError("Greedy decoder cannot enforce pair counts")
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
    odds = np.log(np.maximum(p[np.arange(m), best] if (typed if typed_odds is None else typed_odds) else edge_p, 1e-8)) - np.log(
        np.maximum(p[:, 0], 1e-8)
    )
    if not typed:
        best = np.ones_like(best)
    if strategy == "greedy":
        matrix = np.zeros((n,n))
        matrix[i,j] = matrix[j,i] = edge_p
        a = connected_probability_initialization(matrix, int(e)).astype(np.int8)
        a[i,j] *= best.astype(np.int8)
        a[j,i] = a[i,j]
        return a, dict(milp_calls=0, fallback=False, decoder_strategy="greedy",
                       full_pairs=m, candidate_pairs=m)
    # Keep full pair arrays for the connected fallback. On small graphs the
    # screening overhead rarely pays off. Exact typed pair inventories use
    # the unrestricted model because the simple incumbent ignores them.
    full_i, full_j, full_best = i, j, best
    full_pairs = m
    if edge_screening and n >= 32 and pair_counts is None and degree_weight >= 0:
        keep = _screen_pairs(i,j,n,-odds,degree,int(e),degree_weight)
        i,j,best,odds = i[keep],j[keep],best[keep],odds[keep]
        m = len(i)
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
    diagnostics = dict(milp_calls=calls, full_pairs=full_pairs, candidate_pairs=m)
    if result.adjacency is not None:
        return result.adjacency, dict(diagnostics, fallback=False)
    # Generic edge-only connected initialization, not a grammar construction.
    matrix = np.zeros((n, n))
    matrix[full_i, full_j] = matrix[full_j, full_i] = edge_p
    a = connected_probability_initialization(matrix, int(e)).astype(np.int8)
    a[full_i, full_j] *= full_best.astype(np.int8)
    a[full_j, full_i] = a[full_i, full_j]
    return a, dict(diagnostics, fallback=True)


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
    strategy: str = "milp"
    degree_weight: float = 0.5
    edge_screening: bool = True
    typed_odds: bool = True

    def __post_init__(self):
        if self.strategy not in ("milp", "greedy"):
            raise ValueError("Choose milp or greedy decoder")
        if not np.isfinite(self.degree_weight) or self.degree_weight < 0:
            raise ValueError("degree_weight must be finite and nonnegative")
        if not isinstance(self.edge_screening, bool) or not isinstance(self.typed_odds, bool):
            raise ValueError("Decoder switches must be Boolean")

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
            time_limit=self.time_limit, degree_weight=self.degree_weight,
            edge_screening=self.edge_screening, strategy=self.strategy,
            typed_odds=self.typed_odds,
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
