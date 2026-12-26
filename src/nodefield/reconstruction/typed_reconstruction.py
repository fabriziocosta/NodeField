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


class CriticRankedMoves:
    """Generic move oversampling + learned condition ranking, no grammar."""

    def __init__(
        self,
        critic,
        labels,
        q,
        factor=4,
        exploration=0.25,
        prob=None,
        degree=None,
        prior_weight=0.0,
        critic_weight=1.0,
    ):
        from nodefield.reconstruction.reencoding import RewireMoves

        self.critic = critic
        self.labels = labels
        self.q = q
        self.factor = factor
        self.exploration = exploration
        self.base = RewireMoves(
            relabel_values=range(1, prob.shape[-1]) if prob is not None else [1, 2, 3]
        )
        self.scored = 0
        self.generated = 0
        self.prob = prob
        self.degree = degree
        self.prior_weight = prior_weight
        self.critic_weight = critic_weight

    def __call__(self, a, ctx):
        from nodefield.reconstruction.reencoding import MoveContext, _connected
        import math

        wider = MoveContext(ctx.node_errors, ctx.rng, ctx.limit * self.factor, ctx.edge_probability)
        moves = []
        candidate = []
        seen = set()
        for move in self.base(a, wider):
            self.generated += 1
            b = move._apply_known(a)
            key = b.tobytes()
            if key in seen:
                continue
            seen.add(key)
            if not _connected(b):
                continue
            moves.append(move)
            candidate.append(b)
        if not moves:
            return
        batch = np.asarray(candidate)
        self.scored += len(batch)
        pred = (
            np.asarray(self.critic.predict(self.labels, batch > 0, self.q, edge_types=batch), float)
            * self.critic_weight
        )
        if self.prior_weight and self.prob is not None:
            i, j = np.triu_indices(len(a), 1)
            e = max(1, np.count_nonzero(a[i, j]))
            p = np.clip(0.5 * (self.prob[i, j] + self.prob[j, i]), 1e-8, 1.0)
            labels = batch[:, i, j].astype(int)
            nll = -np.log(p[np.arange(len(i))[None, :], labels]).sum(1) / e
            degree = np.clip(np.asarray(self.degree, float), 1, len(a) - 1)
            deg = 0.5 * np.abs((batch > 0).sum(-1) - degree[None]).sum(1) / e
            pred += self.prior_weight * (nll + deg)
        random = ctx.rng.permutation(len(moves))
        ranked = random[np.argsort(np.asarray(pred)[random], kind="stable")]
        used = set()
        uniform = iter(random.tolist())
        good = iter(ranked.tolist())
        for i in range(min(ctx.limit, len(moves))):
            explore = math.floor((i + 1) * self.exploration) > math.floor(i * self.exploration)
            stream = uniform if explore else good
            k = next((j for j in stream if j not in used), None)
            if k is None:
                k = next((j for j in (good if explore else uniform) if j not in used), None)
            if k is None:
                break
            used.add(k)
            yield moves[k]


def typed_prior_search(
    a,
    z,
    encode,
    labels,
    prob,
    degree,
    budget,
    seed,
    weight,
    critic_weight=0.0,
    moves=None,
    feedback=None,
    validity=None,
    embedding_weight=1.0,
):
    """Generic learned plausibility regularizer, never the grammar error.

    Add the negative log probability of actual typed edges/nonedges from the
    frozen conditional head plus its soft degree discrepancy. Normalize
    per requested edge. The head's score is defined on the original slots,
    including same-label node reassignment alternatives.
    """
    from nodefield.reconstruction.reencoding import (
        EmbeddingObjective,
        ObjectiveEvaluation,
        ScoredState,
        SearchConfig,
        GraphReencoder,
        GraphConstraints,
        RewireMoves,
    )

    n = len(a)
    i, j = np.triu_indices(n, 1)
    e = max(1, np.count_nonzero(a[i, j]))
    p = np.clip(0.5 * (prob[i, j] + prob[j, i]), 1e-8, 1.0)
    logp = -np.log(p)
    di = np.clip(np.asarray(degree, float), 1, n - 1)

    class LearnedPriorObjective(EmbeddingObjective):
        def evaluate(self, matrices):
            def add_prior(state):
                if state is None:
                    return None
                adj = state.adjacency
                typed = adj[i, j].astype(int)
                prior = float(
                    logp[np.arange(len(i)), typed].sum() / e
                    + 0.5 * np.abs((adj > 0).sum(1) - di).sum() / e
                )
                return ScoredState(
                    adj,
                    state.loss
                    + (embedding_weight - 1.0) * state.components["embedding_mse"]
                    + weight * prior,
                    state.node_errors,
                    dict(state.components, learned_typed_prior=prior),
                )

            return [
                ObjectiveEvaluation(add_prior(x.original), add_prior(x.aligned))
                for x in super().evaluate(matrices)
            ]

    objective = LearnedPriorObjective(
        z,
        encode,
        allow_node_reassignment=True,
        reassignment_groups=labels,
        **(
            feedback.search_kwargs()
            if feedback is not None
            else (
                dict(condition_target=np.zeros(1), condition_weight=critic_weight)
                if critic_weight
                else {}
            )
        ),
    )
    constraints = GraphConstraints(a, preserve_edge_labels=False, validity=validity)
    config = SearchConfig(
        max_evaluations=budget,
        max_iterations=20,
        beam_width=2,
        batch_size=32,
        neighbors_per_state=32,
        seed=seed,
        target_loss=None,
    )
    return GraphReencoder(
        objective,
        moves=moves
        if moves is not None
        else RewireMoves(relabel_values=list(range(1, prob.shape[-1]))),
        config=config,
    ).search(a, constraints=constraints)


from dataclasses import dataclass
from nodefield.pipeline import NodeProposal, GraphCandidate


@dataclass(frozen=True)
class GenericTypedDecoder:
    time_limit: float = 2.0
    enforce_node_inventory: bool = False
    enforce_edge_inventory: bool = True
    node_labels: tuple | None = None
    edge_labels: tuple | None = None
    graph_validator: object = None

    def valid_graph(self, graph):
        """Independent final validation, never a construction constraint."""
        validator = getattr(self, "graph_validator", None)
        return validator is None or bool(validator(graph))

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
        candidate = self.decode_raw(proposal)
        return candidate if self.valid_graph(candidate.graph) else None

    def relabel(self, candidate: GraphCandidate, labels: np.ndarray) -> GraphCandidate:
        """Node labels do not constrain generic connectivity; reuse the solve."""
        graph = candidate.graph.copy()
        vocabulary = getattr(self, "node_labels", None)
        nx.set_node_attributes(graph, {i: int(label) if vocabulary is None else vocabulary[int(label)]
                                       for i, label in enumerate(labels)}, "label")
        if not self.valid_graph(graph):
            return None
        return GraphCandidate(graph, candidate.proposal, candidate.diagnostics)
