"""Bounded diagnostic-guided search on actual graphs.

A frozen support estimator supplies both scalar violations and node-local
credit assignment. All accepted training outcomes pass Boolean feasibility.
No gradients or changes to the estimator are required.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Integral

import numpy as np

from nodefield.optimization.types import OptimizationSettings


@dataclass(frozen=True)
class FeasibilityGuidance:
    """Soft feasibility during search, hard feasibility for learning.

    gate: Boolean-only expansion (one infeasible starting parent is allowed).
    count: rank all hard-valid candidates by fidelity plus normalized violations.
    local: same ranking and evaluation budget; prioritize edits at violating nodes.
    support: prioritize normalized support deficits, not just violation counts.
    """
    mode: str = "local"
    weight: float = 0.5
    max_fidelity_degradation: float = 0.025
    lookahead: int = 12
    random_fraction: float = 0.25
    parents: int = 3
    edge_moves: tuple[str, ...] | None = None

    def __post_init__(self):
        from nodefield.reconstruction.neighborhood import validate_edge_moves
        if self.edge_moves is not None:
            object.__setattr__(self, "edge_moves", validate_edge_moves(self.edge_moves))
        if self.mode not in ("gate", "count", "local", "support"):
            raise ValueError("Feasibility guidance mode must be gate, count, local or support")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Feasibility weight must be finite and positive")
        if not math.isfinite(self.max_fidelity_degradation) or self.max_fidelity_degradation < 0:
            raise ValueError("Maximum fidelity degradation must be finite and nonnegative")
        if not math.isfinite(self.random_fraction) or not 0 <= self.random_fraction <= 1:
            raise ValueError("Random fraction must lie in [0, 1]")
        for name in ("lookahead", "parents"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class _Observation:
    key: object
    candidate: object
    fidelity: float
    violations: float
    node_errors: np.ndarray
    cost: float
    stream: object = None
    searches: int = 0


def _cost(fidelity, violations, size, guidance):
    return float(fidelity + guidance.weight * violations / max(1, size))


def assess_candidates(model, q, candidates, guidance, fidelity, *, use_feasibility=True):
    """Evaluate actual graphs; return their original graph-order node errors."""
    if use_feasibility:
        estimator = model.ensure_feasibility()
        graphs = [c.graph for c in candidates]
        local = (estimator.node_support_deficits(graphs, normalize=True) if guidance.mode == "support"
                 else estimator.node_violations(graphs))
    else:
        local = [np.zeros(len(c.graph)) for c in candidates]
    errors = np.asarray(fidelity(candidates), dtype=float)
    if errors.shape != (len(candidates),) or not np.isfinite(errors).all():
        raise ValueError("Fidelity must return finite errors for every actual candidate")
    if len(local) != len(candidates):
        raise ValueError("Feasibility diagnostics must align to candidates")
    result = []
    for candidate, error, rows in zip(candidates, errors, local):
        rows = np.asarray(rows, dtype=float)
        if rows.ndim == 1:
            rows = rows[:, None]
        if rows.ndim != 2 or len(rows) != len(candidate.graph) or not np.isfinite(rows).all() or np.any(rows < 0):
            raise ValueError("Expected nonnegative per-node feasibility diagnostics")
        v = float(rows.sum())
        result.append((float(error), v, rows.sum(1), _cost(error, v, len(candidate.graph), guidance)))
    return result


class _PrioritizedStates:
    """Prefer edits touching high-violation nodes within a bounded lookahead.

    The underlying typed neighborhood is exhaustive and persistent. Random
    exploration remains possible and no candidate is scored by this heuristic.
    """

    def __init__(self, stream, errors, guidance, rng):
        self.stream = stream
        self.errors = np.asarray(errors, float)
        self.guidance, self.rng = guidance, rng
        self.buffer = []
        self.exhausted = False

    def _priority(self, state):
        labels, adjacency = state
        # Experimental teacher holds node and edge counts and node identities fixed.
        if labels.shape != self.stream.labels.shape or adjacency.shape != self.stream.adjacency.shape:
            return 0.
        changed = (labels != self.stream.labels) | np.any(adjacency != self.stream.adjacency, axis=1)
        return float(np.sum(self.errors[changed])) / max(1., float(changed.sum()) ** .5)

    def next_state(self):
        focused = (self.guidance.mode in ("local", "support") and self.errors.any()
                   and hasattr(self.stream, "labels") and hasattr(self.stream, "adjacency"))
        width = self.guidance.lookahead if focused else 1
        while len(self.buffer) < width:
            value = self.stream.next_state()
            if value is None:
                break
            self.buffer.append(value)
        if not self.buffer:
            self.exhausted = True
            return None
        if not focused or self.rng.random() < self.guidance.random_fraction:
            return self.buffer.pop(0)
        index = int(np.argmax([self._priority(s) for s in self.buffer]))
        return self.buffer.pop(index)


def guided_graph_search(model, q, candidates, *, guidance, budget, seed, fidelity,
                        candidate_filter=None, batch_size=8, stop_on_feasible=False,
                        search_space=None, improve_only=False, use_feasibility=True):
    """Compare gate/count/local policies under the same scored-candidate budget.

    Candidates are ordered with the first decoded draw as the baseline.
    All scored graphs are hard-valid and unique under the domain identity.
    Return the baseline, selected final, additional scored count, attempts.
    A selected infeasible endpoint is diagnostic only, never teaching data.
    With improve_only, only strictly improving, Boolean-feasible children
    enter the archive; all evaluated alternatives consume the same budget.
    """
    if not candidates:
        raise ValueError("At least one decoded starting graph is required")
    rng = np.random.default_rng(seed)
    start = candidates[0]
    proposal = start.proposal
    opt = OptimizationSettings(strategy="local", variable_nodes=False,
                               variable_edges=False, min_nodes=proposal.node_count,
                               max_nodes=proposal.node_count, edge_moves=guidance.edge_moves)
    from nodefield.optimization.spaces import LabelledGraphSpace
    factory = getattr(model.domain_adapter, "optimization_space", None)
    seeds = [c.graph for c in candidates]
    decoder = getattr(model, "decoder", None)
    node_labels = getattr(decoder, "node_labels", None)
    edge_labels = getattr(decoder, "edge_labels", None)
    if search_space is not None:
        space = search_space
    elif node_labels is not None or edge_labels is not None:
        # The unrestricted decoder's vocabulary is sufficient for repair;
        # do not invoke domain validity or canonical chemistry in search.
        space = LabelledGraphSpace(model, seeds, opt, node_labels=node_labels, edge_labels=edge_labels)
    else:
        space = factory(model, seeds, opt) if callable(factory) else LabelledGraphSpace(model, seeds, opt)
    seen, archive = set(), []
    estimator = model.ensure_feasibility() if use_feasibility else None
    def feasible_graph(graph):
        return estimator is None or estimator.predict([graph])[0]
    # Learned support is soft during exploration. Any separately supplied
    # Boolean domain filter retains its hard-screening role.
    hard_filter = (candidate_filter if getattr(candidate_filter, "__self__", None) is not estimator
                   else None)

    def add(candidates, keys, parent_errors=None):
        rows = assess_candidates(model, q, candidates, guidance, fidelity, use_feasibility=use_feasibility)
        for i, (c, key, (f, v, errors, cost)) in enumerate(zip(candidates, keys, rows)):
            if improve_only and parent_errors is not None and (
                    f >= parent_errors[i] or v != 0 or not feasible_graph(c.graph)):
                continue
            archive.append(_Observation(key, c, f, v, errors, cost))

    starts, keys = [], []
    for i, candidate in enumerate(candidates):
        prepared = space.prepare(candidate.graph)
        if prepared is None:
            if i == 0:
                raise ValueError("First decoded graph did not pass the domain's hard constraints")
            continue
        key, graph = prepared
        if i and hard_filter is not None and not model._accepted([replace(candidate, graph=graph)], hard_filter)[0]:
            continue
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        starts.append(replace(candidate, graph=graph))
    if not starts:
        raise ValueError("No hard-valid initial graph for feasibility search")
    add(starts, keys)
    keys0 = set(keys)
    initial = archive[0]
    attempts, scored = 0, 0
    while scored < budget and attempts < max(120, 30 * budget):
        eligible = [r for r in archive if r.stream is None or not r.stream.exhausted]
        if guidance.mode == "gate":
            # Binary-only filtering: no infeasible stepping stones. If all
            # initial draws fail, permit edits of the best initial draw.
            feasible = [r for r in eligible if r.violations == 0]
            eligible = feasible or [r for r in eligible if r.key in keys0]
        if improve_only:
            eligible = [r for r in eligible if r.key in keys0 or r.fidelity < initial.fidelity]
        if not eligible:
            break
        parents = sorted(eligible, key=lambda r: (
            (r.fidelity if guidance.mode == "gate" else r.cost)
            + 0.0125 * np.log1p(r.searches / 4)))[:guidance.parents]
        pending, keys, parent_errors = [], [], []
        cap = min(batch_size, budget-scored)
        while parents and len(pending) < cap and attempts < max(120, 30 * budget):
            active = []
            for r in parents:
                if len(pending) >= cap:
                    break
                if r.stream is None:
                    r.stream = _PrioritizedStates(space.neighborhood(r.candidate.graph, rng),
                                                  r.node_errors, guidance, rng)
                state = r.stream.next_state()
                if state is None:
                    continue
                active.append(r)
                r.searches += 1
                attempts += 1
                checked = space.accept_local(r.stream.stream, state)
                if checked is None:
                    continue
                key, graph = checked
                if key in seen:
                    continue
                seen.add(key)
                candidate = model._validate_candidate(replace(start, graph=graph), proposal)
                if hard_filter is not None and not model._accepted([candidate], hard_filter)[0]:
                    continue
                keys.append(key)
                pending.append(candidate)
                parent_errors.append(r.fidelity)
            parents = active
        if not pending:
            break
        add(pending, keys, parent_errors)
        scored += len(pending)
        if stop_on_feasible and any(
                r.violations == 0
                and r.fidelity <= initial.fidelity + guidance.max_fidelity_degradation
                and feasible_graph(r.candidate.graph)
                and model._accepted([r.candidate], candidate_filter)[0]
                for r in archive[-len(pending):]):
            break

    # Never select a graph that substantially sacrifices the requested condition
    # to reduce violations. The hard Boolean check is repeated independently.
    ceiling = initial.fidelity + guidance.max_fidelity_degradation
    feasible = sorted((r for r in archive if r.violations == 0 and r.fidelity <= ceiling),
                      key=lambda r: r.fidelity)
    selected = None
    for r in feasible:
        if (feasible_graph(r.candidate.graph)
                and model._accepted([r.candidate], candidate_filter)[0]):
            selected = r
            break
    if selected is None:
        selected = min(archive, key=lambda r: r.cost)
        accepted = False
    else:
        accepted = True
    return initial, selected, accepted, len(archive), scored, attempts
