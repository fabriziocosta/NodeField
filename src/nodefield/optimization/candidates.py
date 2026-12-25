"""Request-local graph archive, feasibility gate, encoding and oracle evaluation."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .surrogate import OracleSurrogate
from .types import GraphObservation


@dataclass
class Candidate:
    key: object
    graph: nx.Graph
    source: str
    features: np.ndarray | None = None
    condition: np.ndarray | None = None


@dataclass
class Scored:
    candidate: Candidate
    cost: float
    observation: GraphObservation


class CandidatePool:
    """One deduplication and Boolean feasibility gate for every proposal source."""

    def __init__(self, space, gate):
        self.space, self.gate = space, gate
        self.seen = set()
        self.stats = Counter()
        self.gate_seconds = 0.0
        self.gate_checks = 0

    def register(self, prepared, source):
        if prepared is None:
            self.stats["invalid"] += 1
            return None
        key, graph = prepared
        if key in self.seen:
            self.stats["duplicates"] += 1
            return None
        self.seen.add(key)
        return Candidate(key, graph, source)

    def feasible(self, candidates):
        if not candidates or self.gate is None:
            return candidates
        started = time.perf_counter()
        mask = np.asarray(self.gate([c.graph for c in candidates]))
        self.gate_seconds += time.perf_counter() - started
        self.gate_checks += len(candidates)
        if mask.shape != (len(candidates),) or mask.dtype != np.bool_:
            raise ValueError("Candidate filter must return one Boolean per graph")
        self.stats["infeasible"] += int((~mask).sum())
        return [c for c, keep in zip(candidates, mask) if keep]


def _describe(space, candidates):
    if not candidates:
        return 0
    batch = space.describe([c.graph for c in candidates])
    x = np.asarray(batch.features, dtype=float)
    if x.ndim != 2 or len(x) != len(candidates) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Search space must return one finite feature row per graph")
    q = None if batch.conditions is None else np.asarray(batch.conditions, dtype=np.float32)
    if q is not None and (q.ndim != 2 or len(q) != len(candidates) or not np.isfinite(q).all()):
        raise ValueError("Search space must return finite conditioning rows")
    for i, c in enumerate(candidates):
        c.features = x[i].copy()
        c.condition = None if q is None else q[i].copy()
    return len(candidates)


def _choose(reserve, archive, count, global_quota, config, rng):
    """Score only actual graphs; choose a mixture of predicted best and exploration."""
    count = min(count, len(reserve))
    if count == 0:
        return []
    if len(reserve) > count and config.screen_factor > 1 and len(archive) >= 2:
        surrogate = OracleSurrogate(
            config.surrogate_rows, config.surrogate_ridge, config.nonlinear_weight
        )
        surrogate.fit(np.stack([r.candidate.features for r in archive]), [r.cost for r in archive])
        pred = surrogate.predict(np.stack([c.features for c in reserve]))
        order = np.argsort(pred, kind="stable")
    else:
        order = np.arange(len(reserve))
    selected = []
    # Preserve actual global exploration, rather than letting the learned
    # surrogate screen every novel region out before obtaining any evidence.
    for i in order:
        if len(selected) >= min(global_quota, count):
            break
        if reserve[i].source == "global":
            selected.append(int(i))
    already = set(selected)
    remaining = np.array([i for i in order if i not in already], dtype=int)
    need = count - len(selected)
    exploit = max(0, need - int(need * config.exploration_fraction))
    selected.extend(remaining[:exploit].tolist())
    if need > exploit:
        selected.extend(rng.choice(remaining[exploit:], need - exploit, replace=False).tolist())
    return selected


def _score(oracle, candidates, batch_oracle):
    # Protect the archive if an oracle mutates the graph it is given.
    graphs = [c.graph.copy() for c in candidates]
    values = oracle(graphs) if batch_oracle else [oracle(g) for g in graphs]
    values = np.asarray(values, dtype=float)
    if values.shape != (len(graphs),) or not np.isfinite(values).all():
        raise ValueError("Oracle must return one finite scalar per actual graph")
    return values
