"""Small public contracts for bounded, scalar-oracle graph optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Hashable, Protocol, Sequence

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class OptimizationSettings:
    """Advanced search policy; the ordinary API needs only seeds and an oracle.

    Adaptive search primarily refines real graphs. Periodically it generates
    from interpolated conditions, increasing that allocation on stagnation.
    Screening only ranks proposals; every reported score is an oracle score.
    """

    strategy: str = "adaptive"
    screen_factor: int = 3
    surrogate: str = "generic"
    adaptive_screening: bool = True
    exploration_fraction: float = 0.25
    exploration_weight: float = 1.0
    inventory_diversity: float = 0.5
    parents: int = 3
    global_interval: int = 8
    global_fraction: float = 0.167
    stagnation_rounds: int = 4
    attempts_per_query: int = 10
    surrogate_rows: int = 192
    surrogate_ridge: float = 0.005
    nonlinear_weight: float = 0.2
    filter_seeds: bool = True
    variable_nodes: bool = True
    variable_edges: bool = True
    min_nodes: int | None = None
    max_nodes: int | None = None
    node_move_fraction: float = 0.35
    edge_moves: tuple[str, ...] | None = None

    def __post_init__(self):
        for name in ("filter_seeds", "variable_nodes", "variable_edges", "adaptive_screening"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"{name} must be Boolean")
        from nodefield.reconstruction.neighborhood import validate_edge_moves
        if self.edge_moves is not None:
            object.__setattr__(self, "edge_moves", validate_edge_moves(self.edge_moves, variable_edges=self.variable_edges))
        if self.surrogate not in ("generic", "cosine_distance", "cosine_similarity"):
            raise ValueError("Select generic, cosine_distance or cosine_similarity surrogate")
        if self.strategy not in ("adaptive", "local", "global"):
            raise ValueError("strategy must be adaptive, local or global")
        for name in (
            "screen_factor",
            "parents",
            "global_interval",
            "stagnation_rounds",
            "attempts_per_query",
            "surrogate_rows",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "exploration_fraction",
            "global_fraction",
            "node_move_fraction",
            "nonlinear_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one")
        for name in ("exploration_weight", "inventory_diversity", "surrogate_ridge"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.surrogate_ridge == 0:
            raise ValueError("surrogate_ridge must be positive")
        for name in ("min_nodes", "max_nodes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None")
        if (
            self.min_nodes is not None
            and self.max_nodes is not None
            and self.min_nodes > self.max_nodes
        ):
            raise ValueError("min_nodes cannot exceed max_nodes")


@dataclass(frozen=True)
class GraphObservation:
    """A real graph with a measured or explicitly supplied score."""

    graph: nx.Graph
    score: float
    source: str
    query: int | None  # None means a supplied, already-measured seed score.
    elapsed: float


@dataclass(frozen=True)
class OptimizationStep:
    step: int
    oracle_calls: int
    attempts: int
    best_score: float
    scored: int
    local_scored: int
    global_scored: int
    reserve: int
    elapsed: float
    screening_factor: int = 1
    surrogate_correlation: float | None = None
    global_quota: int = 0


@dataclass(frozen=True)
class OptimizationResult:
    observations: tuple[GraphObservation, ...]
    history: tuple[OptimizationStep, ...]
    maximize: bool
    budget: int
    max_attempts: int
    oracle_calls: int
    attempts: int
    stop_reason: str
    elapsed: float
    rejected_invalid: int = 0
    rejected_infeasible: int = 0
    rejected_duplicates: int = 0
    descriptor_encodings: int = 0
    seed_rejections: int = 0
    local_attempts: int = 0
    global_attempts: int = 0
    feasibility_checks: int = 0
    oracle_seconds: float = 0.0
    proposal_seconds: float = 0.0
    descriptor_seconds: float = 0.0
    surrogate_seconds: float = 0.0
    feasibility_seconds: float = 0.0

    def top(self, k=1, *, include_seeds=True) -> tuple[GraphObservation, ...]:
        """Return the best k measured observations, with stable ties."""
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError("k must be a positive integer")
        candidates = (p for p in self.observations if include_seeds or p.source != "seed")
        return tuple(sorted(candidates, key=lambda p: p.score, reverse=self.maximize)[:k])

    @property
    def best(self) -> GraphObservation:
        return self.top()[0]

    @property
    def best_graph(self) -> nx.Graph:
        return self.best.graph

    @property
    def best_score(self) -> float:
        return self.best.score

    @property
    def best_new(self) -> GraphObservation | None:
        best = self.top(include_seeds=False)
        return best[0] if best else None

    @property
    def best_new_graph(self) -> nx.Graph | None:
        return None if self.best_new is None else self.best_new.graph

    @property
    def best_new_score(self) -> float | None:
        return None if self.best_new is None else self.best_new.score

    @property
    def statistics(self):
        return dict(
            budget=self.budget,
            oracle_calls=self.oracle_calls,
            seed_calls=sum(p.source == "seed" and p.query is not None for p in self.observations),
            supplied_scores=sum(p.query is None for p in self.observations),
            new_calls=sum(p.source != "seed" for p in self.observations),
            local_calls=sum(p.source == "local" for p in self.observations),
            global_calls=sum(p.source == "global" for p in self.observations),
            max_attempts=self.max_attempts,
            attempts=self.attempts,
            rejected_invalid=self.rejected_invalid,
            rejected_infeasible=self.rejected_infeasible,
            rejected_duplicates=self.rejected_duplicates,
            seed_rejections=self.seed_rejections,
            descriptor_encodings=self.descriptor_encodings,
            local_attempts=self.local_attempts,
            global_attempts=self.global_attempts,
            feasibility_checks=self.feasibility_checks,
            oracle_seconds=self.oracle_seconds,
            proposal_seconds=self.proposal_seconds,
            descriptor_seconds=self.descriptor_seconds,
            surrogate_seconds=self.surrogate_seconds,
            feasibility_seconds=self.feasibility_seconds,
            stop_reason=self.stop_reason,
            elapsed=self.elapsed,
        )


@dataclass(frozen=True)
class GraphDescription:
    """Oracle-surrogate features and optional generator conditions of real graphs."""

    features: np.ndarray
    conditions: np.ndarray | None = None


class SearchSpace(Protocol):
    """Domain boundary. No method receives the user's oracle or its scores."""

    supports_global: bool

    def prepare(self, graph: nx.Graph) -> tuple[Hashable, nx.Graph] | None: ...
    def accept_local(self, neighborhood, state) -> tuple[Hashable, nx.Graph] | None: ...
    def neighborhood(self, graph: nx.Graph, rng: np.random.Generator): ...
    def describe(self, graphs: Sequence[nx.Graph]) -> GraphDescription: ...
    def repair_condition(self, condition: np.ndarray) -> np.ndarray | None: ...
