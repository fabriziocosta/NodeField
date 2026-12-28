"""Shared graph, proposal, batch and pipeline component contracts."""
from __future__ import annotations
from dataclasses import dataclass, field, fields, replace
from collections.abc import Sequence
from typing import Protocol
import networkx as nx
import numpy as np
import torch

@dataclass(frozen=True)
class RequestPlan:
    """Condition-derived inventory and optional known additive coordinates."""

    node_counts: np.ndarray
    edge_counts: np.ndarray
    inventory: np.ndarray | None = None
    additive_goal: np.ndarray | None = None
    reverse_target: np.ndarray | None = None
    edge_inventory: np.ndarray | None = None

    def __post_init__(self):
        n, e = np.asarray(self.node_counts), np.asarray(self.edge_counts)
        if n.ndim != 1 or e.shape != n.shape or np.any(n < 1) or np.any(e < 0):
            raise ValueError("Invalid node/edge inventory")
        if not np.equal(n, n.astype(int)).all() or not np.equal(e, e.astype(int)).all():
            raise ValueError("Node and edge counts must be integers")
        if np.any(e > n * (n - 1) // 2):
            raise ValueError("Edge counts exceed simple graph capacity")
        if self.edge_inventory is not None:
            counts = np.asarray(self.edge_inventory)
            if (counts.ndim != 2 or len(counts) != len(e) or np.any(counts < 0)
                    or not np.equal(counts, counts.astype(int)).all()
                    or not np.array_equal(counts.sum(1), e)):
                raise ValueError("Edge-type counts must be nonnegative integers summing to edge counts")



@dataclass(frozen=True)
class NodeProposal:
    nodes: np.ndarray
    node_probabilities: np.ndarray
    degrees: np.ndarray
    edge_probabilities: np.ndarray
    node_count: int
    edge_count: int
    condition: np.ndarray
    inventory: np.ndarray
    edge_inventory: np.ndarray | None = None

    @classmethod
    def from_packet(cls, packet):
        return cls(
            packet["z"],
            packet["atom_prob"],
            packet["degree"],
            packet["prob"],
            packet["n"],
            packet["e"],
            packet["q"],
            packet["counts"],
            packet.get("edge_counts_by_type"),
        )



@dataclass(frozen=True)
class GraphCandidate:
    graph: nx.Graph
    proposal: NodeProposal
    diagnostics: dict = field(default_factory=dict)



@dataclass(frozen=True)
class SampleResult:
    """Bounded sampling outcome. Attempts count individual decoded proposals."""

    candidates: list[GraphCandidate]
    requested: int
    max_attempts: int
    attempts: int
    decoded: int
    feasible: int
    duplicates: int = 0
    deduplicated: bool = False
    repair_attempted: int = 0
    repaired: int = 0
    repair_evaluations: int = 0
    repair_edit_attempts: int = 0
    refinement_attempted: int = 0
    refined: int = 0
    refinement_evaluations: int = 0
    refinement_edit_attempts: int = 0

    @property
    def statistics(self):
        return dict(requested=self.requested, returned=len(self.candidates),
                    max_attempts=self.max_attempts, attempts=self.attempts,
                    decoded=self.decoded, feasible=self.feasible,
                    initially_feasible=self.feasible-self.repaired,
                    repair_attempted=self.repair_attempted, repaired=self.repaired,
                    repair_evaluations=self.repair_evaluations, repair_edit_attempts=self.repair_edit_attempts,
                    refinement_attempted=self.refinement_attempted, refined=self.refined,
                    refinement_evaluations=self.refinement_evaluations, refinement_edit_attempts=self.refinement_edit_attempts,
                    rejected_invalid=self.attempts-self.decoded,
                    rejected_infeasible=self.decoded-self.feasible,
                    rejected_duplicates=self.duplicates,
                    unique_feasible=self.feasible-self.duplicates if self.deduplicated else None,
                    unique_acceptance_rate=(self.feasible-self.duplicates)/self.attempts
                    if self.deduplicated and self.attempts else None,
                    acceptance_rate=self.feasible/self.attempts if self.attempts else 0.,
                    exhausted=len(self.candidates)<self.requested)



@dataclass(frozen=True)
class PopulationSampleResult:
    """One optional candidate per condition, with individual raw-attempt counts."""

    candidates: tuple[GraphCandidate | None, ...]
    attempts: np.ndarray
    decoded: int
    feasible: int
    duplicates: int
    repair_attempted: int = 0
    repaired: int = 0
    repair_evaluations: int = 0
    repair_edit_attempts: int = 0
    refinement_attempted: int = 0
    refined: int = 0
    refinement_evaluations: int = 0
    refinement_edit_attempts: int = 0

    @property
    def statistics(self):
        return dict(requested=len(self.candidates),
                    returned=sum(c is not None for c in self.candidates),
                    attempts=int(self.attempts.sum()), decoded=self.decoded,
                    feasible=self.feasible, rejected_duplicates=self.duplicates,
                    initially_feasible=self.feasible-self.repaired,
                    repair_attempted=self.repair_attempted, repaired=self.repaired,
                    repair_evaluations=self.repair_evaluations, repair_edit_attempts=self.repair_edit_attempts,
                    refinement_attempted=self.refinement_attempted, refined=self.refined,
                    refinement_evaluations=self.refinement_evaluations, refinement_edit_attempts=self.refinement_edit_attempts)



class CandidateFilter(Protocol):
    def __call__(self, graphs: Sequence[nx.Graph]) -> np.ndarray: ...



class RequestPlanner(Protocol):
    def __call__(self, conditions: np.ndarray) -> RequestPlan: ...



class GraphDecoder(Protocol):
    def __call__(self, proposal: NodeProposal) -> GraphCandidate | None: ...



class CandidateScorer(Protocol):
    def __call__(
        self, condition: np.ndarray, candidates: Sequence[GraphCandidate]
    ) -> np.ndarray: ...






@dataclass(frozen=True)
class EncodedBatch:
    """Padded, aligned node rows and graph targets in the fitted coordinates."""

    q: torch.Tensor
    nodes: torch.Tensor
    labels: torch.Tensor
    adjacency: torch.Tensor
    node_counts: torch.Tensor
    edge_counts: torch.Tensor
    inventory: torch.Tensor
    slots: torch.Tensor
    goal: torch.Tensor | None = None
    reverse_target: torch.Tensor | None = None
    target_groups: torch.Tensor | None = None
    raw_condition: torch.Tensor | None = None  # preserve count coordinates exactly

    def to(self, device):
        """Transfer the already-padded batch, reusing tensors on the same device."""
        if self.q.device == torch.device(device):
            return self
        return replace(self, **{f.name: value.to(device)
                                for f in fields(self)
                                if torch.is_tensor(value := getattr(self, f.name))})

    @property
    def mask(self):
        return (
            torch.arange(self.nodes.shape[1], device=self.nodes.device)[None]
            < self.node_counts[:, None]
        )
