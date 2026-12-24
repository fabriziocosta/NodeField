"""Composable, representation-agnostic graph-condition feedback.

Each term maps a batch of candidate graphs and the supplied condition to a
nonnegative discrepancy represented as a weighted squared residual. A direct
descriptor comparison and learned scalar compatibility score use the same
protocol. Terms may share already-computed candidate representations; no
particular graph kernel, chemistry model or ground truth graph is required.

This module only composes search objectives, not the generator's latent-node
projection or training loss.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence
import numpy as np


@dataclass(frozen=True)
class CandidateFeedbackBatch:
    condition: np.ndarray
    graphs: Sequence[Any]
    adjacency: np.ndarray | None = None
    labels: np.ndarray | None = None
    actual_descriptor: np.ndarray | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    @property
    def size(self):
        return len(self.graphs)


class FeedbackTerm(Protocol):
    name: str

    @property
    def target(self) -> np.ndarray: ...
    @property
    def weights(self) -> np.ndarray: ...
    def encode(self, batch: CandidateFeedbackBatch) -> np.ndarray: ...


@dataclass(frozen=True)
class DirectDescriptorFeedback:
    """Compare two descriptors in the caller's same fixed numerical space."""
    condition: np.ndarray
    weight: float = 1.
    normalize: bool = True
    name: str = "direct_descriptor"

    @property
    def norm(self):
        return float(np.linalg.norm(self.condition)) if self.normalize else 1.

    @property
    def target(self):
        # Retain condition dtype and the established normalization operation.
        norm=self.norm
        if not np.isfinite(norm) or norm<=0:raise ValueError("Expected finite nonzero descriptor")
        return np.asarray(self.condition) / norm

    @property
    def weights(self):
        return np.full(len(self.condition),self.weight)

    def encode(self,batch):
        if batch.actual_descriptor is None:raise ValueError("Direct feedback requires candidate descriptors")
        return np.asarray(batch.actual_descriptor) / self.norm


@dataclass(frozen=True)
class PredictedConditionFeedback:
    """Compare a learned reverse map's condition vector to the supplied q.

    The map may consume precomputed node embeddings, graph embeddings or
    another representation. Scale is fit on training conditions, not on the
    candidate or evaluated query. Weight is total normalized residual weight.
    """
    condition: np.ndarray
    predictor: Callable[[CandidateFeedbackBatch], np.ndarray]
    scale: np.ndarray
    weight: float = 1.
    name: str = "predicted_condition"

    @property
    def target(self):
        q=np.asarray(self.condition);s=np.asarray(self.scale)
        if q.ndim!=1 or s.shape!=q.shape or np.any(s<=0) or not np.isfinite(s).all():
            raise ValueError("Expected aligned positive training condition scales")
        return q/s

    @property
    def weights(self):
        return np.full(len(self.target),self.weight/len(self.target))

    def encode(self,batch):
        prediction=np.asarray(self.predictor(batch),float)
        if prediction.shape!=(batch.size,len(self.target)):
            raise ValueError("Reverse predictor must return one condition vector per graph")
        return prediction/np.asarray(self.scale)


@dataclass(frozen=True)
class ScalarErrorFeedback:
    """An exact or learned nonnegative candidate discrepancy.

    Square-root encoding makes the optimizer's weighted squared residual
    equal weight * scale * error, not a second squaring of a scalar error.
    Calibration scale is fixed using training/dev examples, never chosen on
    the evaluated queries.
    """
    predictor: Callable[[CandidateFeedbackBatch], np.ndarray]
    weight: float = 1.
    scale: float = 1.
    name: str = "scalar_error"

    @property
    def target(self):
        return np.zeros(1)

    @property
    def weights(self):
        return np.array([self.weight],float)

    def encode(self,batch):
        e=np.asarray(self.predictor(batch),dtype=float).reshape(-1)
        if len(e)!=batch.size or np.any(~np.isfinite(e)) or np.any(e<0):
            raise ValueError(f"{self.name} must return one finite nonnegative error per candidate")
        return np.sqrt(e*self.scale)[:,None]


class ConditionFeedback:
    """Ordered weighted composition of feedback terms.

    The absolute weights are converted to the existing search objective API
    (normalized feature weights times their original total). The direct
    legacy descriptor and feasibility objectives are thus unchanged.
    """
    def __init__(self,terms: Sequence[FeedbackTerm]):
        self.terms=tuple(terms)
        if not self.terms:raise ValueError("At least one feedback term required")
        if len({t.name for t in self.terms})!=len(self.terms):raise ValueError("Unique term names required")
        self.target=np.concatenate([np.asarray(t.target) for t in self.terms])
        self.weights=np.concatenate([np.asarray(t.weights,float) for t in self.terms])
        if (self.target.shape!=self.weights.shape or not np.isfinite(self.target).all()
            or not np.isfinite(self.weights).all() or (self.weights<0).any() or not self.weights.any()):
            raise ValueError("Invalid feedback target or weights")

    def encode(self,batch):
        arrays=[]
        for t in self.terms:
            a=np.asarray(t.encode(batch))
            if a.shape!=(batch.size,len(t.target)) or not np.isfinite(a).all():
                raise ValueError(f"Invalid feedback encoding from {t.name}")
            arrays.append(a)
        return np.concatenate(arrays,axis=1) if len(arrays)>1 else arrays[0]

    def search_kwargs(self):
        return dict(condition_target=self.target,condition_weight=float(self.weights.sum()),
                    condition_feature_weights=self.weights)

    def discrepancies(self,batch):
        """Per-term weighted contributions for diagnostic use."""
        return {t.name:np.sum((np.asarray(t.encode(batch))-t.target)**2*t.weights,axis=1)
                for t in self.terms}
