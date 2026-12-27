"""Reusable actual-graph scoring and denoising stages for NodeField."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import numpy as np
import networkx as nx
import torch

from nodefield.context.condition_feedback import CandidateFeedbackBatch, ConditionFeedback
from nodefield.contracts import GraphCandidate, GraphDecoder, CandidateScorer


@dataclass(frozen=True)
class ReembeddingScorer:
    """Compose exact and learned errors on actual reconstructed graphs.

    The descriptor/encoder callable builds the representations required by a
    feedback term. A term never receives the reference graph.
    """

    feedback: Callable[[np.ndarray, int], ConditionFeedback]
    embeddings: Callable[[Sequence[nx.Graph]], np.ndarray] | None = None
    descriptor: Callable[[Sequence[nx.Graph]], np.ndarray] | None = None
    graph_prediction: Callable[[Sequence[nx.Graph]], np.ndarray] | None = None

    def __call__(self, q, candidates):
        graphs = [c.graph for c in candidates]
        feedback = self.feedback(q, len(graphs[0]))
        extras = (
            {}
            if self.embeddings is None
            else {"node_embeddings": np.asarray(self.embeddings(graphs))}
        )
        graph_prediction = getattr(self, "graph_prediction", None)
        if graph_prediction is not None:
            extras["graph_prediction"] = np.asarray(graph_prediction(graphs))
        descriptor = None if self.descriptor is None else np.asarray(self.descriptor(graphs))
        batch = CandidateFeedbackBatch(
            np.asarray(q), graphs, actual_descriptor=descriptor, extras=extras
        )
        return sum(feedback.discrepancies(batch).values())
