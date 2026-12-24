"""Reusable actual-graph scoring and denoising stages for NodeField."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import numpy as np
import networkx as nx
import torch

from nodefield.context.condition_feedback import CandidateFeedbackBatch, ConditionFeedback
from nodefield.pipeline import GraphCandidate, GraphDecoder, CandidateScorer
from nodefield.reconstruction.graph_denoiser import ConditionalGraphDenoiser


@dataclass(frozen=True)
class ReembeddingScorer:
    """Compose exact and learned errors on actual reconstructed graphs.

    The descriptor/encoder callable builds the representations required by a
    feedback term. A term never receives the reference graph.
    """

    feedback: Callable[[np.ndarray, int], ConditionFeedback]
    embeddings: Callable[[Sequence[nx.Graph]], np.ndarray] | None = None
    descriptor: Callable[[Sequence[nx.Graph]], np.ndarray] | None = None

    def __call__(self, q, candidates):
        graphs = [c.graph for c in candidates]
        feedback = self.feedback(q, len(graphs[0]))
        extras = (
            {}
            if self.embeddings is None
            else {"node_embeddings": np.asarray(self.embeddings(graphs))}
        )
        descriptor = None if self.descriptor is None else np.asarray(self.descriptor(graphs))
        batch = CandidateFeedbackBatch(
            np.asarray(q), graphs, actual_descriptor=descriptor, extras=extras
        )
        return sum(feedback.discrepancies(batch).values())


@dataclass(frozen=True)
class DenoisingRefiner:
    """Learned joint node/edge edits, decoded using the same graph constraint adapter."""

    denoiser: ConditionalGraphDenoiser
    embeddings: Callable[[Sequence[nx.Graph]], np.ndarray]
    graph_arrays: Callable[[nx.Graph], tuple[np.ndarray, np.ndarray]]
    decoder: GraphDecoder
    scorer: CandidateScorer

    @torch.no_grad()
    def __call__(self, condition, candidate: GraphCandidate) -> GraphCandidate:
        labels, adj = self.graph_arrays(candidate.graph)
        device = next(self.denoiser.parameters()).device
        x = torch.as_tensor(
            np.asarray(self.embeddings([candidate.graph])), dtype=torch.float32, device=device
        )
        q = torch.as_tensor(np.asarray(condition)[None], dtype=torch.float32, device=device)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
        self.denoiser.eval()
        lp, degree, prob = self.denoiser.predict(
            x,
            mask,
            q,
            torch.as_tensor(labels[None], dtype=torch.long, device=device),
            torch.as_tensor(adj[None], dtype=torch.long, device=device),
        )
        proposal = replace(
            candidate.proposal,
            nodes=x[0].cpu().numpy(),
            node_probabilities=lp[0].cpu().numpy(),
            degrees=degree[0].cpu().numpy(),
            edge_probabilities=prob[0].cpu().numpy(),
        )
        choices = [self.decoder(proposal)]
        # Generic preserve-label alternative, using the same typed probabilities.
        if not np.array_equal(proposal.node_probabilities.argmax(-1), labels):
            relabel = getattr(self.decoder, "relabel", None)
            if choices[0] is not None and callable(relabel):
                choices.append(relabel(choices[0], labels))
            else:
                onehot = np.eye(proposal.node_probabilities.shape[-1])[labels]
                choices.append(self.decoder(replace(proposal, node_probabilities=onehot)))
        valid = [replace(c, proposal=candidate.proposal) for c in choices if c is not None]
        if not valid:
            return candidate
        return valid[int(np.argmin(self.scorer(condition, valid)))]
