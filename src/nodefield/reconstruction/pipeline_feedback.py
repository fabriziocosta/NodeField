"""Reusable actual-graph scoring and denoising stages for NodeField."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import numpy as np
import networkx as nx
import torch

from nodefield.context.condition_feedback import CandidateFeedbackBatch, ConditionFeedback
from nodefield.contracts import GraphCandidate, GraphDecoder, CandidateScorer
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


@dataclass(frozen=True)
class DescriptorRefiner:
    """Bounded graph-space refinement toward an observed numeric condition.

    Only the descriptor of each actual candidate is evaluated; no target
    graph or external objective is used. Node inventory and edge count
    remain fixed. An optional validity predicate screens domain constraints.
    """

    descriptor: Callable[[Sequence[nx.Graph]], np.ndarray]
    validity: Callable[[nx.Graph], bool] | None = None
    edge_attributes: tuple = ()
    metric: str = "cosine"
    max_evaluations: int = 24
    seed: int = 0

    def __post_init__(self):
        if self.metric not in ("cosine", "relative_l2") or self.max_evaluations < 1:
            raise ValueError("Invalid descriptor refinement objective or budget")

    def __call__(self, condition, candidate: GraphCandidate) -> GraphCandidate:
        from nodefield.reconstruction.graph_reencoding import reencode_graph
        q = np.asarray(condition, dtype=np.float64)
        norm = np.linalg.norm(q)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Refinement requires a finite nonzero descriptor")
        n = len(candidate.graph)

        def dummy_nodes(graphs):
            return np.zeros((len(graphs), n, 1),dtype=np.float32)

        def normalized_descriptors(graphs):
            d=np.asarray(self.descriptor(graphs),dtype=np.float64)
            divisor=np.linalg.norm(d,axis=1,keepdims=True) if self.metric=="cosine" else norm
            if np.any(divisor<=0):
                raise ValueError("Refinement requires nonzero candidate descriptors")
            return d/divisor

        graph, result = reencode_graph(
            candidate.graph, np.zeros((n,1),dtype=np.float32), dummy_nodes,
            condition_target=q/norm, encode_conditions=normalized_descriptors,
            graph_validity=self.validity, preserve_edge_labels=not self.edge_attributes,
            extra_edge_attributes=self.edge_attributes, max_evaluations=self.max_evaluations,
            beam_width=1, batch_size=min(16,self.max_evaluations),
            neighbors_per_state=16, targeting=False, seed=self.seed,
        )
        diagnostics=dict(candidate.diagnostics,descriptor_refinement_evaluations=result.evaluated,
                         descriptor_refinement_initial=result.initial_loss,
                         descriptor_refinement_final=result.final_loss)
        return replace(candidate,graph=graph,diagnostics=diagnostics)
