"""Public conditional NodeField pipeline, independent of graph family.

The representation and request planner belong to a domain adapter. The
pipeline owns training, joint generation, scoring, and optional refinement.
Domain-specific validators may reject candidates, not change the generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol
from pathlib import Path
import hashlib
import math
import json
import uuid
import numpy as np
import torch
import networkx as nx

from nodefield.context.context_reconstruction import (
    ContextReconstruction,
    ContextReconstructionSettings,
)
from nodefield.generation.joint_generation import predict_joint_packets
from nodefield.generation.joint_set import ConditionalJointSet, graph_balanced_mse
from nodefield.training.node_matching import align_node_sets
from nodefield.training.early_stopping import EarlyStopping
from nodefield.reconstruction.typed_graph_head import TypedGraphHead, typed_loss


@dataclass(frozen=True)
class RequestPlan:
    """Condition-derived inventory and optional known additive coordinates."""

    node_counts: np.ndarray
    edge_counts: np.ndarray
    inventory: np.ndarray | None = None
    additive_goal: np.ndarray | None = None
    reverse_target: np.ndarray | None = None

    def __post_init__(self):
        n, e = np.asarray(self.node_counts), np.asarray(self.edge_counts)
        if n.ndim != 1 or e.shape != n.shape or np.any(n < 1) or np.any(e < 0):
            raise ValueError("Invalid node/edge inventory")
        if not np.equal(n, n.astype(int)).all() or not np.equal(e, e.astype(int)).all():
            raise ValueError("Node and edge counts must be integers")
        if np.any(e > n * (n - 1) // 2):
            raise ValueError("Edge counts exceed simple graph capacity")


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
        )


@dataclass(frozen=True)
class GraphCandidate:
    graph: nx.Graph
    proposal: NodeProposal
    diagnostics: dict = field(default_factory=dict)


class RequestPlanner(Protocol):
    def __call__(self, conditions: np.ndarray) -> RequestPlan: ...


class GraphDecoder(Protocol):
    def __call__(self, proposal: NodeProposal) -> GraphCandidate | None: ...


class CandidateScorer(Protocol):
    def __call__(
        self, condition: np.ndarray, candidates: Sequence[GraphCandidate]
    ) -> np.ndarray: ...


class GraphRefiner(Protocol):
    def __call__(self, condition: np.ndarray, candidate: GraphCandidate) -> GraphCandidate: ...


@dataclass(frozen=True)
class TrainingSettings:
    head_steps: int = 200
    node_steps: int = 1000
    learning_rate: float = 1e-3
    graph_weight: float = 0.035
    reverse_weight: float = 0.0
    type_weight: float = 0.0
    gradient_clip: float = 2.0
    seed: int = 914
    patience: int | None = None
    validation_interval: int = 50
    min_delta: float = 1e-4
    restore_best: bool = True

    def __post_init__(self):
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be positive or None")
        if self.validation_interval < 1 or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Invalid validation interval or minimum improvement")
        if min(self.head_steps, self.node_steps) < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid training schedule")
        if (
            min(self.graph_weight, self.reverse_weight, self.type_weight) < 0
            or self.gradient_clip <= 0
        ):
            raise ValueError("Invalid training loss weight")


@dataclass(frozen=True)
class GenerationSettings:
    draws: int = 1
    seed: int = 914
    refine_rounds: int = 0
    latent_noise: float = 0.0
    draw_dropout: bool = True

    def __post_init__(self):
        if self.draws < 1 or self.refine_rounds < 0 or self.latent_noise < 0:
            raise ValueError("Invalid generation budget")


@dataclass(frozen=True)
class PipelineSettings:
    context: ContextReconstructionSettings | None = None
    training: TrainingSettings = field(default_factory=TrainingSettings)
    generation: GenerationSettings = field(default_factory=GenerationSettings)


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

    @property
    def mask(self):
        return (
            torch.arange(self.nodes.shape[1], device=self.nodes.device)[None]
            < self.node_counts[:, None]
        )


@dataclass(frozen=True)
class TrainingLoss:
    total: torch.Tensor
    node: torch.Tensor
    graph: torch.Tensor
    context: torch.Tensor
    nodes: torch.Tensor
    mask: torch.Tensor


def joint_training_loss(
    backbone,
    head,
    batch: EncodedBatch,
    *,
    settings: TrainingSettings,
    context=None,
    head_transform=None,
    context_mode_override=None,
):
    """Shared Hungarian-matched, graph-balanced objective for both domains."""
    mode = (
        context_mode_override
        if context_mode_override is not None
        else (None if context is None else context.mode)
    )
    z, mask = backbone(
        batch.q,
        batch.goal,
        batch.node_counts,
        batch.edge_counts,
        batch.inventory,
        batch.slots,
        context_reconstruction=mode,
    )
    x, l, a = align_node_sets(
        z,
        batch.nodes,
        batch.labels,
        batch.adjacency,
        batch.slots,
        batch.node_counts,
        settings.type_weight,
        target_groups=batch.target_groups,
    )
    node = graph_balanced_mse(z, x, mask)
    zero = node.new_zeros(())
    graph = (
        typed_loss(head, z if head_transform is None else head_transform(z), batch.q, mask, l, a)
        if settings.graph_weight
        else zero
    )
    reverse = zero
    if settings.reverse_weight:
        if context is None or batch.reverse_target is None:
            raise ValueError("Reverse loss requires a fitted map and context targets")
        reverse = context.loss(z, mask, batch.reverse_target)
    return TrainingLoss(
        node + settings.graph_weight * graph + settings.reverse_weight * reverse,
        node,
        graph,
        reverse,
        z,
        mask,
    )


class NodeField:
    """Fit an encoded graph set and generate graphs from arbitrary conditions.

    A planner sees only requested conditions. A decoder receives a proposal.
    Scoring/refinement receive only generated candidates and their condition.
    No component owns or modifies the entire pipeline.
    """

    def __init__(
        self,
        backbone: ConditionalJointSet,
        head: TypedGraphHead,
        *,
        planner: RequestPlanner,
        decoder: GraphDecoder,
        settings: PipelineSettings | None = None,
        context: ContextReconstruction | None = None,
        scorer: CandidateScorer | None = None,
        refiner: GraphRefiner | None = None,
        condition_scale=None,
        head_transform: Callable | None = None,
        device: str = "cpu",
        domain_adapter=None,
    ):
        self.settings = settings or PipelineSettings()
        self.device = torch.device(device)
        self.backbone = backbone.to(self.device)
        self.head = head.to(self.device)
        if context is None and self.settings.context is not None:
            context = ContextReconstruction.from_settings(
                self.settings.context, local_dim=backbone.local_dim, device=self.device
            )
        if (
            context is not None
            and self.settings.context is not None
            and context.mode != self.settings.context.context_reconstruction
        ):
            raise ValueError("Provided context estimator does not match pipeline configuration")
        self.context = context.to(self.device) if context is not None else None
        self.planner = planner
        self.decoder = decoder
        self.scorer = scorer
        self.refiner = refiner
        self.condition_scale = condition_scale
        self.head_transform = head_transform
        self.domain_adapter = domain_adapter

    def save(self, path):
        """Save this complete fitted model, including its domain adapter."""
        import cloudpickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with pending.open("wb") as stream:
                cloudpickle.dump(self, stream)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path):
        """Load a trusted model file or run directory and check its manifest."""
        from nodefield.utils.artifact_io import load_trusted_artifact
        path = Path(path)
        if path.is_dir():
            if (path / "latest.json").exists():
                path = path / json.loads((path / "latest.json").read_text())["run"]
            path = path / "model.pkl"
        manifest = path.parent / "manifest.json"
        if manifest.exists():
            expected = json.loads(manifest.read_text())["model_sha256"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Saved model checksum does not match")
        with path.open("rb") as stream:
            model = load_trusted_artifact(stream)
        if isinstance(model, cls):
            return model
        # Existing trusted research archives stored the NodeField alongside
        # its fitted domain in the old experiment container.
        legacy = getattr(model, "field", None)
        if isinstance(legacy, cls):
            legacy.domain_adapter = model.domain
            return legacy
        raise TypeError("Archive does not contain a NodeField model")

    def fit(
        self, batches: Callable[[], Iterable[EncodedBatch]], *,
        validation_batches: Callable[[], Iterable[EncodedBatch]] | None = None,
        verbose: int = 0,
    ) -> list[dict]:
        """Train on repeatable batches, optionally using a distinct validation set."""
        if self.settings.training.patience is not None and validation_batches is None:
            raise ValueError("Early stopping requires separate validation_batches")
        flags = [p.requires_grad for p in self.head.parameters()]
        try:
            return self._fit_batches(batches, validation_batches=validation_batches, verbose=verbose)
        finally:
            for parameter, flag in zip(self.head.parameters(), flags):
                parameter.requires_grad_(flag)

    def _stage_loss(self, stage, batch):
        if stage == "head":
            nodes = batch.nodes if self.head_transform is None else self.head_transform(batch.nodes)
            return typed_loss(self.head, nodes, batch.q, batch.mask, batch.labels, batch.adjacency)
        return joint_training_loss(
            self.backbone, self.head, batch, settings=self.settings.training,
            context=self.context, head_transform=self.head_transform,
        ).total

    @torch.no_grad()
    def _validation_loss(self, stage, validation_batches):
        """Evaluate the identical stage objective, with dropout disabled."""
        flags = self.backbone.training, self.head.training
        self.backbone.eval()
        self.head.eval()
        total, count = 0., 0
        try:
            for batch in validation_batches():
                n = len(batch.q)
                total += float(self._stage_loss(stage, batch).detach().cpu()) * n
                count += n
        finally:
            self.backbone.train(flags[0])
            self.head.train(flags[1])
        if not count:
            raise ValueError("Validation batch factory is empty")
        return total / count

    def _fit_batches(self, batches, *, validation_batches=None, verbose=0):
        from tqdm.auto import tqdm
        settings = self.settings.training
        torch.manual_seed(settings.seed)
        history = []
        for stage, model, steps in (
            ("head", self.head, settings.head_steps),
            ("node", self.backbone, settings.node_steps),
        ):
            if not steps:
                continue
            stopper = EarlyStopping(settings.patience, settings.min_delta) if validation_batches is not None else None
            model.train()
            if stage == "head":
                self.head.requires_grad_(True)
            if stage == "node":
                self.head.eval()
                self.head.requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
            stream = iter(batches())
            stopped = False
            with tqdm(range(steps), desc=f"Train {stage}", unit="step", disable=not verbose) as progress:
                for step in progress:
                    try:
                        batch = next(stream)
                    except StopIteration:
                        stream = iter(batches())
                        try:
                            batch = next(stream)
                        except StopIteration as exc:
                            raise ValueError("Training batch factory is empty") from exc
                    optimizer.zero_grad(set_to_none=True)
                    total = self._stage_loss(stage, batch)
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
                    optimizer.step()
                    row = {"stage": stage, "step": step + 1, "loss": float(total.detach().cpu())}
                    history.append(row)
                    check = stopper is not None and (
                        (step + 1) % settings.validation_interval == 0 or step + 1 == steps
                    )
                    if check:
                        val = self._validation_loss(stage, validation_batches)
                        stopped = stopper.observe(model, val, step + 1) and step + 1 < steps
                        row.update(validation_loss=val, best_validation_loss=stopper.best_loss,
                                   best_step=stopper.best_step, stale_checks=stopper.stale_checks)
                    if verbose and (check or verbose > 1 or step % max(1, steps // 100) == 0 or step + 1 == steps):
                        status = {"loss": f"{row['loss']:.5f}"}
                        if stopper is not None and stopper.best_step is not None:
                            status.update(best_val=f"{stopper.best_loss:.5f}", wait=stopper.stale_checks)
                            if check:
                                status["val"] = f"{row['validation_loss']:.5f}"
                        progress.set_postfix(**status)
                    if stopped:
                        break
            if stopper is not None:
                if settings.restore_best:
                    stopper.restore(model)
                history[-1].update(best_step=stopper.best_step, best_validation_loss=stopper.best_loss,
                                   stopped_early=stopped, restored_best=settings.restore_best)
                if verbose:
                    action = "restored" if settings.restore_best else "selected"
                    tqdm.write(f"{stage}: {action} best step {stopper.best_step}, "
                               f"validation loss {stopper.best_loss:.5f}"
                               + (" (early stop)" if stopped else ""))
        self.backbone.eval()
        self.head.eval()
        return history

    def propose(self, conditions, *, seed=None) -> list[NodeProposal]:
        q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        plan = self.planner(q)
        return [
            NodeProposal.from_packet(p)
            for p in predict_joint_packets(
                self.backbone,
                self.head,
                q,
                plan.node_counts,
                plan.edge_counts,
                condition_scale=self.condition_scale,
                inventory_counts=plan.inventory,
                additive_goal=plan.additive_goal,
                context_reconstruction=self.context,
                context_target=plan.reverse_target,
                head_transform=self.head_transform,
                device=str(self.device),
                draw_seed=seed,
                latent_noise=self.settings.generation.latent_noise,
                draw_dropout=self.settings.generation.draw_dropout,
            )
        ]

    @staticmethod
    def _validate_candidate(candidate, proposal):
        if candidate is None:
            return None
        g = candidate.graph
        if (
            g.is_directed()
            or g.is_multigraph()
            or nx.number_of_selfloops(g)
            or len(g) != proposal.node_count
            or g.number_of_edges() != proposal.edge_count
            or not nx.is_connected(g)
        ):
            raise ValueError(
                "Decoder or refiner violated the requested simple connected graph inventory"
            )
        return candidate

    def _score(self, q, candidates):
        if self.scorer is None:
            return np.zeros(len(candidates))
        scores = np.asarray(self.scorer(q, candidates), dtype=float)
        if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
            raise ValueError("Scorer must return one finite discrepancy per candidate")
        return scores

    def generate(self, conditions, *, seed=None) -> list[GraphCandidate | None]:
        """Decode, select and refine exactly one candidate per request."""
        q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        settings = self.settings.generation
        if settings.draws > 1 and self.scorer is None:
            raise ValueError("Multiple draws require an explicit candidate scorer")
        if settings.refine_rounds and (self.refiner is None or self.scorer is None):
            raise ValueError("Refinement requires a refiner and scorer")
        candidates = [[] for _ in q]
        for draw in range(settings.draws):
            for i, proposal in enumerate(
                self.propose(
                    q,
                    seed=(settings.seed if seed is None else seed) + draw
                    if seed is not None or settings.draws > 1 or settings.latent_noise
                    else None,
                )
            ):
                candidate = self._validate_candidate(self.decoder(proposal), proposal)
                if candidate is not None:
                    candidates[i].append(candidate)
        output = []
        for condition, pool in zip(q, candidates):
            if not pool:
                output.append(None)
                continue
            scores = self._score(condition, pool)
            i = int(np.argmin(scores))
            best = pool[i]
            score = scores[i]
            for _ in range(settings.refine_rounds):
                proposed = self._validate_candidate(self.refiner(condition, best), best.proposal)
                if proposed is None:
                    break
                value = self._score(condition, [proposed])[0]
                if value >= score:
                    break
                best, score = proposed, value
            output.append(best)
        return output
