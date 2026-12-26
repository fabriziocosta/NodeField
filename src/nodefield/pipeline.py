"""Public conditional NodeField pipeline, independent of graph family.

The representation and request planner belong to a domain adapter. The
pipeline owns training, joint generation, scoring, and optional refinement.
Domain-specific validators may reject candidates, not change the generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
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
from nodefield.training.feasibility_learning import FeasibilityLearningSettings
from nodefield.reconstruction.typed_graph_head import TypedGraphHead, typed_loss
from nodefield.optimization.types import OptimizationSettings, OptimizationResult, SearchSpace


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
    raw_domain_invalid: int = 0

    @property
    def statistics(self):
        return dict(requested=self.requested, returned=len(self.candidates),
                    max_attempts=self.max_attempts, attempts=self.attempts,
                    decoded=self.decoded, feasible=self.feasible,
                    initially_feasible=self.feasible-self.repaired,
                    initially_domain_valid=self.decoded-self.raw_domain_invalid,
                    raw_domain_invalid=self.raw_domain_invalid,
                    repair_attempted=self.repair_attempted, repaired=self.repaired,
                    repair_evaluations=self.repair_evaluations, repair_edit_attempts=self.repair_edit_attempts,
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
    raw_domain_invalid: int = 0

    @property
    def statistics(self):
        return dict(requested=len(self.candidates),
                    returned=sum(c is not None for c in self.candidates),
                    attempts=int(self.attempts.sum()), decoded=self.decoded,
                    feasible=self.feasible, rejected_duplicates=self.duplicates,
                    initially_feasible=self.feasible-self.repaired,
                    initially_domain_valid=self.decoded-self.raw_domain_invalid,
                    raw_domain_invalid=self.raw_domain_invalid,
                    repair_attempted=self.repair_attempted, repaired=self.repaired,
                    repair_evaluations=self.repair_evaluations, repair_edit_attempts=self.repair_edit_attempts)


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
    feasibility_learning: FeasibilityLearningSettings | None = None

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
        if isinstance(self.feasibility_learning, dict):
            object.__setattr__(self, "feasibility_learning",
                               FeasibilityLearningSettings(**self.feasibility_learning))
        if self.feasibility_learning is not None and self.feasibility_learning.warmup_steps >= self.node_steps:
            raise ValueError("Feasibility warm-up must leave at least one node-training step")


@dataclass(frozen=True)
class GenerationSettings:
    draws: int = 1
    seed: int = 914
    refine_rounds: int = 0
    latent_noise: float = 0.0
    draw_dropout: bool = True
    use_feasibility: bool = False
    deduplicate: bool = False
    feasibility_repair_budget: int = 0

    def __post_init__(self):
        if self.draws < 1 or self.refine_rounds < 0 or self.latent_noise < 0:
            raise ValueError("Invalid generation budget")
        if (isinstance(self.feasibility_repair_budget, bool) or
                not isinstance(self.feasibility_repair_budget, (int, np.integer)) or self.feasibility_repair_budget < 0):
            raise ValueError("feasibility_repair_budget must be a nonnegative integer")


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
    raw_condition: torch.Tensor | None = None  # preserve count coordinates exactly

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

    def to(self, device):
        """Move the neural generator, graph head and context to an inference device."""
        target = torch.device(device)
        self.backbone.to(target)
        self.head.to(target)
        if self.context is not None:
            self.context.to(target)
        if isinstance(self.head_transform, torch.nn.Module):
            self.head_transform.to(target)
        self.device = target
        return self

    def save(self, path):
        """Save the complete fitted model on CPU for accelerator-independent loading."""
        import cloudpickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        original_device = self.device
        try:
            if original_device.type != "cpu":
                self.to("cpu")
            with pending.open("wb") as stream:
                cloudpickle.dump(self, stream)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
            if original_device.type != "cpu":
                self.to(original_device)
        return path

    @classmethod
    def load(cls, path, *, device=None):
        """Load a trusted model, verify its manifest, and optionally move its neural modules."""
        from nodefield.utils.artifact_io import load_trusted_artifact
        path = Path(path)
        if path.is_dir():
            if (path / "latest.json").exists():
                path = path / json.loads((path / "latest.json").read_text())["run"]
            path = path / "model.pkl"
        manifest = path.parent / "manifest.json"
        metadata = json.loads(manifest.read_text()) if manifest.exists() else None
        if metadata is not None:
            expected = metadata["model_sha256"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Saved model checksum does not match")
        with path.open("rb") as stream:
            model = load_trusted_artifact(stream)
        if not isinstance(model, cls):
            # Existing trusted research archives stored the NodeField alongside
            # its fitted domain in the old experiment container.
            field = getattr(model, "field", None)
            if not isinstance(field, cls):
                raise TypeError("Archive does not contain a NodeField model")
            field.domain_adapter = model.domain
            model = field
        # The manifest provides the original training split for older models
        # that predate saved feasibility estimators.
        model._loaded_run = path.parent.resolve() if metadata is not None else None
        model._loaded_provenance = metadata.get("dataset") if metadata is not None else None
        return model if device is None else model.to(device)

    def use_generic_decoder(self):
        """Switch a fitted archive to the domain's shared unrestricted decoder."""
        factory = getattr(getattr(self, "domain_adapter", None), "make_generic_decoder", None)
        if factory is None:
            from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
            if not isinstance(self.decoder, GenericTypedDecoder):
                raise ValueError("This domain does not expose a generic decoder")
            return self
        old_decoder = self.decoder
        self.decoder = factory()
        self.domain_adapter.decoder = self.decoder
        # If a saved denoiser directly references the original decoder, it
        # must use the same construction policy as the main generation stage.
        if getattr(self.refiner, "decoder", None) is old_decoder:
            from dataclasses import is_dataclass, replace
            if is_dataclass(self.refiner):
                self.refiner = replace(self.refiner, decoder=self.decoder)
        return self

    @property
    def feasibility_estimator(self):
        """The fitted domain-specific Boolean feasibility estimator, if any."""
        return getattr(getattr(self, "domain_adapter", None), "feasibility_estimator", None)

    def fit_feasibility(self, examples, *, batch_size=2048, verbose=0):
        """Fit the optional domain support estimator on real training examples."""
        adapter = getattr(self, "domain_adapter", None)
        fitter = getattr(adapter, "fit_feasibility", None)
        if fitter is None:
            raise ValueError("This NodeField domain has no feasibility estimator")
        return fitter(examples, batch_size=batch_size, verbose=verbose)

    def ensure_feasibility(self, *, verbose=0):
        """Return the fitted estimator, or recover it from a loaded run."""
        estimator = self.feasibility_estimator
        if estimator is not None:
            return estimator
        adapter = getattr(self, "domain_adapter", None)
        ensure = getattr(adapter, "ensure_feasibility", None)
        run = getattr(self, "_loaded_run", None)
        dataset = getattr(self, "_loaded_provenance", None)
        if ensure is None or run is None or dataset is None:
            raise ValueError("No fitted feasibility estimator; fit it on training examples first")
        return ensure(run, dataset, verbose=verbose)

    def _resolve_candidate_filter(self, candidate_filter, use_feasibility, *, verbose=0):
        if candidate_filter is not None:
            if use_feasibility is True:
                raise ValueError("Choose a custom candidate filter or domain feasibility, not both")
            return candidate_filter
        if use_feasibility is None:
            use_feasibility = getattr(self.settings.generation, "use_feasibility", False)
        return self.ensure_feasibility(verbose=verbose).predict if use_feasibility else None

    def _resolve_deduplicator(self, deduplicator, deduplicate):
        if deduplicator is not None:
            if deduplicate is True:
                raise ValueError("Choose a custom deduplicator or domain deduplication, not both")
            return deduplicator
        if deduplicate is None:
            deduplicate = getattr(self.settings.generation, "deduplicate", False)
        if not deduplicate:
            return None
        factory = getattr(getattr(self, "domain_adapter", None), "make_deduplicator", None)
        if factory is None:
            raise ValueError("This NodeField domain has no graph deduplicator")
        return factory()

    def fit(
        self, batches: Callable[[], Iterable[EncodedBatch]], *,
        validation_batches: Callable[[], Iterable[EncodedBatch]] | None = None,
        feasibility_examples: Iterable | None = None,
        verbose: int = 0,
    ) -> list[dict]:
        """Learn by imitation, optionally interleaving actual feasibility experiments."""
        if self.settings.training.patience is not None and validation_batches is None:
            raise ValueError("Early stopping requires separate validation_batches")
        if feasibility_examples is not None:
            self.fit_feasibility(feasibility_examples, verbose=verbose)
        elif getattr(self.settings.generation, "use_feasibility", False):
            raise ValueError("Enabled feasibility requires raw training feasibility_examples")
        feasibility_learning = getattr(self.settings.training, "feasibility_learning", None)
        if feasibility_learning is not None:
            if validation_batches is None:
                raise ValueError("Feasibility learning requires independent validation_batches")
            if not callable(getattr(self.ensure_feasibility(verbose=verbose), "node_violations", None)):
                raise ValueError("Feasibility learning requires an estimator with node_violations")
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
        feasibility_config = getattr(settings, "feasibility_learning", None)
        torch.manual_seed(settings.seed)
        history = []
        for stage, model, steps in (
            ("head", self.head, settings.head_steps),
            ("node", self.backbone, settings.node_steps),
        ):
            if not steps:
                continue
            stage_name = "typed graph decoder" if stage == "head" else "NodeField"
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
            with ExitStack() as resources, tqdm(range(steps), desc=f"Train {stage_name}", unit="step", disable=not verbose) as progress:
                learner = None
                if stage == "node" and feasibility_config is not None:
                    from nodefield.training.feasibility_learning import InterleavedFeasibilityLearner
                    learner = resources.enter_context(InterleavedFeasibilityLearner(
                        self, feasibility_config, validation_batches))
                for step in progress:
                    try:
                        batch = next(stream)
                    except StopIteration:
                        stream = iter(batches())
                        try:
                            batch = next(stream)
                        except StopIteration as exc:
                            raise ValueError("Training batch factory is empty") from exc
                    refresh = {}
                    if learner is not None and learner.due(step):
                        if verbose:
                            progress.set_description("Measure / learn feasibility")
                        refresh = learner.refresh(batch, verbose=verbose)
                        if verbose:
                            progress.set_description(f"Train {stage_name} + feasibility")
                        if step == feasibility_config.warmup_steps and stopper is not None:
                            stopper.stale_checks = 0
                    optimizer.zero_grad(set_to_none=True)
                    if learner is not None and learner.ready:
                        output = joint_training_loss(
                            self.backbone, self.head, batch, settings=settings,
                            context=self.context, head_transform=self.head_transform)
                        risk = learner.penalty(output.nodes, output.mask)
                        total = output.total + feasibility_config.weight * risk
                    else:
                        total = self._stage_loss(stage, batch)
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
                    optimizer.step()
                    row = {"stage": stage, "step": step + 1, "loss": float(total.detach().cpu())}
                    if learner is not None:
                        row.update(refresh, feasibility_active=learner.ready,
                                   feasibility_penalty=float(risk.detach().cpu()) if learner.ready else 0.,
                                   imitation_loss=float(output.total.detach().cpu()) if learner.ready else row["loss"])
                    history.append(row)
                    check = stopper is not None and (
                        (step + 1) % settings.validation_interval == 0 or step + 1 == steps
                    )
                    if check:
                        if verbose:
                            from operator import length_hint
                            progress.set_description(f"Validate {stage_name}")

                            def visible_validation():
                                stream = iter(validation_batches())
                                with tqdm(stream, total=length_hint(stream) or None,
                                          desc="Validate: imitation loss", unit="batch",
                                          position=1, leave=False) as validation_progress:
                                    yield from validation_progress
                            val = self._validation_loss(stage, visible_validation)
                        else:
                            val = self._validation_loss(stage, validation_batches)
                        if learner is not None:
                            row["validation_imitation_loss"] = val
                            row.update(learner.validate(verbose=verbose))
                            # Compare checkpoints with actual decoded graphs, not the evolving surrogate.
                            val += feasibility_config.weight * (
                                row["validation_feasibility_penalty"] + row["validation_condition_penalty"])
                        stopped = stopper.observe(model, val, step + 1) and step + 1 < steps
                        if learner is not None and step + 1 <= feasibility_config.warmup_steps:
                            stopped = False
                        row.update(validation_loss=val, best_validation_loss=stopper.best_loss,
                                   best_step=stopper.best_step, stale_checks=stopper.stale_checks)
                        if verbose:
                            progress.set_description(f"Train {stage_name}" +
                                (" + feasibility" if learner is not None and learner.ready else ""))
                    if verbose and (check or verbose > 1 or step % max(1, steps // 100) == 0 or step + 1 == steps):
                        status = {"loss": f"{row['loss']:.5f}"}
                        if learner is not None:
                            status["risk"] = f"{row['feasibility_penalty']:.4f}"
                            if check:
                                status["feasible"] = f"{row['validation_feasible']}/{row['validation_requests']}"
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
                    tqdm.write(f"{stage_name}: {action} best step {stopper.best_step}, "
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
                edge_inventory_counts=getattr(plan, "edge_inventory", None),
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

    @staticmethod
    def _accepted(candidates, candidate_filter):
        if candidate_filter is None:
            return np.ones(len(candidates), dtype=bool)
        if not candidates:
            return np.zeros(0, dtype=bool)
        accepted = np.asarray(candidate_filter([candidate.graph for candidate in candidates]))
        if accepted.shape != (len(candidates),) or accepted.dtype != np.bool_:
            raise ValueError("Candidate filter must return one Boolean per graph")
        return accepted

    def _refine_candidate(self, condition, best, candidate_filter=None, *, score=None):
        if not self.settings.generation.refine_rounds:
            return best
        if score is None:
            score = self._score(condition, [best])[0]
        for _ in range(self.settings.generation.refine_rounds):
            proposed = self._validate_candidate(self.refiner(condition, best), best.proposal)
            validator = getattr(self.decoder, "valid_graph", None)
            if (proposed is None or (callable(validator) and not validator(proposed.graph))
                    or not self._accepted([proposed], candidate_filter)[0]):
                break
            value = self._score(condition, [proposed])[0]
            if value >= score:
                break
            best, score = proposed, value
        return best

    def learn_from_experiments(
        self, conditions, replay_batches, *, settings=None, validation_batches=None,
        use_feasibility=None, candidate_filter=None, verifier=None, cached_examples=None,
        condition_observer=None, verbose=0,
    ):
        """Interleave learning from experiments with imitation, in place.

        Generate, refine and score graphs under supplied hypotheses; distil
        accepted outcomes alongside real examples. The conditions may be
        newly proposed, rather than tied to an observed graph. An independent
        verifier can judge actual outcomes. An optional condition_observer
        computes the achieved conditioning of verified graphs for supervision
        under realized conditions instead of approximate hypotheses.

        Use training-side raw conditions and a repeatable real replay factory
        yielding EncodedBatch objects in the fitted coordinates. Optional
        validation batches must be separate. The trained backbone alone is
        updated; graph head, inventory, encoder and reverse map remain fixed.
        See ExperimentalLearningSettings for the bounded teacher and student schedule.
        For matched student ablations, cached_examples can reuse a one-round
        verified teacher set from precisely the same starting checkpoint.
        """
        from nodefield.training.experimental_learning import learn_from_experiments
        return learn_from_experiments(self, conditions, replay_batches, settings=settings,
                       validation_batches=validation_batches, use_feasibility=use_feasibility,
                       candidate_filter=candidate_filter, verifier=verifier,
                       cached_examples=cached_examples, condition_observer=condition_observer, verbose=verbose)

    def optimize(
        self, seeds: nx.Graph | GraphCandidate | Iterable[nx.Graph | GraphCandidate], oracle: Callable, *,
        budget: int, maximize: bool = True, seed: int = 914, batch_size: int = 12,
        max_attempts: int | None = None, seed_scores: Sequence[float] | None = None,
        batch_oracle: bool = False, target_score: float | None = None,
        patience: int | None = None, min_delta: float = 0.,
        time_limit: float | None = None, settings: OptimizationSettings | None = None,
        use_feasibility: bool | None = None, candidate_filter: CandidateFilter | None = None,
        space: SearchSpace | None = None, verbose: int = 0,
    ) -> OptimizationResult:
        """Optimize an arbitrary scalar oracle on real graphs.

        Seeds can be NetworkX graphs or successful GraphCandidate results.
        `budget` caps oracle-scored graph instances, including distinct
        initial seeds unless their finite scores are supplied in
        `seed_scores`. The optional `batch_oracle` contract passes a list
        of graphs and expects one score per graph. Otherwise the oracle is
        called once per graph. Duplicates and infeasible graphs are never
        queried. Already-measured real seeds can explicitly bypass the learned
        support filter with settings.filter_seeds=False. Every result score
        comes from the oracle or seed_scores.

        The default policy combines persistent graph edits, surrogate-ranked
        screening and periodic conditional generation. `settings` is an
        OptimizationSettings object for advanced search control. Patience is
        measured in consecutive new oracle calls without improvement;
        stopping and the optional soft time_limit (seconds) are checked
        after each batch. Raw proposal attempts have
        their own hard cap. The model weights are never trained or changed.
        """
        from nodefield.optimization.search import optimize_graphs
        return optimize_graphs(self, seeds, oracle, budget=budget, maximize=maximize,
            seed=seed, batch_size=batch_size, max_attempts=max_attempts,
            seed_scores=seed_scores, batch_oracle=batch_oracle, target_score=target_score,
            patience=patience, min_delta=min_delta, time_limit=time_limit, settings=settings,
            use_feasibility=use_feasibility, candidate_filter=candidate_filter,
            space=space, verbose=verbose)

    def generate(self, conditions, *, seed=None, candidate_filter=None,
                 use_feasibility=None, feasibility_repair_budget=None) -> list[GraphCandidate | None]:
        """Decode, select and refine exactly one candidate per request."""
        candidate_filter = self._resolve_candidate_filter(candidate_filter, use_feasibility)
        q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        settings = self.settings.generation
        if settings.draws > 1 and self.scorer is None:
            raise ValueError("Multiple draws require an explicit candidate scorer")
        if settings.refine_rounds and (self.refiner is None or self.scorer is None):
            raise ValueError("Refinement requires a refiner and scorer")
        from nodefield.generation.feasibility_repair import FeasibilityRepair
        repair = FeasibilityRepair.resolve(self, feasibility_repair_budget, candidate_filter,
                                           settings.seed if seed is None else seed)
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
                candidate = repair.decode(proposal)
                if candidate is not None:
                    candidates[i].append(candidate)
        if candidate_filter is not None:
            flat = [candidate for pool in candidates for candidate in pool]
            keep = iter(repair.keep(flat))
            candidates = [repair.select(condition, pool, [next(keep) for _ in pool], limit=1)
                          for condition, pool in zip(q, candidates)]
        output = []
        for condition, pool in zip(q, candidates):
            if not pool:
                output.append(None)
                continue
            scores = self._score(condition, pool)
            i = int(np.argmin(scores))
            output.append(self._refine_candidate(condition, pool[i], candidate_filter, score=scores[i]))
        return output

    def generate_samples(self, condition, *, n_samples, max_attempts=None,
                         candidate_filter=None, deduplicator=None, use_feasibility=None,
                         deduplicate=None, seed=None, batch_size=64, proposal_draws=None,
                         feasibility_repair_budget=None, verbose=0) -> SampleResult:
        """Generate accepted samples for one condition, with a strict proposal cap.

        proposal_draws optionally overrides the oversampling multiplier per
        missing accepted sample; one avoids ranking surplus draws before an
        external oracle can score the returned graphs.
        Every valid decoded graph is tested by the optional Boolean filter.
        With feasibility_repair_budget > 0, rejected decoded graphs may be
        repaired using measured node-local violations before resampling.
        The budget caps additional scored edits per rejected proposal.
        If supplied, a request-local graph deduplicator rejects repeated final
        graphs within and across batches. Preserve feasible unique samples until
        the requested count is reached;
        when the final batch contains surplus, keep those scoring best against
        the condition. No threshold relaxation or infeasible fallback.
        """
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        if max_attempts is None:
            max_attempts = 10 * n_samples
        if (not isinstance(max_attempts, (int, np.integer)) or max_attempts < 1
                or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("max_attempts and batch_size must be positive integers")
        q = np.atleast_2d(np.asarray(condition, dtype=np.float32))
        if q.ndim != 2 or len(q) != 1:
            raise ValueError("generate_samples requires exactly one condition vector")
        settings = self.settings.generation
        draws = settings.draws if proposal_draws is None else proposal_draws
        if not isinstance(draws, (int, np.integer)) or draws < 1:
            raise ValueError("proposal_draws must be a positive integer")
        if settings.refine_rounds and (self.refiner is None or self.scorer is None):
            raise ValueError("Refinement requires a refiner and scorer")
        candidate_filter = self._resolve_candidate_filter(candidate_filter, use_feasibility, verbose=verbose)
        deduplicator = self._resolve_deduplicator(deduplicator, deduplicate)
        seed = settings.seed if seed is None else int(seed)
        from nodefield.generation.feasibility_repair import FeasibilityRepair
        repair = FeasibilityRepair.resolve(self, feasibility_repair_budget, candidate_filter, seed, verbose=verbose)
        result = []
        attempts = decoded = feasible = duplicates = 0
        from tqdm.auto import tqdm
        with tqdm(total=max_attempts, desc='Generate samples', unit='proposal', disable=not verbose) as progress:
            while len(result) < n_samples and attempts < max_attempts:
                missing = n_samples - len(result)
                count = min(batch_size, max_attempts-attempts, missing*draws)
                pool = []
                for proposal in self.propose(np.repeat(q, count, axis=0), seed=seed+attempts):
                    candidate = repair.decode(proposal)
                    if candidate is not None:
                        pool.append(candidate)
                attempts += count
                decoded += len(pool)
                accepted = repair.select(q[0], pool, repair.keep(pool), limit=missing)
                feasible += len(accepted)
                if deduplicator is not None:
                    # Deduplicate the final refined graph, not its initial proposal.
                    accepted = [self._refine_candidate(q[0], c, candidate_filter) for c in accepted]
                    if accepted:
                        deduplicator.fit([c.graph for c in result])
                        kept = deduplicator.filter([c.graph for c in accepted])
                        by_id = {id(c.graph): c for c in accepted}
                        duplicates += len(accepted) - len(kept)
                        accepted = [by_id[id(g)] for g in kept]
                if len(accepted) > missing:
                    order = np.argsort(self._score(q[0], accepted), kind="stable")[:missing]
                    accepted = [accepted[i] for i in order]
                if deduplicator is None:
                    accepted = [self._refine_candidate(q[0], c, candidate_filter) for c in accepted]
                result.extend(accepted)
                progress.update(count)
                if verbose:
                    progress.set_postfix(accepted=f'{len(result)}/{n_samples}', feasible=feasible,
                                         repaired=repair.repaired, duplicates=duplicates)
        return SampleResult(result, int(n_samples), int(max_attempts), attempts, decoded, feasible,
                            duplicates, deduplicator is not None, *repair.counts)


    def generate_population_samples(self, conditions, *, max_attempts_per_condition=10,
                                    batch_size=64, proposal_draws=None, seed=None,
                                    candidate_filter=None, deduplicator=None,
                                    use_feasibility=None, deduplicate=None, feasibility_repair_budget=None):
        """Draw one accepted graph per proposed condition in parallel batches.

        Each slot has its own strict raw-proposal budget; failed slots are
        returned as None, never reassigned silently. Surplus accepted graphs
        are ranked by the model's condition scorer, without an external oracle.
        Deduplication, if enabled, is shared across the returned population.
        """
        q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        settings = self.settings.generation
        draws = settings.draws if proposal_draws is None else proposal_draws
        for name, value in (("max_attempts_per_condition", max_attempts_per_condition),
                            ("batch_size", batch_size), ("proposal_draws", draws)):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if q.ndim != 2 or not len(q) or not np.isfinite(q).all():
            raise ValueError("Expected nonempty finite condition rows")
        if settings.refine_rounds and (self.refiner is None or self.scorer is None):
            raise ValueError("Refinement requires a refiner and scorer")
        candidate_filter = self._resolve_candidate_filter(candidate_filter, use_feasibility)
        deduper = self._resolve_deduplicator(deduplicator, deduplicate)
        seed = settings.seed if seed is None else int(seed)
        from nodefield.generation.feasibility_repair import FeasibilityRepair
        repair = FeasibilityRepair.resolve(self, feasibility_repair_budget, candidate_filter, seed)
        attempts = np.zeros(len(q), dtype=int)
        result = [None] * len(q)
        decoded = feasible = duplicates = 0
        while True:
            pending = [i for i, c in enumerate(result)
                       if c is None and attempts[i] < max_attempts_per_condition]
            if not pending:
                break
            slots = np.repeat(pending, np.minimum(draws, max_attempts_per_condition-attempts[pending]))
            pools = {i: [] for i in pending}
            for start in range(0, len(slots), batch_size):
                ids = slots[start:start+batch_size]
                proposals = self.propose(q[ids], seed=seed+int(attempts.sum()))
                np.add.at(attempts, ids, 1)
                pairs = [(i, repair.decode(p))
                         for i, p in zip(ids, proposals)]
                pairs = [(i, c) for i, c in pairs if c is not None]
                decoded += len(pairs)
                keep = repair.keep([c for _, c in pairs])
                rejected = {i: [] for i in pending}
                for (i, c), accepted in zip(pairs, keep):
                    if accepted:
                        feasible += 1
                        pools[i].append(self._refine_candidate(q[i], c, candidate_filter))
                    elif repair.budget:
                        rejected[i].append(c)
                for i, pool in rejected.items():
                    if pool and not pools[i]:
                        repaired = repair.select(q[i], pool, [False]*len(pool), limit=1)
                        feasible += len(repaired)
                        pools[i].extend(self._refine_candidate(q[i], c, candidate_filter) for c in repaired)
            for i in pending:
                pool = pools[i]
                if not pool:
                    continue
                if deduper is not None:
                    deduper.fit([c.graph for c in result if c is not None])
                    kept = deduper.filter([c.graph for c in pool])
                    by_id = {id(c.graph): c for c in pool}
                    duplicates += len(pool)-len(kept)
                    pool = [by_id[id(g)] for g in kept]
                if pool:
                    result[i] = pool[int(np.argmin(self._score(q[i], pool)))] if len(pool)>1 else pool[0]
        return PopulationSampleResult(tuple(result), attempts, decoded, feasible, duplicates, *repair.counts)
