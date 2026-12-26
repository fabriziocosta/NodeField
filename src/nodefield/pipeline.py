"""Public conditional NodeField façade, independent of graph family."""
from __future__ import annotations
from collections.abc import Callable, Iterable, Sequence
import numpy as np
import torch
import networkx as nx
from nodefield.context.context_reconstruction import ContextReconstruction, ContextReconstructionSettings
from nodefield.contracts import (
    RequestPlan, NodeProposal, GraphCandidate, SampleResult, PopulationSampleResult,
    CandidateFilter, RequestPlanner, GraphDecoder, CandidateScorer, GraphRefiner, EncodedBatch,
)
from nodefield.settings import TrainingSettings, GenerationSettings, PipelineSettings
from nodefield.training.loss import TrainingLoss, joint_training_loss
from nodefield.training.feasibility_learning import FeasibilityLearningSettings
from nodefield.generation.joint_generation import predict_joint_packets
from nodefield.generation.joint_set import ConditionalJointSet
from nodefield.reconstruction.typed_graph_head import TypedGraphHead
from nodefield.optimization.types import OptimizationSettings, OptimizationResult, SearchSpace
from nodefield.training import fit as _fit
from nodefield.generation import sampling as _sampling
from nodefield import model_io as _model_io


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

    save = _model_io.save

    load = classmethod(_model_io.load)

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
        adapter = getattr(self, "domain_adapter", None)
        ensure = getattr(adapter, "ensure_feasibility", None)
        run = getattr(self, "_loaded_run", None)
        dataset = getattr(self, "_loaded_provenance", None)
        current = getattr(adapter, "feasibility_is_current", None)
        if estimator is not None and (not callable(current) or current(estimator)
                                      or run is None or dataset is None):
            return estimator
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

    fit = _fit.fit

    _stage_loss = _fit._stage_loss

    _validation_loss = _fit._validation_loss

    _fit_batches = _fit._fit_batches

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
            if proposed is None or not self._accepted([proposed], candidate_filter)[0]:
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

    generate = _sampling.generate

    generate_samples = _sampling.generate_samples


    generate_population_samples = _sampling.generate_population_samples
