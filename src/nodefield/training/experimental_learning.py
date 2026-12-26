"""Learning from experimentation interleaved with imitation of observed graphs.

Teacher search, public contracts, encoding and student losses are separated
from orchestration and from the ordinary inference pipeline.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
import hashlib
import time

import numpy as np
import torch

from nodefield.contracts import EncodedBatch
from nodefield.training.loss import joint_training_loss
from nodefield.training.experimental_learning_types import (
    ExperimentalLearningSettings, ExperimentalExample, ExperimentalRound, ExperimentalLearningResult,
)
from nodefield.training.experimental_learning_teacher import _teacher_examples, _reuse_teachers
from nodefield.training.experimental_learning_alignment import align_teacher_targets
from nodefield.training.experimental_learning_student import (
    encode_teacher_batch, _fit_student, matched_preference_loss,
)

# Public contracts and shared student/teacher operations.
__all__ = [
    "ExperimentalLearningSettings", "ExperimentalExample", "ExperimentalRound", "ExperimentalLearningResult",
    "encode_teacher_batch", "matched_preference_loss", "learn_from_experiments",
]


def _backbone_digest(model):
    """Bind a cached teacher set to the exact source proposer state."""
    h = hashlib.sha256()
    for name, value in model.backbone.state_dict().items():
        data = value.detach().cpu().contiguous()
        h.update(f"{name}:{data.dtype}:{tuple(data.shape)}".encode())
        h.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def learn_from_experiments(
    model, conditions, replay_batches: Callable[[], Iterable[EncodedBatch]], *,
    settings: ExperimentalLearningSettings | None = None,
    validation_batches: Callable[[], Iterable[EncodedBatch]] | None = None,
    use_feasibility=None, candidate_filter=None, verifier=None, cached_examples=None,
    condition_observer=None, verbose=0,
) -> ExperimentalLearningResult:
    """Distil verified experimental outcomes alongside real imitation examples.

    Conditions must be training-side raw hypotheses (observed or new).
    Callers choose exploratory conditions and own the holdout
    partition. The normal scorer drives the teacher by default. A supplied
    verifier is then a second independent graph-level acceptance gate.
    Explicitly setting teacher_objective="verifier" makes the external
    oracle the teacher's search/ranking objective instead; ordinary scorer
    errors are still reported. Validation uses the supervised criterion on
    separate real examples; the pre-round checkpoint is eligible for
    restoration. The only parameters optimized are the backbone.

    `cached_examples` optionally reuses the ordered examples from a previous
    single-round teacher run on the *same frozen starting model*. All
    previously accepted pairs are re-scored and re-filtered; stronger
    acceptance thresholds may discard pairs but cannot promote rejected
    pairs. This is intended for matched student-only ablations and avoids
    repeating expensive teacher search. Reusing stale teachers in a new
    on-policy round would violate the procedure, so cached use is one round.
    """
    settings = settings or ExperimentalLearningSettings()
    if not isinstance(settings, ExperimentalLearningSettings):
        raise TypeError("settings must be ExperimentalLearningSettings")
    if settings.achieved_fraction and settings.replay_fraction < 1 and not callable(condition_observer):
        raise ValueError("Achieved-condition learning requires an external condition_observer")
    if not callable(replay_batches):
        raise TypeError("Pass a repeatable real replay batch factory")
    if settings.patience is not None and validation_batches is None:
        raise ValueError("Experimental learning patience requires independent validation_batches")
    if verifier is not None and not callable(verifier):
        raise TypeError("verifier must be a graph-level candidate scorer")
    if settings.feasibility_guidance is not None and verifier is not None and settings.teacher_objective != "verifier":
        raise ValueError("For feasibility guidance with an external verifier, set teacher_objective='verifier'")
    if settings.teacher_objective == "verifier" and verifier is None and settings.replay_fraction < 1:
        raise ValueError("teacher_objective='verifier' requires an external verifier")
    if cached_examples is not None:
        if settings.rounds != 1 or settings.replay_fraction == 1:
            raise ValueError("Cached teachers are only available for a single mixed-student round")
        cached_examples = tuple(cached_examples)
    q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
    if q.ndim != 2 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Expected nonempty finite training condition rows")
    if q.shape[1] != model.backbone.config["q_dim"]:
        raise ValueError("Experimental learning condition dimension differs from the fitted backbone")
    if settings.replay_fraction < 1:
        if settings.teacher_relabel_nodes and model.backbone.n_types != 1:
            raise ValueError("Teacher node relabels require untyped proposal slots to preserve inferred type inventories")
        if model.scorer is None:
            raise ValueError("Experimental learning requires a fitted actual-graph condition scorer")
        if not callable(getattr(model.domain_adapter, "encode_generated", None)):
            raise ValueError("Experimental learning requires a fitted generated-graph encoder")
        if model.settings.generation.refine_rounds and model.refiner is None:
            raise ValueError("Configured graph refinement requires a refiner")
        guidance = settings.feasibility_guidance
        if guidance is not None:
            estimator = model.ensure_feasibility(verbose=verbose)
            if not callable(getattr(estimator, "node_violations", None)):
                raise ValueError("Feasibility guidance requires per-node violation diagnostics")
        gate = model._resolve_candidate_filter(candidate_filter, use_feasibility, verbose=verbose)
    else:
        gate = None
    frozen = [m for m in (model.head, model.context, model.head_transform) if isinstance(m, torch.nn.Module)]
    # Parent Module.training and child training flags need not be equal.
    # Restoring a parent via train(True) recursively would turn a fitted
    # (eval-mode) reverse estimator back into training mode.
    modes = [(sub, sub.training) for m in frozen for sub in m.modules()]
    flags = [(p, p.requires_grad) for m in frozen for p in m.parameters()]
    all_rounds, examples, history = [], [], []
    try:
        for m in frozen:
            m.eval().requires_grad_(False)
        for round_no in range(1, settings.rounds + 1):
            tick = time.perf_counter()
            if cached_examples is not None:
                digest = _backbone_digest(model)
                if any(getattr(row, "source_digest", None) not in (None, digest) for row in cached_examples):
                    raise ValueError("Cached teacher source differs from the current fitted backbone")
                current = _reuse_teachers(model, q, cached_examples, settings, gate, verifier)
            elif settings.replay_fraction < 1:
                digest = _backbone_digest(model)
                current = [replace(row, source_digest=digest) for row in
                           _teacher_examples(model, q, settings, round_no, gate, verifier, verbose)]
            else:
                current = []
            accepted = [row for row in current if row.accepted]
            # Re-encode actual teacher graphs only after acceptance. On-policy
            # examples are regenerated each round; stale teachers are not
            # silently retained as if they had been verified against a new model.
            training_records = accepted
            achieved_n = 0
            if accepted and settings.achieved_fraction:
                # Acceptance is evaluated at the original hypothesis. Only
                # the subsequent supervised condition changes; the externally
                # observed state is required, not the generator's own guess.
                achieved_n = round(len(accepted) * settings.achieved_fraction)
                rng = np.random.default_rng(settings.seed + round_no * 101)
                indices = rng.choice(len(accepted), achieved_n, replace=False)
                training_records = list(accepted)
                if achieved_n:
                    observed = np.asarray(condition_observer(
                        [accepted[int(i)].final.graph.copy() for i in indices]
                    ), dtype=np.float32)
                    if observed.shape != (achieved_n, q.shape[1]) or not np.isfinite(observed).all():
                        raise ValueError("Condition observer must return finite raw conditions for each graph")
                    replacement = {}
                    for i, value in zip(indices, observed):
                        original = accepted[int(i)]
                        training_records[int(i)] = replace(original, condition=value.copy())
                        replacement[original.query] = value.copy()
                    current = [replace(row, training_condition=replacement.get(row.query, row.condition).copy())
                               if row.accepted else row for row in current]
            actual_teacher = encode_teacher_batch(model, training_records) if accepted else None
            teacher, alignment = align_teacher_targets(model, actual_teacher, settings) if (
                actual_teacher is not None and settings.teacher_alignment_steps
            ) else (actual_teacher, None)
            negative = encode_teacher_batch(model, accepted, initial=True) if (
                accepted and (settings.preference_weight or settings.local_preference_weight)
            ) else None
            negative_weights = None
            if negative is not None and settings.local_preference_weight:
                # The domain encoder and node diagnostic both preserve the
                # source graph's node ordering. Carry the measured risk through
                # matching when computing the preference loss.
                diagnostics = model.ensure_feasibility().node_violations([r.initial.graph for r in accepted])
                weights = np.zeros(tuple(negative.labels.shape), dtype=np.float32)
                for i, value in enumerate(diagnostics):
                    value = np.asarray(value)
                    if value.ndim == 2:
                        value = value.sum(axis=1)
                    if value.ndim != 1 or not np.isfinite(value).all() or np.any(value < 0):
                        raise ValueError("Local diagnostics must be finite, nonnegative and node-aligned")
                    if len(value) != int(negative.node_counts[i]):
                        raise ValueError("Local diagnostics and training rows differ")
                    weights[i, :len(value)] = value
                negative_weights = torch.as_tensor(weights, device=model.device)
            teacher_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            steps, before, after, best_step, restored = _fit_student(
                model, teacher, negative, replay_batches, validation_batches, settings, round_no, verbose,
                preference_positive=actual_teacher if alignment is not None else None,
                negative_weights=negative_weights,
                loss_fn=joint_training_loss,
            )
            paired = [row for row in current if row.initial is not None]
            all_rounds.append(ExperimentalRound(
                round_no, len(current), len(paired), len(accepted),
                float(np.mean([r.initial_error for r in paired])) if paired else None,
                float(np.mean([r.final_error for r in paired])) if paired else None,
                len(steps), tuple(row["loss"] for row in steps), before, after, best_step, restored,
                sum(r.teacher_attempts for r in current), sum(r.teacher_graph_evaluations for r in current),
                sum(r.verifier_evaluations for r in current), cached_examples is not None,
                teacher_seconds, time.perf_counter() - tick,
                alignment_initial_graph_loss=None if alignment is None else alignment.initial_graph_loss,
                alignment_final_graph_loss=None if alignment is None else alignment.final_graph_loss,
                alignment_rms_shift=None if alignment is None else alignment.rms_shift,
                teacher_objective=settings.teacher_objective,
                readout_evaluations=sum(r.readout_evaluations for r in current),
                achieved_examples=achieved_n,
            ))
            examples.extend(current)
            history.extend(steps)
    finally:
        model.backbone.eval()
        for module, mode in modes:
            module.training = mode
        for p, flag in flags:
            p.requires_grad_(flag)
    return ExperimentalLearningResult(tuple(all_rounds), tuple(examples), tuple(history))
