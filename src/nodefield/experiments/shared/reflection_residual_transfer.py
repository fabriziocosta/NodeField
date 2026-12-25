"""Experimental residual transfer of a verified graph correction.

The ordinary reflection target is the actual re-embedded teacher graph.
This ablation instead asks the initial proposal to move in the direction
implied by the verified graph change while retaining its latent coordinates:
z_target = z_initial + beta * (E(g_corrected) - E(g_initial)).
Each actual set is independently permutation-matched to z_initial. The
corrected graph's labels and adjacency follow that alignment.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np
import torch

from nodefield import ExperimentalLearningResult, ExperimentalRound
from nodefield.generation.joint_set import project_root_sum
from nodefield.training.node_matching import align_node_sets
from nodefield.training.experimental_learning import _backbone_digest, encode_teacher_batch, _fit_student
from nodefield.training.experimental_learning_teacher import _reuse_teachers


@dataclass(frozen=True)
class TransferDiagnostics:
    beta: float
    correction_rms: float
    target_shift_rms: float


def transfer_correction(proposal, initial, improved, *, beta=.5, type_weight=0.,
                        enforce_sum=False, local_dim=None):
    """Return aligned corrected targets and mean graph-balanced RMS shifts."""
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("Residual transfer beta must lie in [0,1]")
    if (not torch.equal(initial.q, improved.q)
            or not torch.equal(initial.node_counts, improved.node_counts)
            or not torch.equal(initial.edge_counts, improved.edge_counts)
            or not torch.equal(initial.inventory, improved.inventory)
            or not torch.equal(initial.slots, improved.slots)
            or initial.nodes.shape != improved.nodes.shape
            or proposal.shape != improved.nodes.shape
            or not torch.isfinite(proposal).all()):
        raise ValueError("Residual pairs must share the original condition, inventory and finite coordinates")

    def aligned(batch, labels=None):
        return align_node_sets(
            proposal, batch.nodes, batch.labels if labels is None else labels,
            batch.adjacency, batch.slots, batch.node_counts, type_weight,
            target_groups=batch.target_groups,
        )

    original, _, _ = aligned(initial)
    corrected, labels, adjacency = aligned(improved)
    groups = None
    if improved.target_groups is not None:
        _, groups, _ = aligned(improved, labels=improved.target_groups)
    mask = improved.mask
    delta = (corrected - original) * mask[..., None]
    target = (proposal + beta * delta) * mask[..., None]
    if enforce_sum:
        if improved.goal is None or local_dim is None:
            raise ValueError("Sum-preserving residual transfer requires the additive goal and local dimension")
        target = project_root_sum(target, mask, improved.goal, local_dim)

    def rms(value):
        return float((value.square().sum((1, 2)) / (mask.sum(1) * value.shape[-1])).sqrt().mean().cpu())

    report = TransferDiagnostics(float(beta), rms(delta), rms((target - proposal) * mask[..., None]))
    return replace(improved, nodes=target, labels=labels, adjacency=adjacency, target_groups=groups), report


def residual_teacher_batch(model, examples, *, beta=.5):
    """Construct actual graph correction pairs in the proposal's slot frame."""
    initial = encode_teacher_batch(model, examples, initial=True)
    improved = encode_teacher_batch(model, examples)
    proposal = torch.zeros_like(improved.nodes)
    for i, row in enumerate(examples):
        values = np.asarray(row.initial.proposal.nodes)
        count = int(improved.node_counts[i])
        if values.shape != (count, improved.nodes.shape[-1]):
            raise ValueError("Initial proposal vectors do not align with the fitted teacher graph")
        proposal[i, :count] = torch.as_tensor(values, device=proposal.device, dtype=proposal.dtype)
    target, report = transfer_correction(
        proposal, initial, improved, beta=beta,
        type_weight=model.settings.training.type_weight,
        enforce_sum=model.context is not None and model.context.mode == "sum",
        local_dim=model.backbone.local_dim,
    )
    return target, initial, improved, report


def fit_residual_transfer(model, conditions, cached_examples, replay_batches, *,
                          settings, beta=.5, validation_batches=None, use_feasibility=None,
                          candidate_filter=None, verifier=None, verbose=0):
    """One matched student-only ablation using the same verified teacher cache.

    This experiment does not alter the public reflection method or collect a
    new teacher. Its only changed target is the verified residual transfer.
    Original readout/independent verification gates and source digest are
    respected. The frozen head/context and real replay schedule are unchanged.
    """
    if settings.rounds != 1 or settings.replay_fraction >= 1 or settings.teacher_alignment_steps:
        raise ValueError("Residual transfer needs a single mixed round, without decoder-alignment ablation")
    if settings.teacher_objective == "verifier" and verifier is None:
        raise ValueError("Reuse the original teacher verifier")
    conditions = np.asarray(conditions, dtype=np.float32)
    digest = _backbone_digest(model)
    if any(getattr(row, "source_digest", None) not in (None, digest) for row in cached_examples):
        raise ValueError("Cached teacher source differs from the current fitted backbone")
    frozen = [m for m in (model.head, model.context, model.head_transform) if isinstance(m, torch.nn.Module)]
    modes = [(sub, sub.training) for m in frozen for sub in m.modules()]
    flags = [(p, p.requires_grad) for m in frozen for p in m.parameters()]
    gate = model._resolve_candidate_filter(candidate_filter, use_feasibility, verbose=verbose)
    try:
        for m in frozen:
            m.eval().requires_grad_(False)
        start = time.perf_counter()
        rows = _reuse_teachers(model, conditions, cached_examples, settings, gate, verifier)
        accepted = [r for r in rows if r.accepted]
        actual = residual_teacher_batch(model, accepted, beta=beta) if accepted else (None, None, None, None)
        target, initial, positive, transfer = actual
        teacher_seconds = time.perf_counter() - start
        start = time.perf_counter()
        history, before, after, best, restored = _fit_student(
            model, target, initial, replay_batches, validation_batches, settings, 1, verbose,
            preference_positive=positive,
        )
        if transfer is not None:
            for row in history:
                row.update(residual_beta=transfer.beta, residual_correction_rms=transfer.correction_rms,
                           residual_target_shift_rms=transfer.target_shift_rms)
        paired = [r for r in rows if r.initial is not None]
        round_summary = ExperimentalRound(
            round=1, requested=len(rows), decoded=len(paired), accepted=len(accepted),
            mean_initial_error=float(np.mean([r.initial_error for r in paired])) if paired else None,
            mean_final_error=float(np.mean([r.final_error for r in paired])) if paired else None,
            optimizer_steps=len(history), losses=tuple(r["loss"] for r in history),
            validation_before=before, validation_after=after, best_step=best, restored_best=restored,
            teacher_attempts=sum(r.teacher_attempts for r in rows),
            teacher_graph_evaluations=sum(r.teacher_graph_evaluations for r in rows),
            verifier_evaluations=sum(r.verifier_evaluations for r in rows), cached_teacher=True,
            teacher_seconds=teacher_seconds, training_seconds=time.perf_counter() - start,
            teacher_objective=settings.teacher_objective, readout_evaluations=sum(r.readout_evaluations for r in rows),
        )
        return ExperimentalLearningResult((round_summary,), tuple(rows), tuple(history))
    finally:
        model.backbone.eval()
        for module, mode in modes:
            module.training = mode
        for p, flag in flags:
            p.requires_grad_(flag)


def run_residual_validation(model_path, source_report, teacher_cache, output, *, save_dir,
                            betas=(.5, 1.), settings_arm="reflective_quality", verbose=0):
    """Repeat matched cached-teacher continuations on validation only."""
    from dataclasses import asdict
    from pathlib import Path
    from nodefield.utils.artifact_io import load_trusted_artifact
    from nodefield import NodeField, ExperimentalLearningSettings
    from .reflection_study_data import ReflectionStudySettings, prepare_data
    from .reflection_study_evaluation import (
        load_report, evaluate_stages, summarize, _write_json, _teacher_diagnostics,
    )

    # The input report is an existing development protocol. Read its settings,
    # not its test results, and never modify it or the held-out selection.
    protocol = load_report(source_report)
    settings = ReflectionStudySettings(**protocol["settings"])
    cfg = ExperimentalLearningSettings(**protocol["training"][settings_arm]["settings"])
    data = prepare_data(model_path, settings=settings)
    with Path(teacher_cache).open("rb") as stream:
        # Our own previously saved teacher cache for the identical checkpoint.
        cached = load_trusted_artifact(stream)
    result = dict(domain=data.domain, checkpoint=data.model_path.name, source_settings_arm=settings_arm,
                  settings=asdict(settings), training={}, evaluations={}, validation_only=True)
    for beta in betas:
        arm = f"reflective_residual_{beta:g}".replace(".", "p")
        model = NodeField.load(data.model_path, device=settings.device)
        start = time.perf_counter()
        fit = fit_residual_transfer(
            model, data.teacher_conditions, cached.examples,
            data.batches(model, batch_size=settings.batch_size, seed=settings.seed),
            settings=cfg, beta=beta, use_feasibility=settings.use_feasibility, verbose=verbose,
            validation_batches=data.batches(model, validation=True, batch_size=settings.batch_size),
        )
        wall = time.perf_counter() - start
        model.to(settings.generation_device)
        result["training"][arm] = dict(
            settings=asdict(cfg), beta=beta, wall_seconds=wall, statistics=fit.statistics,
            rounds=[asdict(r) for r in fit.rounds], history=list(fit.history),
            teacher=_teacher_diagnostics(model, data, fit),
        )
        result["evaluations"][arm] = [evaluate_stages(
            model, data, panel="validation", seed=settings.validation_seed,
            draws=settings.validation_draws, use_feasibility=settings.use_feasibility,
            workers=settings.evaluation_workers,
        )]
        model.save(Path(save_dir) / data.domain / f"{arm}.pkl")
        _write_json(output, result)
        print(summarize(result["evaluations"], data.domain).to_string(index=False), flush=True)
        del model
    return result


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--beta", type=float, action="append")
    parser.add_argument("--settings-arm", default="reflective_quality")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run_residual_validation(
        args.checkpoint, args.source_report, args.teacher_cache, args.output,
        save_dir=args.save_dir, betas=tuple(args.beta or (.5, 1.)),
        settings_arm=args.settings_arm, verbose=int(args.verbose),
    )


if __name__ == "__main__":
    main()
