"""Decoder-aligned latent targets for verified teacher graphs (optional)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from nodefield.generation.joint_set import graph_balanced_mse, project_root_sum
from nodefield.reconstruction.typed_graph_head import typed_loss
from nodefield.training.experimental_learning_student import _batch_to


@dataclass(frozen=True)
class AlignmentReport:
    initial_graph_loss: float
    final_graph_loss: float
    rms_shift: float


def _align_batch(model, batch, settings):
    """Optimize teacher rows, not decoder parameters, then retain best iterate.

    Starting coordinates are exactly the actual graph encoding (or its
    nearest affine sum-conserving projection). The target graph itself is
    fixed. Each graph's shift is bounded in fitted feature coordinates.
    """
    x = batch.nodes.detach()
    mask = batch.mask
    valid = mask[..., None]
    use_sum = model.context is not None and model.context.mode == "sum"

    def project(z):
        z = z * valid
        return project_root_sum(z, mask, batch.goal, model.backbone.local_dim) if use_sum else z

    origin = project(x).detach()

    def constrain(z):
        z = project(z)
        shift = (z - origin) * valid
        rms = (shift.square().sum((1, 2)) / (mask.sum(1) * z.shape[-1])).clamp_min(1e-12).sqrt()
        scale = (settings.teacher_alignment_radius / rms).clamp_max(1.0)
        return project(origin + shift * scale[:, None, None])

    def objective(z):
        transformed = z if model.head_transform is None else model.head_transform(z)
        graph = typed_loss(model.head, transformed, batch.q, mask, batch.labels, batch.adjacency)
        anchor = graph_balanced_mse(z, x, mask)
        return graph + settings.teacher_alignment_anchor * anchor, graph

    with torch.no_grad():
        best_loss, initial_graph = objective(origin)
        best_loss = float(best_loss.detach().cpu())
        initial_graph = float(initial_graph.detach().cpu())
        best_graph = initial_graph
        best = origin.clone()
    z = torch.nn.Parameter(origin.clone())
    optimizer = torch.optim.Adam([z], lr=settings.teacher_alignment_lr)
    for _ in range(settings.teacher_alignment_steps):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective(constrain(z))
        gradient, = torch.autograd.grad(loss, z)
        # Leave head/context parameters and their accumulated gradients alone.
        z.grad = gradient
        optimizer.step()
        with torch.no_grad():
            z.copy_(constrain(z))
            loss, graph = objective(z)
            value, graph_value = float(loss.detach().cpu()), float(graph.detach().cpu())
            # The realizability signal must improve; retain a best feasible
            # latent iterate so the optional teacher alignment cannot make
            # the graph-head target worse.
            if value < best_loss and graph_value <= best_graph:
                best_loss, best_graph, best = value, graph_value, z.detach().clone()
    rms_shift = float(((best - origin).square().sum((1, 2)) /
                       (mask.sum(1) * best.shape[-1])).sqrt().mean().cpu())
    return best, AlignmentReport(initial_graph, best_graph, rms_shift)


def align_teacher_targets(model, teacher, settings):
    """Bounded, batched realization alignment in the fitted coordinates.

    The returned batch keeps original q, labels, adjacency, counts and slot
    inventory untouched. A positive alignment radius caps per-graph RMS
    shift from the sum-constrained starting point. This is a latent teaching
    ablation, not additional evidence that the actual graph meets q.
    """
    if not settings.teacher_alignment_steps:
        return teacher, None
    model.head.eval()
    if isinstance(model.head_transform, torch.nn.Module):
        model.head_transform.eval()
    values = teacher.nodes.clone()
    initial = final = shift = 0.0
    n = len(values)
    for start in range(0, n, settings.batch_size):
        ids = list(range(start, min(n, start + settings.batch_size)))
        batch = _batch_to(teacher, model.device, ids)
        aligned, report = _align_batch(model, batch, settings)
        # Width is cropped to the active subbatch; the remaining padding is
        # fixed zero in the cached EncodedBatch.
        values[start:start + len(ids), :aligned.shape[1]] = aligned
        initial += report.initial_graph_loss * len(ids)
        final += report.final_graph_loss * len(ids)
        shift += report.rms_shift * len(ids)
    return replace(teacher, nodes=values), AlignmentReport(initial / n, final / n, shift / n)
