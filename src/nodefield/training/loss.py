"""Shared permutation-invariant node-field training objectives."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from nodefield.contracts import EncodedBatch
from nodefield.settings import TrainingSettings
from nodefield.generation.joint_set import graph_balanced_mse
from nodefield.training.node_matching import align_node_sets
from nodefield.reconstruction.typed_graph_head import typed_loss

@dataclass(frozen=True)
class TrainingLoss:
    total: torch.Tensor
    node: torch.Tensor
    graph: torch.Tensor
    context: torch.Tensor
    nodes: torch.Tensor
    mask: torch.Tensor
    rollout: torch.Tensor | None = None
    rollout_context: torch.Tensor | None = None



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
        else ("none" if not settings.project_context else (None if context is None else context.mode))
    )
    flow_match = getattr(backbone, "flow_match", None)
    if callable(flow_match):
        # Train the velocity field at a random point along a matched
        # transport path. Use its terminal estimate for shared supervision.
        matched = flow_match(batch, type_weight=settings.type_weight, context_reconstruction=mode)
        z, mask, l, a, node = matched.endpoint, matched.mask, matched.labels, matched.adjacency, matched.loss
        if settings.graph_weight and getattr(settings,"endpoint_rematch",False):
            # The transport assignment belongs to the source/target path.
            # Graph supervision is allowed its own permutation-invariant
            # endpoint assignment when the predicted endpoint differs from
            # that original path. The velocity target is never changed.
            _, l, a = align_node_sets(
                z,batch.nodes,batch.labels,batch.adjacency,batch.slots,
                batch.node_counts,settings.type_weight,target_groups=batch.target_groups)

    else:
        z, mask = backbone(
            batch.q, batch.goal, batch.node_counts, batch.edge_counts,
            batch.inventory, batch.slots, context_reconstruction=mode,
        )
        x, l, a = align_node_sets(
            z, batch.nodes, batch.labels, batch.adjacency, batch.slots,
            batch.node_counts, settings.type_weight, target_groups=batch.target_groups,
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
    # The flow-matching terminal estimate sees a real target through the
    # interpolated state. An optional differentiable rollout instead starts
    # from the actual inference prior and takes its own velocity steps.
    # It receives only permutation-matched supervision after generation.
    # Keep the proper flow-matching objective; the rollout is auxiliary.
    rollout = zero
    rollout_context = zero
    rollout_weight = getattr(settings, "rollout_weight", 0.)
    rollout_context_weight = getattr(settings, "rollout_context_weight", 0.)
    if callable(flow_match) and (rollout_weight or rollout_context_weight):
        noise = None
        if not backbone.training:
            rng = torch.Generator(device="cpu").manual_seed(6197)
            noise = torch.randn((*batch.slots.shape, backbone.noise_dim),
                                generator=rng, dtype=batch.q.dtype).to(batch.q.device)
        sampled, sampled_mask = backbone.sample(
            batch.q, batch.goal, batch.node_counts, batch.edge_counts,
            batch.inventory, batch.slots, steps=getattr(settings, "rollout_steps", 2),
            solver="euler", noise=noise, context_reconstruction=mode,
        )
        if rollout_weight:
            target, labels, adjacency = align_node_sets(
                sampled, batch.nodes, batch.labels, batch.adjacency, batch.slots,
                batch.node_counts, settings.type_weight, target_groups=batch.target_groups,
            )
            rollout = graph_balanced_mse(sampled, target, sampled_mask)
            if settings.graph_weight:
                rollout = rollout + settings.graph_weight * typed_loss(
                    head, sampled if head_transform is None else head_transform(sampled),
                    batch.q, sampled_mask, labels, adjacency)
        if (settings.reverse_weight and rollout_weight) or rollout_context_weight:
            if context is None or batch.reverse_target is None:
                raise ValueError("Rollout context feedback needs a fitted reverse map and target")
            rollout_context = context.loss(sampled, sampled_mask, batch.reverse_target)
            rollout = rollout + settings.reverse_weight * rollout_context
    return TrainingLoss(
        node + settings.graph_weight * graph + settings.reverse_weight * reverse
        + rollout_weight * rollout + rollout_context_weight * rollout_context,
        node,
        graph,
        reverse,
        z,
        mask,
        rollout,
        rollout_context,
    )

