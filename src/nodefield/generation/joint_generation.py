"""Generic condition-only node set and typed graph proposal inference."""

from __future__ import annotations
import numpy as np
import torch
from nodefield.generation.joint_set import slot_labels

from dataclasses import dataclass
import time
from collections.abc import Callable
from nodefield.context.context_reconstruction import ContextReconstruction, context_mode


@dataclass(frozen=True)
class InferenceBatch:
    nodes: torch.Tensor
    mask: torch.Tensor
    label_probabilities: torch.Tensor | None
    degrees: torch.Tensor | None
    edge_probabilities: torch.Tensor | None
    node_seconds: float
    head_seconds: float


@torch.no_grad()
def infer_joint_batch(
    backbone,
    head,
    q,
    n,
    e,
    counts,
    slots,
    goal=None,
    *,
    context_reconstruction=None,
    context_target=None,
    head_transform: Callable | None = None,
    use_upper=True,
    synchronize: Callable = lambda: None,
    latent_noise: float = 0.0,
    base_noise: torch.Tensor | None = None,
):
    """The single batched node-generation and typed-head execution path.

    q/goal use the fitted backbone's coordinates; the optional context target
    is supplied in the reverse estimator's own coordinates. Coordinate
    conversion for a pretrained head is an explicit adapter.
    """
    selected = context_mode(
        backbone.context_reconstruction
        if context_reconstruction is None
        else context_reconstruction,
        backbone.node_dim - backbone.local_dim,
    )
    if selected in ("linear", "nonlinear") and not isinstance(
        context_reconstruction, ContextReconstruction
    ):
        raise ValueError("Select a fitted ContextReconstruction object for learned inference")
    synchronize()
    start = time.perf_counter()
    noise_args = {} if base_noise is None else {"noise":base_noise}
    # MPS's no-grad scaled-dot-product attention does not support dropout.
    # During stochastic draws, use its differentiable attention path and
    # immediately discard the graph. This preserves the trained dropout
    # distribution rather than silently disabling it on Apple hardware.
    if q.device.type == "mps" and backbone.training:
        with torch.enable_grad():
            z, mask = backbone(q.detach().requires_grad_(True), goal, n, e, counts,
                               slots, context_reconstruction=selected, **noise_args)
        z = z.detach()
    else:
        z, mask = backbone(q, goal, n, e, counts, slots, context_reconstruction=selected, **noise_args)
    if latent_noise:
        if latent_noise < 0:
            raise ValueError("Node perturbation must be nonnegative")
        z = (z + torch.randn_like(z) * latent_noise) * mask[..., None]
        if selected == "sum":
            from nodefield.generation.joint_set import project_root_sum

            z = project_root_sum(z, mask, goal, backbone.local_dim)
    if selected in ("linear", "nonlinear"):
        if context_target is None:
            raise ValueError("Learned correction needs a context target")
        z = context_reconstruction.correct(z, mask, context_target)
    synchronize()
    node_seconds = time.perf_counter() - start
    if head is None:
        return InferenceBatch(z,mask,None,None,None,node_seconds,0.)
    start = time.perf_counter()
    head_nodes = z if head_transform is None else head_transform(z)
    labels, degrees, edges = head.predict(head_nodes, q, mask, use_upper=use_upper)
    synchronize()
    return InferenceBatch(
        z, mask, labels, degrees, edges, node_seconds, time.perf_counter() - start
    )


def _size_groups(n, utilization):
    """Greedy adjacent-size grouping with bounded quadratic padding overhead."""
    if not 0 < utilization <= 1:
        raise ValueError("Size-bucket utilization must be in (0, 1]")
    sizes, counts = np.unique(n,return_counts=True)
    groups=[]
    group=[]
    population=used=0
    for size,count in zip(sizes,counts):
        candidate_used=used+int(count)*int(size)**2
        candidate_population=population+int(count)
        if group and candidate_used < utilization*candidate_population*int(size)**2-1e-9:
            groups.append(group)
            group=[];population=used=0
        group.append(int(size))
        used+=int(count)*int(size)**2
        population+=int(count)
    if group:groups.append(group)
    return groups


@torch.no_grad()
def predict_joint_packets(
    backbone,
    head,
    condition,
    node_counts,
    edge_counts,
    *,
    condition_scale=None,
    inventory_counts=None,
    edge_inventory_counts=None,
    additive_goal=None,
    context_reconstruction=None,
    context_target=None,
    device="cpu",
    draw_seed=None,
    head_transform=None,
    latent_noise=0.0,
    draw_dropout=True,
    size_bucket_utilization=.8,
):
    """Generate packets from arbitrary q and an external graph-count adapter.

    Optional type counts are learned/provided by the caller. Omitting them
    supplies neutral, untyped slots. Likewise, an additive goal is only
    necessary for a backbone configured with an explicit additive subspace.
    The method does not know any graph family, label meaning or kernel.
    """
    q = np.asarray(condition, np.float32)
    n = np.asarray(node_counts, int)
    e = np.asarray(edge_counts, int)
    if not len(q):
        return []
    if (
        q.ndim != 2
        or n.shape != (len(q),)
        or e.shape != n.shape
        or n.min() < 1
        or n.max() > backbone.capacity
    ):
        raise ValueError("Condition requests and sizes must be aligned within capacity")
    if inventory_counts is None:
        counts = np.zeros((len(q), backbone.n_types), np.int64)
        counts[:, 0] = n
    else:
        counts = np.asarray(inventory_counts, int)
        if (
            counts.shape != (len(q), backbone.n_types)
            or (counts < 0).any()
            or not np.array_equal(counts.sum(1), n)
        ):
            raise ValueError("Inventory counts must be nonnegative and sum to each graph's size")
    edge_inventory = None
    if edge_inventory_counts is not None:
        if head is None:
            raise ValueError("Typed edge counts require a graph head")
        raw_inventory = np.asarray(edge_inventory_counts)
        if (raw_inventory.shape != (len(q), head.n_edge_types) or np.any(raw_inventory < 0)
                or not np.equal(raw_inventory, raw_inventory.astype(int)).all()
                or not np.array_equal(raw_inventory.sum(1), e)):
            raise ValueError("Edge-category counts must sum to requested edge counts")
        edge_inventory = raw_inventory.astype(int)
    d = torch.device(device)
    backbone.eval()
    if head is not None:
        head.eval()
    if draw_seed is not None:
        torch.manual_seed(draw_seed)
        if draw_dropout and not getattr(backbone, "stochastic_in_eval", False):
            backbone.train()
    scale = (
        torch.ones(q.shape[-1], device=d)
        if condition_scale is None
        else torch.as_tensor(condition_scale, device=d, dtype=torch.float32)
    )
    output = [None] * len(q)
    selected = context_mode(
        backbone.context_reconstruction
        if context_reconstruction is None
        else context_reconstruction,
        backbone.node_dim - backbone.local_dim,
    )
    if selected in ("linear", "nonlinear") and not isinstance(
        context_reconstruction, ContextReconstruction
    ):
        raise ValueError("Select a fitted ContextReconstruction object for learned inference")
    if context_target is not None and len(context_target) != len(q):
        raise ValueError("Context targets must align with queries")
    # A flow performs multiple velocity evaluations, so exact-size launches
    # can dominate for small nearby sizes. Batch nearby populations together
    # with a certified minimum active-pair utilization. Regression and post-
    # perturbed flows keep the established exact-size path.
    precompute_noise = getattr(backbone,"stochastic_in_eval",False) and not latent_noise
    groups = _size_groups(n,size_bucket_utilization if precompute_noise else 1.)
    indices = {int(size):np.flatnonzero(n==size) for size in np.unique(n)}
    noise = ({size: torch.randn((len(ix),size,backbone.noise_dim),device=d,dtype=torch.float32)
              for size,ix in indices.items()} if precompute_noise else {})
    for group in groups:
        size=max(group)
        ix=np.concatenate([indices[k] for k in group])
        initial_noise=(torch.cat([torch.nn.functional.pad(noise[k],(0,0,0,size-k)) for k in group])
                       if precompute_noise else None)
        qt = torch.as_tensor(q[ix], device=d) / scale
        nt = torch.as_tensor(n[ix], device=d, dtype=torch.long)
        et = torch.as_tensor(e[ix], device=d, dtype=torch.float32)
        ct = torch.as_tensor(counts[ix], device=d, dtype=torch.float32)
        st = torch.as_tensor(slot_labels(counts[ix], int(size)), device=d)
        goal = (
            None
            if additive_goal is None
            else torch.as_tensor(np.asarray(additive_goal)[ix], device=d, dtype=qt.dtype)
        )
        target = (
            None
            if selected not in ("linear", "nonlinear")
            else torch.as_tensor(
                np.asarray(q if context_target is None else context_target)[ix],
                device=d,
                dtype=qt.dtype,
            )
        )
        result = infer_joint_batch(
            backbone,
            head,
            qt,
            nt,
            et,
            ct,
            st,
            goal,
            context_reconstruction=context_reconstruction
            if isinstance(context_reconstruction, ContextReconstruction)
            else selected,
            context_target=target,
            head_transform=head_transform,
            latent_noise=latent_noise,
            base_noise=initial_noise,
        )
        z, a, degree, p = (
            result.nodes,
            result.label_probabilities,
            result.degrees,
            result.edge_probabilities,
        )
        for j, k in enumerate(ix):
            active=int(n[k])
            output[k] = dict(
                z=z[j, :active].cpu().numpy(),
                n=active,
                e=int(e[k]),
                q=q[k].copy(),
                counts=counts[k].copy(),
                edge_counts_by_type=None if edge_inventory is None else edge_inventory[k].copy(),
            )
            if head is not None:
                output[k].update(atom_prob=a[j,:active].cpu().numpy(),
                                 degree=degree[j,:active].cpu().numpy(),
                                 prob=p[j,:active,:active].cpu().numpy())
    backbone.eval()
    return output



def predict_joint_nodes(backbone,condition,node_counts,edge_counts,**kwargs):
    """Run the identical conditional node inference, without the graph head."""
    return [p["z"] for p in predict_joint_packets(backbone,None,condition,node_counts,edge_counts,**kwargs)]
