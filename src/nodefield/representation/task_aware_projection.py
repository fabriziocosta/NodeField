"""Supervised refinement of a shared linear node/graph projection."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nodefield.reconstruction.typed_graph_head import TypedGraphHead, typed_loss


def refine_joint_projection(root_rows, examples, initial_components, config, *,
                            n_labels, n_edge_types, graph_weight=.5, steps=500):
    """Fit one shared subspace using actual typed graph reconstruction.

    Train a temporary decoder and a linear encoder on training graphs only.
    The tied linear reconstruction loss preserves both node and graph
    descriptors; an orthogonality penalty keeps the encoder well-conditioned.
    Return an orthonormal basis for the learned subspace, so the downstream
    model can refit its scaler and retain the exact linear sum identity.
    The temporary decoder is discarded, isolating the representation change.
    """
    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    sizes = np.array([len(c.atoms) for c in examples])
    offsets = np.r_[0, np.cumsum(sizes)]
    q_raw = np.stack([np.asarray(root_rows[a:b].sum(0)).ravel()
                      for a, b in zip(offsets[:-1], offsets[1:])]).astype(np.float32)
    q_scale = np.maximum(1, np.max(np.abs(q_raw), axis=0))
    initial = np.asarray(initial_components, np.float32)
    z0 = root_rows @ initial.T
    mean = torch.as_tensor(z0.mean(0), device=device, dtype=torch.float32)
    scale = torch.as_tensor(np.maximum(z0.std(0), 1e-5), device=device, dtype=torch.float32)
    basis = nn.Parameter(torch.as_tensor(initial.copy(), device=device))
    dimension, raw_dim = initial.shape
    head = TypedGraphHead(dimension, raw_dim, hidden_dim=config.width,
                          layers=max(1, config.layers-1), heads=config.heads,
                          n_labels=n_labels, n_edge_types=n_edge_types,
                          max_degree=min(config.capacity-1, 12)).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [basis], "lr": 2e-4, "weight_decay": 0.},
        {"params": head.parameters(), "lr": 1e-3},
    ])
    eye = torch.eye(dimension, device=device)
    for step in range(steps):
        ix = rng.choice(len(examples), min(config.batch_size, len(examples)), replace=False)
        width = int(sizes[ix].max())
        x = np.zeros((len(ix), width, raw_dim), np.float32)
        labels = np.zeros((len(ix), width), np.int64)
        adjacency = np.zeros((len(ix), width, width), np.int64)
        for j, i in enumerate(ix):
            n = sizes[i]
            x[j, :n] = root_rows[offsets[i]:offsets[i+1]].toarray()
            labels[j, :n] = examples[i].atoms
            adjacency[j, :n, :n] = examples[i].adjacency
        def tensor(v):
            return torch.as_tensor(v, device=device)
        x, q = tensor(x), tensor(q_raw[ix])
        mask = torch.arange(width, device=device)[None] < tensor(sizes[ix])[:, None]
        z = x @ basis.T
        head_loss = typed_loss(head, (z-mean)/scale, tensor(q_raw[ix]/q_scale),
                               mask, tensor(labels), tensor(adjacency))
        node_error = (x-z@basis).square().sum() / x.square().sum().clamp_min(1.)
        graph_error = (q-(q@basis.T)@basis).square().sum() / q.square().sum().clamp_min(1.)
        orthogonal = (basis@basis.T-eye).square().sum() / dimension
        loss = head_loss + (1-graph_weight)*node_error + graph_weight*graph_error + orthogonal
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([basis, *head.parameters()], 2.)
        optimizer.step()
        if (step+1) % max(1, steps//4) == 0:
            print(f"Joint projection {step+1}/{steps}: decoder={float(head_loss.detach()):.4f}, "
                  f"node={float(node_error.detach()):.4f}, graph={float(graph_error.detach()):.4f}", flush=True)
    orthonormal, _ = np.linalg.qr(basis.detach().cpu().numpy().T)
    return orthonormal.T
