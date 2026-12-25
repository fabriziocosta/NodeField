"""Optional sequential mixture proposal followed by the shared joint field.

Only the proposal is sequential. The Transformer field jointly revises every
seed node and uses the same masked graph-balanced training loss and decoder.
The mixture is pretrained on real node sets and frozen; no target nodes enter
the sampled initialization. Transient condition-only training caches avoid
repeating the autoregressive sampling on every optimizer update.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nodefield.generation.joint_set import ConditionalJointSet, project_root_sum
from nodefield.context.context_reconstruction import context_mode


def mixture_condition(q, n, e, counts):
    """Same externally planned inventory and normalized q as the joint field."""
    size = n.to(q.dtype).clamp_min(1)
    return torch.cat((q, counts / size[:, None], (e / size)[:, None]), dim=-1)


class MixtureInitializedField(ConditionalJointSet):
    """Joint residual field whose initial nodes come from a frozen set proposer."""

    def __init__(self, mixture, *, independent=False, **config):
        super().__init__(**config)
        self.mixture = mixture.eval().requires_grad_(False)
        self.independent = independent
        self.initial_projection = nn.Linear(self.node_dim, self.config["width"])
        self._proposal_cache = None

    def _keys(self, condition, n):
        return [(row.tobytes(), int(size)) for row, size in
                zip(condition.detach().cpu().numpy(), n.detach().cpu().numpy())]

    @torch.no_grad()
    def _initial(self, condition, n, width):
        if self._proposal_cache is None:
            return self.mixture.sample(condition, n, capacity=width,
                                       independent=self.independent).embeddings
        keys = self._keys(condition, n)
        missing = [i for i, key in enumerate(keys) if key not in self._proposal_cache]
        if missing:
            idx = torch.as_tensor(missing, device=condition.device)
            values = self.mixture.sample(condition[idx], n[idx], capacity=width,
                                         independent=self.independent).embeddings.cpu().numpy()
            for i, z in zip(missing, values):
                self._proposal_cache[keys[i]] = z[:keys[i][1]].copy()
        output = np.zeros((len(keys), width, self.node_dim), dtype=np.float32)
        for i, key in enumerate(keys):
            output[i, :key[1]] = self._proposal_cache[key]
        return torch.as_tensor(output, device=condition.device, dtype=condition.dtype)

    def forward(self, q, goal, n, e, counts, slots, *, context_reconstruction=None):
        width = slots.shape[1]
        mask = torch.arange(width, device=q.device)[None] < n[:, None]
        additive_dim = self.node_dim - self.local_dim
        if goal is None:
            if additive_dim:
                raise ValueError("Missing additive goal")
            goal = q.new_zeros((len(q), 0))
        size = n.to(q.dtype)
        c = torch.cat((q, goal / size[:, None], counts / size[:, None],
                       size[:, None] / self.capacity, e[:, None] / (2*self.capacity)), dim=-1)
        initial = self._initial(mixture_condition(q, n, e, counts), n, width)
        h = self.context_norm(self.slot[None, :width] + self.atom(slots)
                              + self.condition(c)[:, None] + self.initial_projection(initial))
        h = self.self_attention(h, src_key_padding_mask=~mask)
        z = initial + self.output(h)
        mode = context_mode(self.context_reconstruction if context_reconstruction is None
                            else context_reconstruction, additive_dim)
        return project_root_sum(z, mask, goal if mode == "sum" else None, self.local_dim), mask
