"""Orderless conditional mixture density for proposing node embeddings.

This is separate from the NodeField energy model. It learns conditional
densities of missing nodes, and samples one node at a time to retain
dependencies between nodes. The dictionary consists of learned Gaussian
prototypes in embedding space (so both direction and magnitude are modeled).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _random(op, *args, device, generator=None, **kwargs):
    """Draw on the generator's device (CPU works with CUDA/MPS tensors)."""
    source = device if generator is None else generator.device
    return op(*args, device=source, generator=generator, **kwargs).to(device)


def _categorical(weights, generator=None):
    source = weights.device if generator is None else generator.device
    return torch.multinomial(weights.to(source), 1, generator=generator).to(weights.device)


@dataclass
class NodeMixtureProposal:
    """Embeddings with an explicit mask; inactive positions are zero."""
    embeddings: torch.Tensor
    presence_mask: torch.Tensor

    def warm_start(self, noise_scale=0.0, *, generator=None):
        """Keep proposed active slots; fill inactive score-field slots with noise."""
        if not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError("noise_scale must be finite and nonnegative")
        noise = _random(torch.randn, self.embeddings.shape, device=self.embeddings.device,
                        dtype=self.embeddings.dtype, generator=generator)
        return torch.where(self.presence_mask[..., None],
                           self.embeddings + noise_scale * noise, noise)


class ConditionalMixtureProposal(nn.Module):
    """Permutation-invariant context Transformer and mixture density head.

    A query token carries the global graph condition and node counts. The
    other tokens represent visible nodes only. There are no position
    embeddings, and invisible entries cannot leak target information.
    All missing nodes therefore share a next-node distribution, as required
    for an exchangeable set. Sampling updates the context after every draw.
    """

    def __init__(
        self,
        embedding_dim: int,
        condition_dim: int,
        components: int = 32,
        hidden_dim: int = 64,
        layers: int = 2,
        heads: int = 4,
        min_scale: float = 0.02,
        max_scale: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        for name, v in (("embedding_dim", embedding_dim), ("condition_dim", condition_dim),
                        ("components", components), ("hidden_dim", hidden_dim),
                        ("layers", layers), ("heads", heads)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if components < 2 or hidden_dim % heads:
            raise ValueError("Require at least two components and hidden_dim divisible by heads")
        if not math.isfinite(min_scale) or not math.isfinite(max_scale) or not 0 < min_scale < max_scale:
            raise ValueError("Require finite 0 < min_scale < max_scale")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.embedding_dim = embedding_dim
        self.condition_dim = condition_dim
        self.components = components
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self._config = dict(embedding_dim=embedding_dim, condition_dim=condition_dim,
                            components=components, hidden_dim=hidden_dim, layers=layers,
                            heads=heads, min_scale=self.min_scale, max_scale=self.max_scale,
                            dropout=float(dropout))

        self.node_encoder = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.GELU(),
                                          nn.Linear(hidden_dim, hidden_dim))
        self.query_encoder = nn.Sequential(nn.Linear(condition_dim + 2, hidden_dim), nn.GELU(),
                                           nn.Linear(hidden_dim, hidden_dim))
        layer = nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 2,
                                           dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers,
                                                norm=nn.LayerNorm(hidden_dim),
                                                enable_nested_tensor=False)
        self.gate = nn.Linear(hidden_dim, components)
        self.centers = nn.Parameter(torch.randn(components, embedding_dim))
        # Scale is parameterized on a finite interval: stable likelihood even
        # for discrete-valued or nearly constant embedding coordinates.
        self.raw_scales = nn.Parameter(torch.zeros(components, embedding_dim))
        self.register_buffer("_initialized", torch.tensor(False))
        # Optional identity of the fitted NodeField scaler schema. Standalone
        # models have no bound schema (all zeros).
        self.register_buffer("scaler_signature", torch.zeros(32, dtype=torch.uint8))

    def get_config(self):
        """Constructor arguments for a portable state-dict checkpoint."""
        return dict(self._config)

    @property
    def scales(self):
        return self.min_scale + (self.max_scale - self.min_scale) * self.raw_scales.sigmoid()

    def _validate(self, embeddings, condition, visible, presence):
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.embedding_dim:
            raise ValueError("embeddings must be (batch, slots, embedding_dim)")
        b, n, _ = embeddings.shape
        if n < 1 or b < 1 or condition.shape != (b, self.condition_dim):
            raise ValueError("condition must be (batch, condition_dim) with nonempty batch/slots")
        if visible.shape != (b, n) or presence.shape != (b, n):
            raise ValueError("visible and presence must be (batch, slots)")
        if visible.dtype != torch.bool or presence.dtype != torch.bool:
            raise ValueError("visible and presence must be Boolean")
        if not (embeddings.device == condition.device == visible.device == presence.device):
            raise ValueError("All inputs must be on the same device")
        if torch.any(visible & ~presence):
            raise ValueError("Visible nodes must be present")
        if torch.any(presence.sum(1) == 0):
            raise ValueError("Every graph must have at least one present node")
        if not torch.isfinite(condition).all() or not torch.isfinite(embeddings[visible]).all():
            raise ValueError("Condition and visible embeddings must be finite")

    def forward(self, embeddings, condition, visible, presence):
        """Return logits for the next node, shape (batch, components)."""
        self._validate(embeddings, condition, visible, presence)
        # Only visible values reach the encoder, including when hidden/padded
        # placeholders contain NaNs or large numbers.
        clean = torch.where(visible[..., None], embeddings, 0.0)
        token = self.node_encoder(clean)
        # Explicit counts distinguish sets with repeated, identical tokens.
        counts = torch.stack((presence.sum(1), visible.sum(1)), dim=1).to(condition.dtype)
        query = self.query_encoder(torch.cat((condition, counts.log1p()), dim=1))
        tokens = torch.cat((query[:, None], token), dim=1)
        padding = torch.cat((torch.zeros_like(visible[:, :1]), ~visible), dim=1)
        h = self.transformer(tokens, src_key_padding_mask=padding)[:, 0]
        return self.gate(h)

    @staticmethod
    def random_visibility(presence, generator=None):
        """Uniformly choose prefix length and subset from real nodes only."""
        b, n = presence.shape
        if presence.dtype != torch.bool or torch.any(presence.sum(1) == 0):
            raise ValueError("presence must be Boolean with at least one node per graph")
        count = (_random(torch.rand, b, device=presence.device, generator=generator)
                 * presence.sum(1)).long()
        keys = _random(torch.rand, b, n, device=presence.device, generator=generator)
        ranks = keys.masked_fill(~presence, 2.0).argsort(dim=1).argsort(dim=1)
        return presence & (ranks < count[:, None])

    def component_log_prob(self, values):
        """Normalized diagonal Gaussian log densities, (..., components)."""
        scale = self.scales
        z = (values[..., None, :] - self.centers) / scale
        return -0.5 * z.square().sum(-1) - scale.log().sum(-1) - (
            self.embedding_dim * 0.5 * math.log(2 * math.pi)
        )

    def loss(self, embeddings, condition, presence, *, visible=None, generator=None):
        """Conditional NLL, equal weighting per graph, random prefix if unspecified.

        Averaging over all hidden real targets is equivalent to averaging over
        a uniformly sampled next node given the chosen prefix. No padding or
        visible entries contribute to this loss.
        """
        if visible is None:
            visible = self.random_visibility(presence, generator=generator)
        logits = self(embeddings, condition, visible, presence)
        hidden = presence & ~visible
        if torch.any(hidden.sum(1) == 0):
            raise ValueError("Training requires at least one hidden real node per graph")
        targets = embeddings.detach()[hidden]
        if not torch.isfinite(targets).all():
            raise ValueError("Hidden training targets must be finite")
        batch_idx = hidden.nonzero(as_tuple=True)[0]
        lp = torch.logsumexp(F.log_softmax(logits, dim=-1)[batch_idx]
                            + self.component_log_prob(targets), dim=-1)
        per_graph = torch.zeros_like(logits[:, 0]).scatter_add_(0, batch_idx, -lp)
        return (per_graph / hidden.sum(1)).mean()

    @torch.no_grad()
    def initialize_components(self, embeddings, presence, *, generator=None, iterations=8):
        """Data-only k-means++ initialization, without labels or condition modes.

        Call on training embeddings only. Lloyd updates initialize the
        dictionary and bounded scales; every parameter remains trainable.
        """
        if presence.shape != embeddings.shape[:2] or presence.dtype != torch.bool:
            raise ValueError("Invalid presence mask")
        x = embeddings[presence].detach()
        if x.ndim != 2 or x.shape[1] != self.embedding_dim or len(x) == 0 or not torch.isfinite(x).all():
            raise ValueError("Require nonempty finite training embeddings")
        # Bound the initialization cost on a large graph collection.
        if len(x) > 16384:
            indices = _random(torch.randperm, len(x), device=x.device, generator=generator)[:16384]
            x = x[indices]
        # CPU initialization is cheap on this bounded subsample, supports
        # all accelerators, and avoids relying on device-specific cdist kernels.
        x = x.cpu()
        idx = _random(torch.randint, len(x), (1,), device=x.device, generator=generator)
        centers = [x[idx[0]]]
        distance = (x - centers[0]).square().sum(1)
        for _ in range(1, self.components):
            if distance.sum() > 0:
                idx = _categorical(distance, generator=generator)
            else:
                idx = _random(torch.randint, len(x), (1,), device=x.device, generator=generator)
            centers.append(x[idx[0]])
            distance = torch.minimum(distance, (x - centers[-1]).square().sum(1))
        centers = torch.stack(centers)
        for _ in range(iterations):
            ids = torch.cdist(x, centers).argmin(1)
            for k in range(self.components):
                if torch.any(ids == k):
                    centers[k] = x[ids == k].mean(0)
        ids = torch.cdist(x, centers).argmin(1)
        global_scale = x.std(0, unbiased=False).clamp_min(self.min_scale * 2)
        scales = torch.stack([
            x[ids == k].std(0, unbiased=False) if (ids == k).sum() > 1 else global_scale
            for k in range(self.components)
        ])
        fraction = ((scales - self.min_scale) / (self.max_scale - self.min_scale)).clamp(.001, .999)
        self.centers.copy_(centers)
        self.raw_scales.copy_(torch.logit(fraction))
        self._initialized.fill_(True)
        return self

    @torch.no_grad()
    def complete(self, embeddings, condition, visible, presence, *, generator=None,
                 independent=False):
        """Sample one missing node at a time; preserve supplied visible nodes.

        'independent' is an ablation: every draw sees only the global
        condition and original visible nodes, never preceding draws.
        """
        self._validate(embeddings, condition, visible, presence)
        # Callers can retain their training mode; no persistent state mutation.
        was_training = self.training
        self.eval()
        try:
            values = torch.where(visible[..., None], embeddings, 0.0).clone()
            observed = visible.clone()
            initial = visible.clone()
            while torch.any(presence & ~observed):
                pending = presence & ~observed
                rows = pending.any(1).nonzero(as_tuple=True)[0]
                slots = pending[rows].long().argmax(1)
                context = initial if independent else observed
                logits = self(values[rows], condition[rows], context[rows], presence[rows])
                ids = _categorical(logits.softmax(-1), generator=generator).squeeze(1)
                z = _random(torch.randn, len(rows), self.embedding_dim, device=values.device,
                                dtype=values.dtype, generator=generator)
                values[rows, slots] = self.centers[ids] + self.scales[ids] * z
                observed[rows, slots] = True
            return NodeMixtureProposal(values, presence.clone())
        finally:
            self.train(was_training)

    @torch.no_grad()
    def sample(self, condition, node_counts, *, capacity=None, generator=None, independent=False):
        """Generate variable-sized sets, with zero padding to capacity."""
        if condition.ndim != 2 or condition.shape[-1] != self.condition_dim:
            raise ValueError("condition must be (batch, condition_dim)")
        counts = torch.as_tensor(node_counts, device=condition.device)
        if counts.shape != (len(condition),) or counts.numel() == 0:
            raise ValueError("node_counts must contain one count per condition")
        if counts.dtype == torch.bool or not torch.isfinite(counts).all() or (counts != counts.long()).any() or (counts < 1).any():
            raise ValueError("node_counts must be positive integers")
        largest = int(counts.max())
        if capacity is not None and (isinstance(capacity, bool) or not isinstance(capacity, int)):
            raise ValueError("capacity must be an integer")
        capacity = largest if capacity is None else capacity
        if capacity < largest:
            raise ValueError("capacity is smaller than requested node counts")
        presence = torch.arange(capacity, device=condition.device)[None] < counts[:, None]
        embeddings = condition.new_zeros(len(condition), capacity, self.embedding_dim)
        return self.complete(embeddings, condition, torch.zeros_like(presence), presence,
                             generator=generator, independent=independent)

    def _prefix_logits(self, prefix, condition, counts):
        """Equivalent next-node logits using only the already sampled prefix."""
        width = prefix.shape[1]
        visible = torch.arange(width, device=prefix.device)[None] < counts[:, None]
        populations = torch.stack((counts, visible.sum(1)), dim=1).to(condition.dtype)
        query = self.query_encoder(torch.cat((condition, populations.log1p()), dim=1))
        tokens = torch.cat((query[:, None], self.node_encoder(prefix)), dim=1)
        padding = torch.cat((torch.zeros((len(counts), 1), dtype=torch.bool,
                                        device=prefix.device), ~visible), dim=1)
        return self.gate(self.transformer(tokens, src_key_padding_mask=padding)[:, 0])

    def sample_differentiable(self, condition, node_counts, *, capacity=None,
                              temperature=1.0, generator=None, independent=False):
        """Sequential hard Gaussian-mixture draws with surrogate gradients.

        Gumbel-max chooses an actual component in the forward pass. A
        straight-through softmax supplies the backward derivative of the
        categorical choice; the Gaussian is reparameterized. Previously
        sampled nodes remain attached to the computation graph, so later
        decisions can backpropagate into earlier ones. No target nodes are
        visible. This is a biased gradient estimator, not an exact gradient
        of discrete sampling.
        """
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        if condition.ndim != 2 or condition.shape[-1] != self.condition_dim:
            raise ValueError("Invalid conditioning shape")
        counts = torch.as_tensor(node_counts, device=condition.device)
        if (counts.shape != (len(condition),) or counts.numel() == 0
                or counts.dtype == torch.bool or not torch.isfinite(counts).all()
                or (counts != counts.long()).any() or (counts < 1).any()):
            raise ValueError("Node counts must be positive integers")
        counts = counts.long()
        largest = int(counts.max())
        capacity = largest if capacity is None else capacity
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < largest:
            raise ValueError("Invalid capacity")
        if not torch.isfinite(condition).all():
            raise ValueError("Condition must be finite")
        prefix = condition.new_zeros((len(condition), 0, self.embedding_dim))
        was_training = self.training
        # Match the distribution of the standard sampler, which disables
        # proposal dropout even during field training. Eval does not detach.
        self.eval()
        try:
            scales = self.scales
            for position in range(largest):
                visible = prefix[:, :0] if independent else prefix
                logits = self._prefix_logits(visible, condition, counts)
                u = _random(torch.rand, logits.shape, device=logits.device,
                            dtype=logits.dtype, generator=generator).clamp(1e-6, 1-1e-6)
                noisy = logits - (-u.log()).log()
                soft = (noisy / temperature).softmax(-1)
                hard = F.one_hot(noisy.argmax(-1), self.components).to(soft.dtype)
                weights = hard + (soft - soft.detach())
                eps = _random(torch.randn, (len(condition), self.embedding_dim),
                              device=condition.device, dtype=condition.dtype, generator=generator)
                node = weights @ self.centers + (weights @ scales) * eps
                node = node * (counts > position)[:, None]
                # No in-place writes or detached prefix: both corrupt the
                # backpropagation path through subsequent proposals.
                prefix = torch.cat((prefix, node[:, None]), dim=1)
            values = F.pad(prefix, (0, 0, 0, capacity-largest))
            presence = torch.arange(capacity, device=condition.device)[None] < counts[:, None]
            return NodeMixtureProposal(values, presence)
        finally:
            self.train(was_training)


def fit_mixture_proposal(model, embeddings, condition, presence, *, steps=1000,
                         batch_size=64, learning_rate=2e-3, seed=0,
                         independent=False, initialize=True):
    """Simple reproducible trainer for the optional, separate proposal model.

    Inputs are already in the coordinate system used by the score field.
    'independent' trains on empty context, a matched marginal baseline.
    Returns a step-wise training NLL list. Callers own validation/model
    selection; no test data is used for initialization or optimization.
    """
    if steps < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Require positive steps, batch size and learning rate")
    if len(embeddings) == 0 or len(condition) != len(embeddings) or presence.shape != embeddings.shape[:2]:
        raise ValueError("Training batch shapes disagree")
    g = torch.Generator(device="cpu").manual_seed(seed)
    if initialize:
        model.initialize_components(embeddings, presence, generator=g)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    history = []
    for _ in range(steps):
        idx = _random(torch.randint, len(embeddings), (batch_size,), device=embeddings.device, generator=g)
        x, c, p = embeddings[idx], condition[idx], presence[idx]
        visible = torch.zeros_like(p) if independent else None
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(x, c, p, visible=visible, generator=g)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite mixture training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        history.append(float(loss.detach()))
    return history
