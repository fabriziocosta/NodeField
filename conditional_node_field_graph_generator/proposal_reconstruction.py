"""Opt-in topology reconstruction for direct conditional mixture proposals.

Train a separate equivariant decoder on observed graph/embedding pairs; noise
augmentation estimates the marginal numerical error of the fitted proposal on
training conditions. It never assigns a generated graph to a target graph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ProposalReconstructionHead(nn.Module):
    """Permutation-equivariant degree and symmetric edge predictions in scaled space."""

    def __init__(self, embedding_dim, condition_dim, max_degree, hidden_dim=64, layers=2, heads=4):
        super().__init__()
        if min(embedding_dim, condition_dim, max_degree, hidden_dim, layers, heads) < 1:
            raise ValueError("All dimensions must be positive.")
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads.")
        self.embedding_dim = int(embedding_dim)
        self.condition_dim = int(condition_dim)
        self.max_degree = int(max_degree)
        self.hidden_dim = int(hidden_dim)
        self.layers = int(layers)
        self.heads = int(heads)
        self.node = nn.Linear(embedding_dim, hidden_dim)
        self.condition = nn.Linear(condition_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            2 * hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.degree = nn.Sequential(
            nn.Linear(hidden_dim + embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_degree + 1),
        )
        self.edge = nn.Sequential(
            nn.Linear(3 * (hidden_dim + embedding_dim), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Bind wrapper-trained models to the exact fitted field scaler.
        self.register_buffer("scaler_signature", torch.zeros(32, dtype=torch.uint8))

    def get_config(self):
        return {
            k: getattr(self, k)
            for k in (
                "embedding_dim",
                "condition_dim",
                "max_degree",
                "hidden_dim",
                "layers",
                "heads",
            )
        }

    def forward(self, x, condition, presence):
        if x.ndim != 3 or x.shape[-1] != self.embedding_dim:
            raise ValueError("x must be a batch of node embeddings.")
        if condition.shape != (len(x), self.condition_dim):
            raise ValueError("condition must align with the embedding batch.")
        if presence.shape != x.shape[:2] or presence.dtype != torch.bool:
            raise ValueError("presence must be a boolean node mask.")
        if not presence.any(1).all():
            raise ValueError("Each graph must contain at least one node.")
        x = torch.where(presence[..., None], x, 0.0)
        if not torch.isfinite(x).all() or not torch.isfinite(condition).all():
            raise ValueError("Active embeddings and conditions must be finite.")
        h = self.transformer(
            self.node(x) + self.condition(condition)[:, None], src_key_padding_mask=~presence
        )
        h = torch.cat([h, x], -1)
        hi, hj = h[:, :, None, :], h[:, None, :, :]
        pair = torch.cat([hi + hj, (hi - hj).abs(), hi * hj], dim=-1)
        return self.degree(h), self.edge(pair).squeeze(-1)

    def predict(self, x, condition, presence, *, return_degree_probabilities=False):
        """Return integer degrees, edge probabilities, and optionally degree distributions."""
        training = self.training
        try:
            self.eval()
            with torch.no_grad():
                d, e = self(x, condition, presence)
                p = e.sigmoid()
                valid = presence[:, :, None] & presence[:, None, :]
                valid &= ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)[None]
                degrees = d.argmax(-1).clamp(max=x.shape[1] - 1)
                degrees = torch.minimum(degrees, presence.sum(1, keepdim=True) - 1)
                result = (degrees.masked_fill(~presence, 0), p.masked_fill(~valid, 0.0))
                if return_degree_probabilities:
                    return (*result, d.softmax(-1).masked_fill(~presence[..., None], 0.0))
                return result
        finally:
            self.train(training)


def calibrate_proposal_noise(
    train_embeddings, generated_embeddings, *, min_noise=0.005, max_noise=0.10, chunk_size=512
):
    """Robust diagonal noise scale from nearest training-node residuals.

    Training-only arrays in fitted scaled coordinates. This measures numerical
    residuals, not errors in node count or joint topology. A floor and cap
    prevent an exact discrete coordinate or a rare nonlocal proposal mismatch
    from dominating. No validation/test samples enter this calculation.
    """
    a = np.asarray(train_embeddings, dtype=float)
    b = np.asarray(generated_embeddings, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not len(a) or not len(b):
        raise ValueError("Expected nonempty matching feature matrices.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Noise calibration needs finite embeddings.")
    if not 0 <= min_noise <= max_noise or not np.isfinite(max_noise) or chunk_size < 1:
        raise ValueError("Invalid calibration bounds or chunk size.")
    from scipy.spatial import cKDTree

    tree = cKDTree(a)
    residuals = []
    for start in range(0, len(b), chunk_size):
        z = b[start : start + chunk_size]
        _, idx = tree.query(z, k=1)
        residuals.append(z - a[idx])
    residual = np.concatenate(residuals)
    cutoff = np.quantile(np.abs(residual), 0.95, axis=0)
    rms = np.sqrt(np.mean(np.minimum(np.abs(residual), cutoff) ** 2, axis=0))
    return np.clip(rms, min_noise, max_noise)


def fit_proposal_reconstruction(
    head,
    x,
    condition,
    adjacency,
    presence,
    *,
    steps=800,
    batch_size=32,
    learning_rate=0.002,
    noise_scale=None,
    noise_probability=0.75,
    seed=0,
):
    """Learn reconstructable topology without training or changing the score field.

    Add zero-mean Gaussian noise to paired clean training embeddings. Each
    graph keeps its original adjacency target. Loss is averaged over valid
    nodes/pairs (not padded slots). Degree and positive/negative pair BCE
    have equal scalar task weights; BCE is ordinary calibrated likelihood.
    """
    if steps < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid training budget or learning rate.")
    if not 0 <= noise_probability <= 1:
        raise ValueError("noise_probability must be in [0, 1].")
    if x.ndim != 3 or adjacency.shape != (len(x), x.shape[1], x.shape[1]):
        raise ValueError("Adjacency must align with the node embeddings.")
    if presence.shape != x.shape[:2] or presence.dtype != torch.bool:
        raise ValueError("presence must be a boolean node mask.")
    if not presence.any(1).all() or not len(x):
        raise ValueError("Training graphs must contain nodes.")
    if condition.shape != (len(x), head.condition_dim):
        raise ValueError("Condition must align with the batch.")
    valid = presence[:, :, None] & presence[:, None, :]
    if not torch.all((adjacency == 0) | (adjacency == 1)) or not torch.equal(
        adjacency, adjacency.transpose(1, 2)
    ):
        raise ValueError("Only binary symmetric adjacency is supported.")
    if torch.diagonal(adjacency, dim1=1, dim2=2).any() or adjacency[~valid].any():
        raise ValueError("No self loops or edges to padding slots.")
    degrees = adjacency.sum(-1).long()
    if int(degrees.max()) > head.max_degree:
        raise ValueError("Training degrees exceed max_degree.")
    device = next(head.parameters()).device
    dtype = next(head.parameters()).dtype
    x = x.detach().to(device=device, dtype=dtype)
    c = condition.detach().to(device=device, dtype=dtype)
    a = adjacency.detach().to(device=device, dtype=dtype)
    presence = presence.to(device)
    degrees = degrees.to(device)
    scale = (
        torch.zeros(x.shape[-1], device=device, dtype=dtype)
        if noise_scale is None
        else torch.as_tensor(noise_scale, device=device, dtype=dtype)
    )
    if (
        scale.shape not in ((), (x.shape[-1],))
        or not torch.isfinite(scale).all()
        or (scale < 0).any()
    ):
        raise ValueError(
            "noise_scale must be finite and nonnegative, scalar or one value per feature."
        )
    rng = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=1e-5)
    upper = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=device), 1)
    history = []
    head.train()
    for _ in range(steps):
        idx = torch.randint(len(x), (min(batch_size, len(x)),), generator=rng).to(device)
        xb = x[idx]
        if scale.any():
            noise = torch.randn(xb.shape, generator=rng, dtype=dtype).to(device) * scale
            augment = torch.rand((len(idx), 1, 1), generator=rng).to(device) < noise_probability
            xb = xb + noise * augment
        p = presence[idx]
        d, e = head(xb, c[idx], p)
        pairs = p[:, :, None] & p[:, None, :] & upper
        loss = F.cross_entropy(d[p], degrees[idx][p])
        if pairs.any():
            loss = loss + F.binary_cross_entropy_with_logits(e[pairs], a[idx][pairs])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
        history.append(float(loss.detach()))
    return history


@dataclass(frozen=True)
class EmbeddingRefinementResult:
    adjacency: np.ndarray
    initial_loss: float
    final_loss: float
    evaluated: int
    accepted_moves: int


def refine_embedding_adjacency(
    adjacency,
    target_embeddings,
    encode_adjacencies,
    *,
    edge_probabilities=None,
    edge_weight=0.01,
    max_evaluations=1500,
    max_iterations=12,
    beam_width=2,
    enforce_connectivity=True,
    allow_node_reassignment=False,
    seed=0,
):
    """Bounded graph-space search using the *same* node encoder as a consistency loss.

    All candidates preserve node identities/edge count and, if requested,
    connectivity. Edge relocations can repair incorrect degree predictions;
    double-edge swaps explore degree-preserving alternatives. Evaluations are
    batched through a caller-provided equivariant encoder accepting matrices
    (B,N,N) and returning scaled node embeddings (B,N,D) in slot order.
    Only simple undirected topology is changed, not attributed graph semantics.
    For unlabelled nodes, allow_node_reassignment applies a minimum-cost
    node assignment before evaluating each candidate. Assignment minimizes
    embedding mismatch; with a nonzero edge weight, the combined objective
    is heuristic rather than a joint assignment optimum. Keep it disabled
    when the node identities/attributes must remain fixed.
    Returns the best visited graph; never worsens the joint objective.
    """
    a = np.asarray(adjacency)
    target = np.asarray(target_embeddings, dtype=float)
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or a.shape[0] < 1
        or not np.array_equal(a, a.T)
        or not np.all(np.isin(a, [0, 1]))
        or np.diag(a).any()
    ):
        raise ValueError("Expected a simple undirected adjacency matrix.")
    if len(a) > 64:
        raise ValueError("This experimental graph-space search is limited to at most 64 nodes.")
    if (
        target.ndim != 2
        or target.shape[0] != len(a)
        or target.shape[1] == 0
        or not np.isfinite(target).all()
    ):
        raise ValueError("Target embeddings must be finite and align with adjacency.")
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer))
        for v in (max_evaluations, max_iterations, beam_width)
    ):
        raise ValueError("Search budgets must be integers.")
    if (
        max_evaluations < 1
        or max_iterations < 0
        or beam_width < 1
        or not math.isfinite(edge_weight)
        or edge_weight < 0
    ):
        raise ValueError("Invalid search budget or edge weight.")

    # Bitset reachability is an exact connectivity test for the supported
    # <=64-node simple graphs. Avoid constructing a sparse matrix for every
    # candidate edge move.
    powers = np.left_shift(np.uint64(1), np.arange(len(a), dtype=np.uint64))
    all_nodes = (1 << len(a)) - 1

    def connected(m):
        if len(m) <= 1:
            return True
        row_masks = np.sum(m.astype(np.uint64) * powers[None], axis=1, dtype=np.uint64)
        seen = 1
        pending = 1
        while pending:
            bit = pending & -pending
            pending ^= bit
            neighbors = int(row_masks[bit.bit_length() - 1]) & ~seen
            seen |= neighbors
            if seen == all_nodes:
                return True
            pending |= neighbors
        return False

    a = a.astype(np.int8, copy=True)
    if enforce_connectivity and not connected(a):
        raise ValueError("Initial adjacency must be connected.")
    n = len(a)
    ii, jj = np.triu_indices(n, 1)
    if edge_probabilities is None:
        logit = np.zeros(len(ii))
    else:
        p = np.asarray(edge_probabilities, dtype=float)
        if p.shape != a.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Edge probabilities must be finite and align with adjacency.")
        p = np.clip((p[ii, jj] + p[jj, ii]) / 2, 1e-6, 1 - 1e-6)
        logit = np.log(p) - np.log1p(-p)

    def evaluate(matrices):
        b = np.stack(matrices)
        x = np.array(encode_adjacencies(b), dtype=float, copy=True)
        if x.shape != (len(b), *target.shape) or not np.isfinite(x).all():
            raise ValueError("Encoder output must be finite and align with targets.")
        if allow_node_reassignment:
            from scipy.optimize import linear_sum_assignment

            # Reassign candidate node identities to target slots, not targets
            # to an arbitrary order. Bounded per graph to avoid a B*N*N*D tensor.
            for index in range(len(b)):
                cost = ((x[index, :, None, :] - target[None, :, :]) ** 2).mean(-1)
                row, col = linear_sum_assignment(cost)
                permutation = row[np.argsort(col)]
                b[index] = b[index][np.ix_(permutation, permutation)]
                x[index] = x[index, permutation]
        error = np.mean((x - target[None]) ** 2, axis=(1, 2))
        # Difference from all-absent log likelihood, divided by pair count.
        return error - edge_weight * (b[:, ii, jj] @ logit) / max(1, len(ii)), b

    def key(m):
        return m[ii, jj].tobytes()

    rng = np.random.default_rng(seed)
    # Include the unpermuted initial graph in the comparison, since Hungarian
    # assignment minimizes feature loss, not the combined likelihood objective.
    initial_features = np.asarray(encode_adjacencies(a[None]), dtype=float)
    if initial_features.shape != (1, *target.shape) or not np.isfinite(initial_features).all():
        raise ValueError("Encoder output must be finite and align with targets.")
    first = float(
        np.mean((initial_features[0] - target) ** 2)
        - edge_weight * (a[ii, jj] @ logit) / max(1, len(ii))
    )
    best = first
    best_a = a.copy()
    evaluated = 1
    accepted = 0
    visited = {key(a)}
    beam = [(first, a)]
    if allow_node_reassignment and max_evaluations > 1:
        assigned_loss, assigned = evaluate([a])
        evaluated += 1
        if float(assigned_loss[0]) < best:
            best = float(assigned_loss[0])
            best_a = assigned[0].copy()
            accepted += 1
        visited.add(key(assigned[0]))
        beam = [(best, best_a)]
    for _ in range(max_iterations):
        if evaluated >= max_evaluations:
            break
        candidates = []
        limit = max_evaluations - evaluated
        # Randomized order avoids lexicographic slot preference at budget caps.
        for _, base in beam:
            edges = list(zip(*np.where(np.triu(base, 1))))
            nonedges = list(zip(*np.where(np.triu(1 - base, 1))))
            # This is bounded by the user-specified evaluation limit. Generate
            # permutations of move indices, not all adjacency matrices.
            if edges and nonedges:
                total = len(edges) * len(nonedges)
                order = rng.choice(total, size=min(total, max(32, limit * 4)), replace=False)
                for move in order:
                    e = edges[int(move) // len(nonedges)]
                    f = nonedges[int(move) % len(nonedges)]
                    m = base.copy()
                    m[e] = m[e[::-1]] = 0
                    m[f] = m[f[::-1]] = 1
                    k = key(m)
                    if k in visited:
                        continue
                    visited.add(k)
                    if not enforce_connectivity or connected(m):
                        candidates.append(m)
                    if len(candidates) >= max(1, limit // len(beam)):
                        break
            if len(candidates) >= limit:
                break
            # Two edges with disjoint endpoints can be swapped in two ways.
            count = len(edges)
            pair_count = count * (count - 1) // 2
            if pair_count > limit * 2:
                # Map sampled indices into the upper triangle without
                # allocating all O(E^2) edge-pair tuples.
                indices = rng.choice(pair_count, limit * 2, replace=False)
                rows = np.arange(count, dtype=int)
                offsets = rows * (2 * count - rows - 1) // 2
                left = np.searchsorted(offsets, indices, side="right") - 1
                right = left + 1 + indices - offsets[left]
                pairs = list(zip(left.tolist(), right.tolist()))
            else:
                pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
            rng.shuffle(pairs)
            for i, j in pairs:
                u, v = edges[i]
                w, z = edges[j]
                if len({u, v, w, z}) != 4:
                    continue
                for f, g in (((u, w), (v, z)), ((u, z), (v, w))):
                    if base[f] or base[g]:
                        continue
                    m = base.copy()
                    for e in ((u, v), (w, z)):
                        m[e] = m[e[::-1]] = 0
                    for e in (f, g):
                        m[e] = m[e[::-1]] = 1
                    k = key(m)
                    if k in visited:
                        continue
                    visited.add(k)
                    if not enforce_connectivity or connected(m):
                        candidates.append(m)
                    if len(candidates) >= limit:
                        break
                if len(candidates) >= limit:
                    break
            if len(candidates) >= limit:
                break
        if not candidates:
            break
        candidates = candidates[:limit]
        losses, matrices = evaluate(candidates)
        evaluated += len(candidates)
        order = np.argsort(losses, kind="stable")
        if float(losses[order[0]]) < best - 1e-12:
            best = float(losses[order[0]])
            best_a = matrices[order[0]].copy()
            accepted += 1
        # Beam can temporarily move uphill, allowing escape from local minima.
        beam = []
        selected = set()
        for j in order:
            k = key(matrices[j])
            if k in selected:
                continue
            selected.add(k)
            visited.add(k)
            beam.append((float(losses[j]), matrices[j]))
            if len(beam) >= beam_width:
                break
    return EmbeddingRefinementResult(best_a, first, best, evaluated, accepted)
