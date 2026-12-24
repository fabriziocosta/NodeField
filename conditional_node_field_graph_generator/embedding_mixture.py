"""Directional mixture prediction for clean node embeddings."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def validate_embedding_mixture(weight, components, concentration, mode):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("lambda_embedding_mixture_importance must be finite and >= 0")
    if isinstance(components, bool) or int(components) != components or components < 2:
        raise ValueError("embedding_mixture_components must be an integer >= 2")
    if not math.isfinite(concentration) or concentration <= 0:
        raise ValueError("embedding_mixture_concentration must be finite and > 0")
    if weight > 0 and mode != "baseline":
        raise ValueError("Embedding mixture currently supports only baseline node_field_mode")


class DirectionalEmbeddingMixture(nn.Module):
    """Predict a distribution over clean, scaled embedding directions.

    The learned prototype directions are shared between the mixture gate and
    target comparison. Clean embeddings are detached, and zero-norm targets
    and unoccupied slots do not contribute. A fixed concentration makes the
    directional density's omitted normalizing constant parameter-independent.
    """

    def __init__(self, latent_dim: int, embedding_dim: int, components: int, concentration: float):
        super().__init__()
        self.query = nn.Linear(latent_dim, embedding_dim)
        self.prototypes = nn.Parameter(torch.randn(components, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(components))
        self.concentration = float(concentration)

    def forward(self, hidden, clean_embeddings, presence_mask=None):
        """Return mean shifted negative log likelihood over valid node targets."""
        clean = clean_embeddings.detach()
        valid = clean.norm(dim=-1) > 1e-8
        if presence_mask is not None:
            valid = valid & presence_mask.bool()
        # Index before normalization to avoid gradients or NaNs from padded slots.
        if not valid.any():
            return hidden[valid].sum()
        # Float32 protects the normalization and logsumexp under mixed precision.
        targets = F.normalize(clean[valid].float(), dim=-1)
        prototypes = F.normalize(self.prototypes.float(), dim=-1)
        logits = self.query(hidden[valid]).float() @ prototypes.T + self.bias.float()
        log_weights = F.log_softmax(logits, dim=-1)
        log_similarity = self.concentration * ((targets @ prototypes.T).clamp(-1, 1) - 1)
        return -torch.logsumexp(log_weights + log_similarity, dim=-1).mean()
