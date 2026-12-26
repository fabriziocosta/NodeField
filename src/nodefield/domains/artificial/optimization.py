"""Artificial search-space adapter with a learned reverse condition map."""

from __future__ import annotations

import numpy as np
import torch

from nodefield.optimization.spaces import LabelledGraphSpace
from nodefield.optimization.types import GraphDescription


class ArtificialOptimizationSpace(LabelledGraphSpace):
    """Only learned node embeddings and generic edits guide search.

    The exact artificial grammar checker belongs to evaluation/oracles, not
    the optimizer. Condition proposals use the fitted reverse estimator.
    """

    def __init__(self, model, seeds, settings):
        # ArtificialStudy trains on component-specific node and edge labels.
        super().__init__(
            model,
            seeds,
            settings,
            node_labels=range(model.domain_adapter.n_labels),
            edge_labels=range(model.domain_adapter.n_edge_types),
        )
        self.supports_global = model.context is not None and model.context.mode != "sum"
        self.include_conditions = self.supports_global and settings.strategy != "local"
        self.opaque = (getattr(model.domain_adapter, "learned_planner", False) or
                       getattr(model.domain_adapter, "condition_getter", None) is not None)
        data = (
            getattr(model, "_loaded_provenance", None)
            or getattr(model, "_optimization_provenance", None)
            or {}
        )
        classes = np.asarray(data.get("train_classes", []), dtype=float)
        self.classes = classes if not self.opaque and classes.ndim == 2 and len(classes) else None
        if self.opaque:
            scale=np.asarray(model.domain_adapter.q_scale,float)
            self.lower=np.asarray(getattr(model.domain_adapter,"condition_lower",-scale),float)
            self.upper=np.asarray(getattr(model.domain_adapter,"condition_upper",scale),float)
        elif self.classes is not None:
            self.lower, self.upper = classes.min(0), classes.max(0)
        else:
            self.lower = np.zeros_like(model.domain_adapter.q_scale, dtype=float)
            self.upper = np.asarray(model.domain_adapter.q_scale, float)

    def describe(self, graphs):
        rows = self.model.domain_adapter.embeddings(graphs)
        features = np.concatenate(
            (
                np.stack([x.mean(0) for x in rows]),
                np.stack([x.std(0) for x in rows]),
                self.structural_features(graphs) / max(self.max_nodes, 1),
            ),
            axis=1,
        )
        q = None
        if self.include_conditions:
            maximum = max(len(x) for x in rows)
            padded = np.zeros((len(rows), maximum, rows[0].shape[-1]), np.float32)
            mask = np.zeros(padded.shape[:2], bool)
            for i, x in enumerate(rows):
                padded[i, : len(x)] = x
                mask[i, : len(x)] = True
            device = self.model.device
            with torch.no_grad():
                q = (
                    self.model.context.predict(
                        torch.as_tensor(padded, device=device),
                        torch.as_tensor(mask, device=device),
                        target_dim=self.model.domain_adapter.condition_dim,
                    )
                    .cpu()
                    .numpy()
                )
        return GraphDescription(features, q)

    def _valid_condition(self, q):
        try:
            p = self.model.planner(np.asarray(q, dtype=np.float32)[None])
            return self.min_nodes <= p.node_counts[0] <= self.max_nodes
        except ValueError:
            return False

    def perturb_condition(self, condition, rng):
        q = np.asarray(condition, float).copy()
        if rng.random() < 0.5:
            i = int(rng.integers(len(q)))
            if self.opaque:
                q[i] += rng.normal(0., .05 * max(self.upper[i]-self.lower[i], 1e-6))
            else:
                q[i] += rng.choice((-1, 1))
        return q

    def repair_condition(self, condition):
        q = np.asarray(condition, dtype=float)
        if q.shape != self.lower.shape or not np.isfinite(q).all():
            return None
        q = np.clip(q if self.opaque else np.rint(q), self.lower, self.upper)
        if self._valid_condition(q):
            return q.astype(np.float32)
        # Back off to a real training request if extrapolation is inadmissible.
        # No graph generation or target-dependent structural checker is used.
        if self.classes is not None:
            order = np.argsort(
                np.sum(((self.classes - q) / np.maximum(1, self.upper - self.lower)) ** 2, axis=1),
                kind="stable",
            )
            for i in order:
                if self._valid_condition(self.classes[i]):
                    return self.classes[i].astype(np.float32)
        return None
