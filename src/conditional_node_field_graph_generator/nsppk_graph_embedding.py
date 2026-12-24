"""Generic supervised reverse graph-descriptor -> condition vector predictor.

Both the graph embedding and supervised predictor are replaceable. Conditions
can be arbitrary continuous vectors; no reference graph or graph grammar is
consulted at inference. Parameter normalization is fitted on training data.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from joblib.externals import cloudpickle
from scipy.sparse import csr_matrix, issparse, vstack


class NSPPKGraphEmbedding:
    """Exact graph-only NSPPK features with an optional discrete-label fast path."""

    def __init__(self, kernel, fast=True):
        self.kernel = kernel
        self.fast = bool(fast)

    def transform(self, graphs):
        graphs = list(graphs)
        if not self.fast:
            return self.kernel.transform(graphs)
        from conditional_node_field_graph_generator.nsppk_features import (
            fast_graph_transform,
            supports_graph_kernel,
        )

        # NSPPK hashes discrete labels through str(label) at the primitive
        # hash boundary. Integer-to-string copies produce the identical code
        # and permit the exact optimized feature path without touching input.
        # Keep all unsupported estimator schemas on their own transform.
        if not supports_graph_kernel(self.kernel):
            return self.kernel.transform(graphs)
        converted = []
        for g in graphs:
            if (
                g.is_directed()
                or g.is_multigraph()
                or any(u == v for u, v in g.edges())
                or any(
                    "label" not in d or not isinstance(d["label"], (str, int, np.integer))
                    for _, d in g.nodes(data=True)
                )
                or any(
                    "label" not in d or not isinstance(d["label"], (str, int, np.integer))
                    for _, _, d in g.edges(data=True)
                )
            ):
                converted.append(g)
                continue
            if all(isinstance(d["label"], str) for _, d in g.nodes(data=True)) and all(
                isinstance(d["label"], str) for _, _, d in g.edges(data=True)
            ):
                converted.append(g)
                continue
            h = g.copy()
            for _, d in h.nodes(data=True):
                d["label"] = str(d["label"])
            for _, _, d in h.edges(data=True):
                d["label"] = str(d["label"])
            converted.append(h)
        return fast_graph_transform(converted, self.kernel, pair_batch=True)


from conditional_node_field_graph_generator.reverse_graph_condition import (
    GraphConditionPredictor,
    ReverseVectorFeedback,
    ReverseCompatibilitySupport,
    load_predictor,
)
