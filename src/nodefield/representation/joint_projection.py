"""One linear subspace balancing node and graph descriptor reconstruction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import safe_sparse_dot


@dataclass(frozen=True)
class LinearProjection:
    """Fitted linear map, without SVD statistics for a task-learned basis."""
    components_: np.ndarray

    def transform(self, rows):
        return safe_sparse_dot(rows, self.components_.T)


def fit_joint_projection(node_rows, graph_rows, dimension, *, graph_weight=.5, seed=914):
    """Fit an orthogonal rank-k projection minimizing weighted relative residuals.

    For 0 < w < 1, SVD of the stacked energy-normalized node and graph
    matrices minimizes (1-w)*||X-X P^T P||_F²/||X||_F² +
    w*||Q-Q P^T P||_F²/||Q||_F². Scaling is applied during fitting only:
    the inference transform is the same linear map on every raw row.
    Endpoints recover ordinary node-only or graph-only SVD.
    """
    if not np.isfinite(graph_weight) or not 0 <= graph_weight <= 1:
        raise ValueError("Graph projection weight must lie in [0, 1]")
    if node_rows.shape[1] != graph_rows.shape[1]:
        raise ValueError("Node and graph features must use the same coordinates")
    svd = TruncatedSVD(n_components=dimension, random_state=seed)
    if graph_weight == 1:
        return svd.fit(graph_rows)
    if graph_weight == 0:
        return svd.fit(node_rows)

    def weighted(matrix, weight):
        matrix = sparse.csr_matrix(matrix, dtype=np.float64)
        energy = float(matrix.multiply(matrix).sum())
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError("Joint projection requires nonzero finite feature energy")
        return matrix * np.sqrt(weight / energy)

    return svd.fit(sparse.vstack([
        weighted(node_rows, 1 - graph_weight),
        weighted(graph_rows, graph_weight),
    ], format="csr"))
