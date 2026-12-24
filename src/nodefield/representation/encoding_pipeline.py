"""Internal graph/node embedding pipeline for the graph generator orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from nodefield.generation.score_field import GraphConditioningBatch
from nodefield.utils.runtime_utils import verbose_log


@dataclass
class EncodingSettings:
    use_embedding_svd: bool = True
    node_embedding_svd_dimension: int = 256
    graph_embedding_svd_dimension: int | None = None
    embedding_svd_fit_max_rows: int | None = None
    embedding_svd_random_state: int = 0
    embedding_svd_transform_batch_size: int | None = None
    embedding_svd_n_iter: int = 2
    embedding_svd_n_oversamples: int = 5


@dataclass
class EmbeddingState:
    node_embedding_svd_: TruncatedSVD | None = None
    node_embedding_raw_dimension_: int | None = None
    node_embedding_effective_dimension_: int | None = None
    node_embedding_svd_fitted_: bool = False
    graph_embedding_svd_: TruncatedSVD | None = None
    graph_embedding_raw_dimension_: int | None = None
    graph_embedding_effective_dimension_: int | None = None
    graph_embedding_svd_fitted_: bool = False


@dataclass
class EncodingPipeline:
    """Fit vectorizers and optional SVD projections while preserving node order.

    The node-level vectorizer owns graph-local node row order. Every downstream
    mask, label array, edge pair, and decoded graph must use that same order.
    The transformation chain is:
    raw vectorizer output -> optional TruncatedSVD -> neural model input.
    """

    graph_vectorizer: Any
    node_graph_vectorizer: Any
    settings: EncodingSettings = field(default_factory=EncodingSettings)
    state: EmbeddingState = field(default_factory=EmbeddingState)
    verbose: int = 0

    @staticmethod
    def to_numpy_2d(matrix) -> np.ndarray:
        if sparse.issparse(matrix):
            return np.asarray(matrix.toarray(), dtype=float)
        array = np.asarray(matrix, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    @staticmethod
    def stack_embedding_rows(embeddings: Sequence[Any]):
        if not embeddings:
            return np.zeros((0, 0), dtype=float)
        if any(sparse.issparse(embedding) for embedding in embeddings):
            return sparse.vstack(
                [
                    embedding if sparse.issparse(embedding) else sparse.csr_matrix(embedding)
                    for embedding in embeddings
                ],
                format="csr",
            )
        return np.vstack([np.asarray(embedding, dtype=float) for embedding in embeddings])

    @staticmethod
    def feature_dimension(matrix) -> int:
        if matrix is None:
            return 0
        if len(matrix.shape) != 2:
            matrix = np.asarray(matrix)
            if matrix.ndim == 1:
                return 1
        return int(matrix.shape[1])

    @staticmethod
    def matrix_summary(matrix) -> str:
        shape = getattr(matrix, "shape", None)
        if sparse.issparse(matrix):
            nnz = int(matrix.nnz)
            total = int(matrix.shape[0]) * int(matrix.shape[1]) if len(matrix.shape) == 2 else 0
            density = (nnz / total) if total else 0.0
            return f"shape={shape}, sparse=True, nnz={nnz}, density={density:.6f}"
        array = np.asarray(matrix)
        size_mb = array.nbytes / (1024.0 * 1024.0)
        return f"shape={shape}, sparse=False, dtype={array.dtype}, size={size_mb:.1f} MiB"

    @staticmethod
    def row_count(matrix) -> int:
        shape = getattr(matrix, "shape", None)
        if shape is None or len(shape) == 0:
            return 0
        return int(shape[0])

    def resolved_graph_embedding_svd_dimension(self) -> int:
        if self.settings.graph_embedding_svd_dimension is None:
            return int(self.settings.node_embedding_svd_dimension)
        return int(self.settings.graph_embedding_svd_dimension)

    def svd_fit_max_rows(self) -> Optional[int]:
        value = self.settings.embedding_svd_fit_max_rows
        if value is None:
            return None
        value = int(value)
        if value < 1:
            return None
        return value

    def svd_transform_batch_size(self) -> Optional[int]:
        value = self.settings.embedding_svd_transform_batch_size
        if value is None:
            return None
        value = int(value)
        if value < 1:
            return None
        return value

    def svd_fit_random_state(self, label: str) -> int:
        base_seed = int(self.settings.embedding_svd_random_state)
        return base_seed + (1 if label == "graph" else 0)

    def sample_svd_fit_rows(self, matrix, requested_dimension: int, label: str):
        max_rows = self.svd_fit_max_rows()
        row_count = self.row_count(matrix)
        if max_rows is None or row_count <= max_rows:
            return matrix
        min_rows = int(requested_dimension) + 1
        if max_rows < min_rows:
            raise ValueError(
                "embedding_svd_fit_max_rows must be greater than the requested "
                f"{label}_embedding_svd_dimension ({requested_dimension})."
            )
        rng = np.random.default_rng(self.svd_fit_random_state(label))
        row_indices = np.sort(rng.choice(row_count, size=max_rows, replace=False))
        sampled_matrix = matrix[row_indices]
        verbose_log(
            self,
            f"To keep compression fitting quick, using {max_rows:,} of "
            f"{row_count:,} {label} embedding rows.",
            level=1,
        )
        return sampled_matrix

    def transform_with_optional_batches(self, svd, matrix, label: str) -> np.ndarray:
        batch_size = self.svd_transform_batch_size()
        row_count = self.row_count(matrix)
        if batch_size is None or row_count <= batch_size:
            return np.asarray(svd.transform(matrix), dtype=float)
        verbose_log(
            self,
            f"Applying the compact {label} representation in batches of "
            f"{batch_size:,} rows across {row_count:,} rows.",
            level=1,
        )
        chunks = []
        for start_idx in range(0, row_count, batch_size):
            end_idx = min(start_idx + batch_size, row_count)
            chunks.append(np.asarray(svd.transform(matrix[start_idx:end_idx]), dtype=float))
        return np.vstack(chunks) if chunks else np.zeros((0, int(svd.n_components)), dtype=float)

    def raw_node_encode(self, graphs: List[nx.Graph]) -> List[Any]:
        if int(self.verbose) >= 3:
            verbose_log(
                self, f"Converting nodes to numeric features for {len(graphs):,} graphs.", level=3
            )
        return self.node_graph_vectorizer.transform(graphs)

    def raw_graph_encode(self, graphs: List[nx.Graph]):
        if int(self.verbose) >= 3:
            verbose_log(
                self,
                f"Converting complete graphs to numeric features for {len(graphs):,} graphs.",
                level=3,
            )
        return self.graph_vectorizer.transform(graphs)

    def fit_single_embedding_svd(self, matrix, requested_dimension: int, label: str):
        raw_dimension = self.feature_dimension(matrix)
        requested_dimension = int(requested_dimension)
        if not self.settings.use_embedding_svd:
            return None, raw_dimension, raw_dimension, False
        if requested_dimension < 1:
            raise ValueError(f"{label}_embedding_svd_dimension must be >= 1.")
        if raw_dimension <= 0:
            return None, raw_dimension, raw_dimension, False
        if requested_dimension >= raw_dimension:
            verbose_log(
                self,
                f"The {label} embeddings already have only {raw_dimension:,} features, "
                f"so no smaller representation is needed.",
                level=1,
            )
            return None, raw_dimension, raw_dimension, False
        fit_matrix = self.sample_svd_fit_rows(matrix, requested_dimension, label)
        verbose_log(
            self,
            f"Learning the compact {label} representation from {self.row_count(fit_matrix):,} "
            f"sampled rows, reducing {raw_dimension:,} features to {requested_dimension:,}.",
            level=1,
        )
        svd = TruncatedSVD(
            n_components=requested_dimension,
            n_iter=int(self.settings.embedding_svd_n_iter),
            n_oversamples=int(self.settings.embedding_svd_n_oversamples),
            random_state=0,
        )
        svd.fit(fit_matrix)
        verbose_log(
            self,
            f"The compact {label} representation is ready: {raw_dimension:,} features "
            f"reduced to {requested_dimension:,}.",
            level=1,
        )
        return svd, raw_dimension, requested_dimension, True

    def fit_embedding_svds(self, raw_node_embeddings_list: List[Any], raw_graph_embeddings) -> None:
        node_matrix = self.stack_embedding_rows(raw_node_embeddings_list)
        verbose_log(
            self,
            f"Prepared {self.row_count(node_matrix):,} node embedding rows with "
            f"{self.feature_dimension(node_matrix):,} raw features each.",
            level=1,
        )
        graph_matrix = raw_graph_embeddings
        if sparse.issparse(graph_matrix):
            graph_matrix = graph_matrix.tocsr()
        else:
            graph_matrix = np.asarray(graph_matrix, dtype=float)
            if graph_matrix.ndim == 1:
                graph_matrix = graph_matrix.reshape(1, -1)
        verbose_log(
            self,
            f"Prepared {self.row_count(graph_matrix):,} graph embedding rows with "
            f"{self.feature_dimension(graph_matrix):,} raw features each.",
            level=1,
        )
        (
            self.state.node_embedding_svd_,
            self.state.node_embedding_raw_dimension_,
            self.state.node_embedding_effective_dimension_,
            self.state.node_embedding_svd_fitted_,
        ) = self.fit_single_embedding_svd(
            node_matrix,
            int(self.settings.node_embedding_svd_dimension),
            "node",
        )
        (
            self.state.graph_embedding_svd_,
            self.state.graph_embedding_raw_dimension_,
            self.state.graph_embedding_effective_dimension_,
            self.state.graph_embedding_svd_fitted_,
        ) = self.fit_single_embedding_svd(
            graph_matrix,
            self.resolved_graph_embedding_svd_dimension(),
            "graph",
        )

    def compress_node_embeddings(self, raw_node_embeddings_list: List[Any]) -> List[np.ndarray]:
        if not bool(self.state.node_embedding_svd_fitted_):
            return [self.to_numpy_2d(embedding) for embedding in raw_node_embeddings_list]
        return [
            self.transform_with_optional_batches(self.state.node_embedding_svd_, embedding, "node")
            for embedding in raw_node_embeddings_list
        ]

    def compress_graph_embeddings(self, raw_graph_embeddings) -> np.ndarray:
        if not bool(self.state.graph_embedding_svd_fitted_):
            return self.to_numpy_2d(raw_graph_embeddings)
        return self.transform_with_optional_batches(
            self.state.graph_embedding_svd_,
            raw_graph_embeddings,
            "graph",
        )

    def build_graph_conditioning_from_raw(
        self,
        graphs: List[nx.Graph],
        raw_graph_embeddings,
    ) -> GraphConditioningBatch:
        graph_embeddings = self.compress_graph_embeddings(raw_graph_embeddings)
        node_counts = np.asarray([graph.number_of_nodes() for graph in graphs], dtype=np.int64)
        edge_counts = np.asarray([graph.number_of_edges() for graph in graphs], dtype=np.int64)
        return GraphConditioningBatch(
            graph_embeddings=graph_embeddings,
            node_counts=node_counts,
            edge_counts=edge_counts,
        )

    def node_encode(self, graphs: List[nx.Graph]) -> List[np.ndarray]:
        return self.compress_node_embeddings(self.raw_node_encode(graphs))

    def graph_encode(self, graphs: List[nx.Graph]) -> GraphConditioningBatch:
        return self.build_graph_conditioning_from_raw(graphs, self.raw_graph_encode(graphs))

    def encode(self, graphs: List[nx.Graph]) -> Tuple[List[np.ndarray], GraphConditioningBatch]:
        raw_node_embeddings_list = self.raw_node_encode(graphs)
        raw_graph_embeddings = self.raw_graph_encode(graphs)
        return (
            self.compress_node_embeddings(raw_node_embeddings_list),
            self.build_graph_conditioning_from_raw(graphs, raw_graph_embeddings),
        )
