"""Node-level Conditional Node Field engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import time
import threading
from typing import List, Any, Optional, Tuple, Sequence, Union, Dict
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset, IterableDataset, TensorDataset

from .naming_utils import sanitize_model_token
from .runtime_utils import get_runtime_logger, verbose_log
from .graph_generator_state import CheckpointPolicy, MetricsPolicy, TrainingPolicy
from .metrics_collection import MetricsLogger
from .embedding_mixture import DirectionalEmbeddingMixture, validate_embedding_mixture
from .stream_fit import _StreamBatchTimeoutError

try:
    import pytorch_lightning as pl
    _PYTORCH_LIGHTNING_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover
    _PYTORCH_LIGHTNING_IMPORT_ERROR = exc

    class _LightningModuleFallback(nn.Module):
        def save_hyperparameters(self, *args, **kwargs):
            return None

        def log(self, *args, **kwargs):
            return None

    class _LightningNamespace:
        LightningModule = _LightningModuleFallback

    pl = _LightningNamespace()

_EDGE_COUNT_GRAPH_SIZE_EXPONENT = math.log2(3.0)
logger = get_runtime_logger(__name__)

@dataclass
class GraphConditioningBatch:
    """Explicit graph-level conditioning signals passed into the generator."""

    graph_embeddings: np.ndarray
    node_counts: np.ndarray
    edge_counts: np.ndarray
    condition_node_embeddings: Optional[Union[List[np.ndarray], np.ndarray]] = None
    condition_node_presence_mask: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(len(self.graph_embeddings))

    def take(self, indices: Sequence[int]) -> "GraphConditioningBatch":
        idx = np.asarray(indices, dtype=np.int64)
        condition_node_embeddings = self.condition_node_embeddings
        if condition_node_embeddings is not None:
            if isinstance(condition_node_embeddings, np.ndarray):
                condition_node_embeddings = np.asarray(condition_node_embeddings)[idx]
            else:
                condition_node_embeddings = [
                    np.asarray(condition_node_embeddings[int(index)], dtype=float)
                    for index in idx
                ]
        condition_node_presence_mask = None
        if self.condition_node_presence_mask is not None:
            condition_node_presence_mask = np.asarray(self.condition_node_presence_mask)[idx]
        return GraphConditioningBatch(
            graph_embeddings=np.asarray(self.graph_embeddings)[idx],
            node_counts=np.asarray(self.node_counts)[idx],
            edge_counts=np.asarray(self.edge_counts)[idx],
            condition_node_embeddings=condition_node_embeddings,
            condition_node_presence_mask=condition_node_presence_mask,
        )

    def repeat(self, repeats: int) -> "GraphConditioningBatch":
        repeats = int(repeats)
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        indices = np.repeat(np.arange(len(self), dtype=np.int64), repeats)
        return self.take(indices)


@dataclass
class NodeGenerationBatch:
    """Explicit node-level training inputs and semantic supervision signals."""

    node_embeddings_list: List[np.ndarray]
    node_presence_mask: np.ndarray
    node_degree_targets: np.ndarray
    node_label_targets: Optional[List[np.ndarray]] = None
    edge_pairs: Optional[List[Tuple[int, int, int]]] = None
    edge_targets: Optional[np.ndarray] = None
    edge_label_pairs: Optional[List[Tuple[int, int, int]]] = None
    edge_label_targets: Optional[np.ndarray] = None
    auxiliary_edge_pairs: Optional[List[Tuple[int, int, int]]] = None
    auxiliary_edge_targets: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(len(self.node_embeddings_list))


@dataclass
class GeneratedNodeBatch:
    """Generator outputs as explicit structural and semantic predictions.

    Rich distribution tensors keep full decoder shapes. Consumers should mask
    inactive nodes with ``node_presence_mask`` and mask inactive/self edges as
    needed before downstream analysis. Optional node_degree_probabilities
    expose full per-slot degree distributions. The ILP uses them only when
    degree_probability_weight is explicitly set.
    """

    node_embeddings_list: Optional[List[np.ndarray]] = None
    node_presence_mask: Optional[np.ndarray] = None
    node_degree_predictions: Optional[np.ndarray] = None
    node_labels: Optional[List[np.ndarray]] = None
    node_existence_probabilities: Optional[np.ndarray] = None
    edge_probability_matrices: Optional[List[np.ndarray]] = None
    edge_label_matrices: Optional[List[np.ndarray]] = None
    node_label_logits: Optional[List[np.ndarray]] = None
    node_label_probabilities: Optional[List[np.ndarray]] = None
    edge_existence_probabilities: Optional[List[np.ndarray]] = None
    edge_label_logits: Optional[List[np.ndarray]] = None
    edge_label_probabilities: Optional[List[np.ndarray]] = None
    horizon_probability_matrices: Optional[List[np.ndarray]] = None
    horizon: Optional[int] = None
    node_degree_probabilities: Optional[np.ndarray] = None
    degree_probability_weight: Optional[float] = None

    def __len__(self) -> int:
        if self.node_embeddings_list is not None:
            return int(len(self.node_embeddings_list))
        if self.node_presence_mask is not None:
            return int(self.node_presence_mask.shape[0])
        if self.node_degree_predictions is not None:
            return int(len(self.node_degree_predictions))
        if self.node_labels is not None:
            return int(len(self.node_labels))
        if self.node_existence_probabilities is not None:
            return int(self.node_existence_probabilities.shape[0])
        if self.edge_probability_matrices is not None:
            return int(len(self.edge_probability_matrices))
        if self.edge_label_matrices is not None:
            return int(len(self.edge_label_matrices))
        if self.node_label_logits is not None:
            return int(len(self.node_label_logits))
        if self.node_label_probabilities is not None:
            return int(len(self.node_label_probabilities))
        if self.edge_existence_probabilities is not None:
            return int(len(self.edge_existence_probabilities))
        if self.edge_label_logits is not None:
            return int(len(self.edge_label_logits))
        if self.edge_label_probabilities is not None:
            return int(len(self.edge_label_probabilities))
        if self.horizon_probability_matrices is not None:
            return int(len(self.horizon_probability_matrices))
        if self.node_degree_probabilities is not None:
            return int(len(self.node_degree_probabilities))
        return 0


class GuidancePredictorMLP(nn.Module):
    """Post-hoc predictor used only for separate guidance during sampling."""

    def __init__(
        self,
        number_of_rows_per_example: int,
        input_feature_dimension: int,
        condition_feature_dimension: int,
        output_dimension: int,
        hidden_dimension: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.number_of_rows_per_example = int(number_of_rows_per_example)
        self.input_feature_dimension = int(input_feature_dimension)
        self.condition_feature_dimension = int(condition_feature_dimension)
        self.output_dimension = int(output_dimension)
        flattened_input_dimension = (
            self.number_of_rows_per_example * self.input_feature_dimension
            + self.condition_feature_dimension
        )
        self.network = nn.Sequential(
            nn.Linear(flattened_input_dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, self.output_dimension),
        )

    def forward(self, node_state: torch.Tensor, global_condition: torch.Tensor) -> torch.Tensor:
        if node_state.ndim != 3:
            raise ValueError(
                f"node_state must have shape (B, N, D); received {tuple(node_state.shape)}."
            )
        if global_condition.ndim != 2:
            raise ValueError(
                "global_condition must have shape (B, C) for classifier guidance; "
                f"received {tuple(global_condition.shape)}."
            )
        flattened_nodes = node_state.reshape(node_state.shape[0], -1)
        return self.network(torch.cat([flattened_nodes, global_condition], dim=1))


class ConditionalNodeGeneratorBase:
    """
    Abstract base class for conditional node generators.

    All conditional node generators should inherit from this class and implement
    the fit and predict methods.

    Methods
    -------
    fit(
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
    )
        Fit the model to training data.

    predict(graph_conditioning)
        Generate samples conditioned on explicit graph-level signals.
    """

    def fit(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Optional[Sequence[Any]] = None,
    ):
        raise NotImplementedError("fit() must be implemented by subclasses.")

    def predict(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_target: Optional[Union[int, float, Sequence[Any]]] = None,
        guidance_scale: float = 1.0,
    ):
        raise NotImplementedError("predict() must be implemented by subclasses.")

    def predict_classifier_guided(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_class: Union[int, Sequence[Any]],
        classifier_scale: float = 1.0,
    ):
        raise NotImplementedError("predict_classifier_guided() must be implemented by subclasses.")

    def predict_regression_guided(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_target: Union[float, Sequence[Any]],
        predictor_scale: float = 1.0,
    ):
        raise NotImplementedError("predict_regression_guided() must be implemented by subclasses.")

class CrossTransformerEncoderLayer(nn.Module):
    """Pre-norm transformer block with self-attention followed by cross-attention."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        self_key_padding_mask: Optional[torch.Tensor] = None,
        cross_key_padding_mask: Optional[torch.Tensor] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x1 = self.norm1(x)
        x = x + self.dropout1(
            self.self_attn(
                x1,
                x1,
                x1,
                key_padding_mask=self_key_padding_mask,
            )[0]
        )
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(dtype=x.dtype)

        x2 = self.norm2(x)
        x = x + self.dropout2(
            self.cross_attn(
                x2,
                k,
                v,
                key_padding_mask=cross_key_padding_mask,
            )[0]
        )
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(dtype=x.dtype)

        x3 = self.norm3(x)
        x = x + self.dropout3(self.ff(x3))
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class EdgeMLP(nn.Module):
    """Pairwise MLP used for edge presence or edge-label scoring."""

    def __init__(self, latent_dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.1, output_dim: int = 1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 2 * latent_dim
        self.output_dim = int(output_dim)
        self.mlp = nn.Sequential(
            nn.Linear(4 * latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim),
        )

    def forward(self, h_i: torch.Tensor, h_j: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(h_i - h_j)
        prod = h_i * h_j
        x = torch.cat([h_i, h_j, diff, prod], dim=-1)
        out = self.mlp(x)
        return out.squeeze(-1) if self.output_dim == 1 else out

class ConditionalNodeFieldGraphDataset(Dataset):
    """Dataset carrying graph node features, conditioning, masks, and label targets."""

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        node_presence_mask: np.ndarray,
        node_degree_targets: np.ndarray,
        node_label_targets: Optional[np.ndarray] = None,
    ):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.node_presence_mask = torch.tensor(node_presence_mask, dtype=torch.bool)
        self.node_degree_targets = torch.tensor(node_degree_targets, dtype=torch.long)
        self.node_label_targets = None
        if node_label_targets is not None:
            self.node_label_targets = torch.tensor(node_label_targets, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.node_label_targets is None:
            return self.X[idx], self.Y[idx], self.node_presence_mask[idx], self.node_degree_targets[idx]
        return self.X[idx], self.Y[idx], self.node_presence_mask[idx], self.node_degree_targets[idx], self.node_label_targets[idx]


class ConditionalNodeFieldGraphWithEdgesDataset(Dataset):
    """Dataset carrying edge supervision, auxiliary locality, and optional node labels."""

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        edge_pairs: List[Tuple[int, int, int]],
        edge_targets: np.ndarray,
        edge_label_pairs: Optional[List[Tuple[int, int, int]]],
        edge_label_targets: Optional[np.ndarray],
        auxiliary_edge_pairs: Optional[List[Tuple[int, int, int]]],
        auxiliary_edge_targets: Optional[np.ndarray],
        node_presence_mask: np.ndarray,
        node_degree_targets: np.ndarray,
        node_label_targets: Optional[np.ndarray] = None,
    ):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.node_presence_mask = torch.tensor(node_presence_mask, dtype=torch.bool)
        self.node_degree_targets = torch.tensor(node_degree_targets, dtype=torch.long)
        self.node_label_targets = None
        if node_label_targets is not None:
            self.node_label_targets = torch.tensor(node_label_targets, dtype=torch.long)
        self.edge_idx_by_graph: Dict[int, List[Tuple[int, int]]] = {b: [] for b in range(len(X))}
        self.edge_lbl_by_graph: Dict[int, List[float]] = {b: [] for b in range(len(X))}
        if edge_pairs is not None and edge_targets is not None:
            for (b, i, j), lbl in zip(edge_pairs, edge_targets):
                self.edge_idx_by_graph[b].append((i, j))
                self.edge_lbl_by_graph[b].append(lbl)
        self.aux_edge_idx_by_graph: Dict[int, List[Tuple[int, int]]] = {b: [] for b in range(len(X))}
        self.aux_edge_lbl_by_graph: Dict[int, List[float]] = {b: [] for b in range(len(X))}
        if auxiliary_edge_pairs is not None and auxiliary_edge_targets is not None:
            for (b, i, j), lbl in zip(auxiliary_edge_pairs, auxiliary_edge_targets):
                self.aux_edge_idx_by_graph[b].append((i, j))
                self.aux_edge_lbl_by_graph[b].append(lbl)
        self.edge_label_idx_by_graph: Dict[int, List[Tuple[int, int]]] = {b: [] for b in range(len(X))}
        self.edge_label_tgt_by_graph: Dict[int, List[int]] = {b: [] for b in range(len(X))}
        if edge_label_pairs is not None and edge_label_targets is not None:
            for (b, i, j), lbl in zip(edge_label_pairs, edge_label_targets):
                self.edge_label_idx_by_graph[b].append((i, j))
                self.edge_label_tgt_by_graph[b].append(lbl)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        edge_idxs = (
            torch.tensor(self.edge_idx_by_graph[idx], dtype=torch.long)
            if self.edge_idx_by_graph[idx]
            else torch.empty((0, 2), dtype=torch.long)
        )
        edge_lbls = (
            torch.tensor(self.edge_lbl_by_graph[idx], dtype=torch.float32)
            if self.edge_lbl_by_graph[idx]
            else torch.empty((0,), dtype=torch.float32)
        )
        aux_edge_idxs = (
            torch.tensor(self.aux_edge_idx_by_graph[idx], dtype=torch.long)
            if self.aux_edge_idx_by_graph[idx]
            else torch.empty((0, 2), dtype=torch.long)
        )
        aux_edge_lbls = (
            torch.tensor(self.aux_edge_lbl_by_graph[idx], dtype=torch.float32)
            if self.aux_edge_lbl_by_graph[idx]
            else torch.empty((0,), dtype=torch.float32)
        )
        edge_label_idxs = (
            torch.tensor(self.edge_label_idx_by_graph[idx], dtype=torch.long)
            if self.edge_label_idx_by_graph[idx]
            else torch.empty((0, 2), dtype=torch.long)
        )
        edge_label_tgts = (
            torch.tensor(self.edge_label_tgt_by_graph[idx], dtype=torch.long)
            if self.edge_label_tgt_by_graph[idx]
            else torch.empty((0,), dtype=torch.long)
        )
        if self.node_label_targets is None:
            return self.X[idx], self.Y[idx], edge_idxs, edge_lbls, edge_label_idxs, edge_label_tgts, aux_edge_idxs, aux_edge_lbls, self.node_presence_mask[idx], self.node_degree_targets[idx]
        return self.X[idx], self.Y[idx], edge_idxs, edge_lbls, edge_label_idxs, edge_label_tgts, aux_edge_idxs, aux_edge_lbls, self.node_presence_mask[idx], self.node_degree_targets[idx], self.node_label_targets[idx]


def collate_conditional_node_field_graph_with_edges(batch):
    """Batch ConditionalNodeFieldGraphWithEdgesDataset items into tensors with optional label targets.

    Args:
        batch (Any): Input value.

    Returns:
        Any: Computed result.
    """
    xs, ys, masks, degree_targets = [], [], [], []
    local_edge_idxs, local_edge_lbls = [], []
    edge_label_idxs_list, edge_label_targets_list = [], []
    aux_local_edge_idxs, aux_local_edge_lbls = [], []
    label_targets = []
    has_labels = len(batch[0]) == 11
    for sample in batch:
        if has_labels:
            x, y, ei, el, edge_label_ei, edge_label_el, aux_ei, aux_el, mask, deg, node_labels = sample
            label_targets.append(node_labels)
        else:
            x, y, ei, el, edge_label_ei, edge_label_el, aux_ei, aux_el, mask, deg = sample
        xs.append(x)
        ys.append(y)
        masks.append(mask)
        degree_targets.append(deg)
        local_edge_idxs.append(ei)
        local_edge_lbls.append(el)
        edge_label_idxs_list.append(edge_label_ei)
        edge_label_targets_list.append(edge_label_el)
        aux_local_edge_idxs.append(aux_ei)
        aux_local_edge_lbls.append(aux_el)
    X = torch.stack(xs)
    Y = torch.stack(ys)
    M = torch.stack(masks)
    D = torch.stack(degree_targets)
    def _pack_pairs(per_graph_idxs, per_graph_lbls):
        all_edge_idxs = []
        all_edge_lbls = []
        for b, (ei, el) in enumerate(zip(per_graph_idxs, per_graph_lbls)):
            if ei.numel() == 0:
                continue
            b_col = torch.full((ei.size(0), 1), b, dtype=torch.long)
            all_edge_idxs.append(torch.cat([b_col, ei], dim=1))
            all_edge_lbls.append(el)
        if all_edge_idxs:
            return torch.cat(all_edge_idxs, dim=0), torch.cat(all_edge_lbls, dim=0)
        return torch.empty((0, 3), dtype=torch.long), torch.empty((0,), dtype=torch.float32)

    edge_idx, edge_lbl = _pack_pairs(local_edge_idxs, local_edge_lbls)
    edge_label_idx, edge_label_tgt = _pack_pairs(edge_label_idxs_list, edge_label_targets_list)
    aux_edge_idx, aux_edge_lbl = _pack_pairs(aux_local_edge_idxs, aux_local_edge_lbls)
    if has_labels:
        label_tensor = torch.stack(label_targets)
        return X, Y, edge_idx, edge_lbl, edge_label_idx, edge_label_tgt, aux_edge_idx, aux_edge_lbl, M, D, label_tensor
    return X, Y, edge_idx, edge_lbl, edge_label_idx, edge_label_tgt, aux_edge_idx, aux_edge_lbl, M, D


class PrebuiltBatchIterableDataset(IterableDataset):
    """Iterable dataset yielding already-collated training batches."""

    def __init__(
        self,
        batch_iter_factory,
        prefetch_batches: int = 0,
        batch_timeout_seconds: float | None = None,
        max_consecutive_timeouts: int = 3,
    ):
        super().__init__()
        self.batch_iter_factory = batch_iter_factory
        self.prefetch_batches = max(0, int(prefetch_batches))
        self.batch_timeout_seconds = None if batch_timeout_seconds is None else float(batch_timeout_seconds)
        self.max_consecutive_timeouts = max(1, int(max_consecutive_timeouts))

    def __iter__(self):
        if self.prefetch_batches <= 0:
            yield from self.batch_iter_factory()
            return

        sentinel = object()
        error_sentinel = object()
        batch_queue: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)

        def _producer() -> None:
            try:
                for batch in self.batch_iter_factory():
                    batch_queue.put(batch)
            except Exception as exc:  # pragma: no cover
                batch_queue.put((error_sentinel, exc))
            finally:
                batch_queue.put(sentinel)

        producer = threading.Thread(target=_producer, daemon=True)
        producer.start()
        consecutive_timeouts = 0
        while True:
            try:
                if self.batch_timeout_seconds is None:
                    item = batch_queue.get()
                else:
                    item = batch_queue.get(timeout=self.batch_timeout_seconds)
            except queue.Empty:
                consecutive_timeouts += 1
                if consecutive_timeouts >= self.max_consecutive_timeouts:
                    raise RuntimeError(
                        "Streaming batch delivery stalled while waiting for the prefetch queue. "
                        "Resume from the latest checkpoint."
                    )
                continue
            consecutive_timeouts = 0
            if item is sentinel:
                break
            if isinstance(item, tuple) and len(item) == 2 and item[0] is error_sentinel:
                raise item[1]
            yield item


from .recurrent_node_field import RecurrentNodeFieldMixin, configure_recurrence


class ConditionalNodeFieldModule(RecurrentNodeFieldMixin, pl.LightningModule):
    """Conditional node-field module with an explicit scalar energy and score via autograd."""

    def __init__(
        self,
        number_of_rows_per_example: int,
        input_feature_dimension: int,
        condition_feature_dimension: int,
        latent_embedding_dimension: int,
        number_of_transformer_layers: int,
        transformer_attention_head_count: int,
        transformer_dropout: float = 0.1,
        learning_rate: float = 1e-3,
        verbose: bool = False,
        verbose_epoch_interval: int = 10,
        enable_early_stopping: bool = True,
        early_stopping_monitor: str = "val_total",
        early_stopping_mode: str = "min",
        early_stopping_patience: int = 30,
        early_stopping_min_delta: float = 0.0,
        early_stopping_ema_alpha: float = 0.3,
        restore_best_checkpoint: bool = True,
        artifact_root_dir: Optional[str] = None,
        checkpoint_root_dir: Optional[str] = None,
        important_feature_index: int = 1,
        max_degree: Optional[int] = None,
        lambda_degree_importance: float = 1.0,
        degree_temperature: Optional[float] = None,
        degree_min_val: float = 0.0,
        degree_range_val: float = 1.0,
        lambda_node_exist_importance: float = 1.0,
        lambda_node_count_importance: float = 0.0,
        lambda_node_label_importance: float = 1.0,
        lambda_edge_label_importance: float = 1.0,
        use_locality_supervision: bool = False,
        lambda_direct_edge_importance: float = 1.0,
        lambda_edge_count_importance: float = 0.0,
        lambda_degree_edge_consistency_importance: float = 0.0,
        use_auxiliary_locality_supervision: bool = False,
        lambda_auxiliary_edge_importance: float = 1.0,
        exist_pos_weight: Union[torch.Tensor, float] = 1.0,
        edge_pos_weight: Union[torch.Tensor, float] = 1.0,
        auxiliary_edge_pos_weight: Union[torch.Tensor, float] = 1.0,
        num_node_label_classes: int = 0,
        use_node_label_head: bool = False,
        num_edge_label_classes: int = 0,
        use_edge_label_head: bool = False,
        node_field_sigma: float = 0.2,
        sparse_supervision_mask_ratio: float = 0.0,
        sampling_step_size: float = 0.05,
        sampling_steps: int = 100,
        langevin_noise_scale: float = 0.0,
        pool_condition_tokens: bool = False,
        guidance_enabled: bool = False,
        target_condition_start_index: int = 0,
        target_condition_feature_count: int = 0,
        node_count_condition_index: Optional[int] = None,
        node_count_condition_scale: float = 1.0,
        node_count_condition_min: float = 0.0,
        edge_count_condition_index: Optional[int] = None,
        edge_count_condition_scale: float = 1.0,
        edge_count_condition_min: float = 0.0,
        cfg_condition_dropout_prob: float = 0.1,
        cfg_null_target_strategy: str = "zero",
        node_field_mode: str = "baseline",
        recurrent_hidden_dimension: Optional[int] = None,
        recurrent_training_steps: int = 8,
        recurrent_detach_interval: Optional[int] = 4,
        recurrent_update_scale: float = 1.0,
        recurrent_initial_state: str = "zeros",
        recurrent_state_normalization: bool = True,
        recurrent_corruption_schedule: str = "annealed",
        recurrent_sigma_min: float = 0.02,
        recurrent_sigma_max: Optional[float] = None,
        recurrent_supervise_all_steps: bool = True,
        recurrent_loss_discount: float = 1.0,
        lambda_embedding_mixture_importance: float = 0.0,
        embedding_mixture_components: int = 32,
        embedding_mixture_concentration: float = 16.0,
        normalize_node_inputs: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["verbose"])

        if max_degree is None:
            raise ValueError("max_degree must be provided when initializing the Conditional Node Field model.")
        if node_field_sigma <= 0:
            raise ValueError(f"node_field_sigma must be positive (got {node_field_sigma}).")
        if not 0.0 <= sparse_supervision_mask_ratio < 1.0:
            raise ValueError(
                "sparse_supervision_mask_ratio must be in [0, 1) "
                f"(got {sparse_supervision_mask_ratio})."
            )
        if sampling_step_size <= 0:
            raise ValueError(f"sampling_step_size must be positive (got {sampling_step_size}).")
        if sampling_steps <= 0:
            raise ValueError(f"sampling_steps must be positive (got {sampling_steps}).")
        if not 0.0 <= cfg_condition_dropout_prob <= 1.0:
            raise ValueError(
                f"cfg_condition_dropout_prob must be in [0, 1] (got {cfg_condition_dropout_prob})."
            )
        if cfg_null_target_strategy not in {"zero"}:
            raise ValueError(
                f"cfg_null_target_strategy must be one of ['zero'] (got {cfg_null_target_strategy!r})."
            )
        if not 0.0 < early_stopping_ema_alpha <= 1.0:
            raise ValueError(
                f"early_stopping_ema_alpha must be in (0, 1] (got {early_stopping_ema_alpha})."
            )

        self.number_of_rows_per_example = number_of_rows_per_example
        self.input_feature_dimension = input_feature_dimension
        self.condition_feature_dimension = condition_feature_dimension
        self.latent_embedding_dimension = latent_embedding_dimension
        self.number_of_transformer_layers = number_of_transformer_layers
        self.transformer_attention_head_count = transformer_attention_head_count
        self.transformer_dropout = transformer_dropout
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.verbose_epoch_interval = int(verbose_epoch_interval)
        self.enable_early_stopping = bool(enable_early_stopping)
        self.early_stopping_monitor = str(early_stopping_monitor)
        self.early_stopping_mode = str(early_stopping_mode)
        self.early_stopping_patience = int(early_stopping_patience)
        self.early_stopping_min_delta = float(early_stopping_min_delta)
        self.early_stopping_ema_alpha = float(early_stopping_ema_alpha)
        self.restore_best_checkpoint = bool(restore_best_checkpoint)
        if artifact_root_dir is None:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            artifact_root_dir = os.path.join(repo_root, ".artifacts")
        self.artifact_root_dir = str(artifact_root_dir)
        if checkpoint_root_dir is None:
            checkpoint_root_dir = os.path.join(self.artifact_root_dir, "checkpoints", "node_field")
        self.checkpoint_root_dir = str(checkpoint_root_dir)
        self.important_feature_index = important_feature_index
        self.max_degree = int(max_degree)
        validate_embedding_mixture(
            lambda_embedding_mixture_importance, embedding_mixture_components,
            embedding_mixture_concentration, node_field_mode,
        )
        self.lambda_embedding_mixture_importance = float(lambda_embedding_mixture_importance)
        self.embedding_mixture_components = int(embedding_mixture_components)
        self.embedding_mixture_concentration = float(embedding_mixture_concentration)
        self.lambda_degree_importance = lambda_degree_importance
        self.degree_temperature = degree_temperature
        self.lambda_node_exist_importance = lambda_node_exist_importance
        self.lambda_node_count_importance = float(lambda_node_count_importance)
        self.lambda_node_label_importance = lambda_node_label_importance
        self.lambda_edge_label_importance = lambda_edge_label_importance
        self.use_locality_supervision = bool(use_locality_supervision)
        self.lambda_direct_edge_importance = float(lambda_direct_edge_importance)
        self.lambda_edge_count_importance = float(lambda_edge_count_importance)
        self.lambda_degree_edge_consistency_importance = float(lambda_degree_edge_consistency_importance)
        self.use_auxiliary_locality_supervision = bool(use_auxiliary_locality_supervision)
        self.lambda_auxiliary_edge_importance = float(lambda_auxiliary_edge_importance)
        self.num_node_label_classes = int(num_node_label_classes)
        self.use_node_label_head = bool(use_node_label_head and num_node_label_classes > 0)
        self.num_edge_label_classes = int(num_edge_label_classes)
        self.use_edge_label_head = bool(use_edge_label_head and num_edge_label_classes > 0)
        self.node_field_sigma = float(node_field_sigma)
        self.normalize_node_inputs = bool(normalize_node_inputs)
        self.sparse_supervision_mask_ratio = float(sparse_supervision_mask_ratio)
        self.sampling_step_size = float(sampling_step_size)
        self.sampling_steps = int(sampling_steps)
        self.langevin_noise_scale = float(langevin_noise_scale)
        self.pool_condition_tokens = bool(pool_condition_tokens)
        self.guidance_enabled = bool(guidance_enabled)
        self.target_condition_start_index = int(
            0 if target_condition_start_index is None else target_condition_start_index
        )
        self.target_condition_feature_count = int(
            0 if target_condition_feature_count is None else target_condition_feature_count
        )
        self.node_count_condition_index = (
            None if node_count_condition_index is None else int(node_count_condition_index)
        )
        self.node_count_condition_scale = float(node_count_condition_scale)
        self.node_count_condition_min = float(node_count_condition_min)
        self.edge_count_condition_index = (
            None if edge_count_condition_index is None else int(edge_count_condition_index)
        )
        self.edge_count_condition_scale = float(edge_count_condition_scale)
        self.edge_count_condition_min = float(edge_count_condition_min)
        self.cfg_condition_dropout_prob = float(cfg_condition_dropout_prob)
        self.cfg_null_target_strategy = str(cfg_null_target_strategy)
        self.use_guidance = False
        self.use_existence_head = True
        self.constant_existence_value = 1.0

        self.register_buffer(
            "exist_pos_weight",
            torch.as_tensor(exist_pos_weight, dtype=torch.float32),
        )
        self.register_buffer(
            "edge_pos_weight",
            torch.as_tensor(edge_pos_weight, dtype=torch.float32),
        )
        self.register_buffer(
            "auxiliary_edge_pos_weight",
            torch.as_tensor(auxiliary_edge_pos_weight, dtype=torch.float32),
        )
        self.register_buffer("deg_min_val", torch.tensor(degree_min_val, dtype=torch.float32))
        self.register_buffer("deg_range_val", torch.tensor(max(degree_range_val, 1e-8), dtype=torch.float32))

        self.train_losses = []
        self.val_losses = []
        self.train_deg_ce = []
        self.val_deg_ce = []
        self.train_loss_all = []
        self.val_loss_all = []
        self.train_exist = []
        self.val_exist = []
        self.train_node_label_ce = []
        self.val_node_label_ce = []
        self.train_edge_label_ce = []
        self.val_edge_label_ce = []
        self.train_node_field = []
        self.val_node_field = []
        self.log_train_every_batch = False
        if self.use_locality_supervision:
            self.train_edge_loss = []
            self.val_edge_loss = []
            self.train_edge_acc = []
            self.val_edge_acc = []
        if self.use_auxiliary_locality_supervision:
            self.train_aux_edge_loss = []
            self.val_aux_edge_loss = []
            self.train_aux_edge_acc = []
            self.val_aux_edge_acc = []

        # A per-node LayerNorm erases absolute mean and nearly erases scale;
        # an energy depending only on that representation cannot learn the
        # missing score directions. Identity is an opt-in, since the field
        # wrapper already scales features using training-only statistics.
        self.layernorm_in = (nn.LayerNorm(input_feature_dimension, elementwise_affine=True)
                             if self.normalize_node_inputs else nn.Identity())
        self.linear_encoder_input_to_latent = nn.Linear(input_feature_dimension, latent_embedding_dimension)
        self.linear_encoder_condition_to_latent = nn.Linear(condition_feature_dimension, latent_embedding_dimension)
        self.shared_transformer = nn.ModuleList(
            [
                CrossTransformerEncoderLayer(
                    embed_dim=latent_embedding_dimension,
                    num_heads=transformer_attention_head_count,
                    dropout=transformer_dropout,
                )
                for _ in range(number_of_transformer_layers)
            ]
        )
        self.potential_head = nn.Sequential(
            nn.LayerNorm(latent_embedding_dimension),
            nn.Linear(latent_embedding_dimension, latent_embedding_dimension),
            nn.GELU(),
            nn.Linear(latent_embedding_dimension, 1),
        )
        self.degree_head = nn.Linear(latent_embedding_dimension, self.max_degree + 1)
        self.exist_head = nn.Linear(latent_embedding_dimension, 1)
        self.node_label_head = (
            nn.Linear(latent_embedding_dimension, self.num_node_label_classes)
            if self.use_node_label_head
            else None
        )
        self.edge_label_head = None
        if self.use_edge_label_head:
            self.edge_label_head = EdgeMLP(
                latent_dim=latent_embedding_dimension,
                hidden_dim=2 * latent_embedding_dimension,
                dropout=transformer_dropout,
                output_dim=self.num_edge_label_classes,
            )
        if self.use_locality_supervision:
            self.edge_head = EdgeMLP(
                latent_dim=latent_embedding_dimension,
                hidden_dim=2 * latent_embedding_dimension,
                dropout=transformer_dropout,
            )
        if self.use_auxiliary_locality_supervision:
            self.auxiliary_edge_head = EdgeMLP(
                latent_dim=latent_embedding_dimension,
                hidden_dim=2 * latent_embedding_dimension,
                dropout=transformer_dropout,
            )

        configure_recurrence(self, latent_embedding_dimension, node_field_sigma, **{
            "node_field_mode": node_field_mode,
            "recurrent_hidden_dimension": recurrent_hidden_dimension,
            "recurrent_training_steps": recurrent_training_steps,
            "recurrent_detach_interval": recurrent_detach_interval,
            "recurrent_update_scale": recurrent_update_scale,
            "recurrent_initial_state": recurrent_initial_state,
            "recurrent_state_normalization": recurrent_state_normalization,
            "recurrent_corruption_schedule": recurrent_corruption_schedule,
            "recurrent_sigma_min": recurrent_sigma_min,
            "recurrent_sigma_max": recurrent_sigma_max,
            "recurrent_supervise_all_steps": recurrent_supervise_all_steps,
            "recurrent_loss_discount": recurrent_loss_discount,
        })
        if self.node_field_mode == "recurrent_energy":
            self._initialize_recurrent_modules(latent_embedding_dimension)
        # Construct after existing heads to preserve their initial weights with
        # a matched seed; zero weight adds no trainable parameters.
        self.embedding_mixture = None
        if self.lambda_embedding_mixture_importance > 0:
            # Restore the CPU RNG after head initialization so enabling the
            # auxiliary task does not change the initial training RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.embedding_mixture = DirectionalEmbeddingMixture(
                    latent_embedding_dimension, input_feature_dimension,
                    self.embedding_mixture_components, self.embedding_mixture_concentration,
                )


    def _compute_pair_probability_matrices(
        self,
        latent_tokens: torch.Tensor,
        edge_head: nn.Module,
    ) -> torch.Tensor:
        """Evaluate a pairwise edge/locality head on every ordered node pair.

        Args:
            latent_tokens (torch.Tensor): Input value.
            edge_head (nn.Module): Pairwise MLP to evaluate.

        Returns:
            torch.Tensor: Computed result.
        """
        batch_size, node_count, latent_dim = latent_tokens.shape
        src = latent_tokens.unsqueeze(2).expand(batch_size, node_count, node_count, latent_dim)
        dst = latent_tokens.unsqueeze(1).expand(batch_size, node_count, node_count, latent_dim)
        edge_logits = edge_head(
            src.reshape(-1, latent_dim),
            dst.reshape(-1, latent_dim),
        ).reshape(batch_size, node_count, node_count)
        edge_probs = torch.sigmoid(edge_logits)
        diagonal_mask = torch.eye(node_count, dtype=torch.bool, device=latent_tokens.device).unsqueeze(0)
        edge_probs = edge_probs.masked_fill(diagonal_mask, 0.0)
        return edge_probs

    def _compute_edge_probability_matrices(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        """Evaluate the direct edge head on every ordered node pair."""
        return self._compute_pair_probability_matrices(latent_tokens, self.edge_head)

    def _compute_horizon_probability_matrices(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        """Evaluate the auxiliary locality head on every ordered node pair."""
        return self._compute_pair_probability_matrices(latent_tokens, self.auxiliary_edge_head)

    @staticmethod
    def _scale_normalized_huber_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Huber loss after normalizing both prediction and target by a semantic scale."""
        normalized_scale = scale.to(dtype=prediction.dtype).clamp_min(1.0)
        return F.huber_loss(
            prediction / normalized_scale,
            target.to(dtype=prediction.dtype) / normalized_scale,
            reduction="mean",
        )

    @staticmethod
    def _compute_edge_count_loss(
        edge_probs: torch.Tensor,
        node_presence_mask: torch.Tensor,
        target_edge_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Match the expected undirected edge count to the graph target count.

        Args:
            edge_probs (torch.Tensor): Dense ordered edge probabilities with shape (B, N, N).
            node_presence_mask (torch.Tensor): Boolean node-validity mask with shape (B, N).
            target_edge_counts (torch.Tensor): True graph edge counts with shape (B,).

        Returns:
            torch.Tensor: Scalar Huber loss on expected versus target edge counts.
        """
        presence = node_presence_mask.to(dtype=edge_probs.dtype)
        pair_mask = presence.unsqueeze(1) * presence.unsqueeze(2)
        sym_edge_probs = 0.5 * (edge_probs + edge_probs.transpose(1, 2))
        sym_edge_probs = sym_edge_probs * pair_mask
        upper_mask = torch.triu(
            torch.ones_like(sym_edge_probs, dtype=torch.bool),
            diagonal=1,
        )
        # Preserve the higher-precision normalization on backends that support
        # it, but avoid float64 on MPS where that dtype is unavailable.
        computation_dtype = torch.float32 if edge_probs.device.type == "mps" else torch.float64
        expected_edge_counts = (
            sym_edge_probs.masked_select(upper_mask)
            .reshape(edge_probs.shape[0], -1)
            .sum(dim=1)
            .to(dtype=computation_dtype)
        )
        target_edge_counts = target_edge_counts.to(dtype=computation_dtype)
        expected_edge_counts = torch.round(expected_edge_counts * 1_000_000.0) / 1_000_000.0
        target_edge_counts = torch.round(target_edge_counts * 1_000_000.0) / 1_000_000.0
        active_node_counts = (
            node_presence_mask.to(dtype=computation_dtype).sum(dim=1).clamp_min(2.0)
        )
        sparse_graph_scale = target_edge_counts * torch.pow(
            2.0 / active_node_counts,
            _EDGE_COUNT_GRAPH_SIZE_EXPONENT,
        )
        sparse_graph_scale = sparse_graph_scale.clamp_min(torch.finfo(computation_dtype).eps)
        return F.huber_loss(
            expected_edge_counts / sparse_graph_scale,
            target_edge_counts / sparse_graph_scale,
            reduction="mean",
        ).to(dtype=edge_probs.dtype)

    def _recover_edge_count_targets(self, global_condition: torch.Tensor) -> torch.Tensor:
        """Recover unscaled edge-count targets from the scaled conditioning tensor.

        Args:
            global_condition (torch.Tensor): Input value.

        Returns:
            torch.Tensor: Computed result.
        """
        if self.edge_count_condition_index is None:
            raise RuntimeError("Edge-count loss requires edge_count_condition_index to be configured.")
        if global_condition.dim() == 3:
            scaled_edge_counts = global_condition[:, 0, self.edge_count_condition_index]
        else:
            scaled_edge_counts = global_condition[:, self.edge_count_condition_index]
        if abs(self.edge_count_condition_scale) < 1e-12:
            return torch.full_like(scaled_edge_counts, self.edge_count_condition_min)
        return (scaled_edge_counts - self.edge_count_condition_min) / self.edge_count_condition_scale

    def _recover_node_count_targets(self, global_condition: torch.Tensor) -> torch.Tensor:
        """Recover unscaled node-count targets from the scaled conditioning tensor."""
        if self.node_count_condition_index is None:
            raise RuntimeError("Node-count loss requires node_count_condition_index to be configured.")
        if global_condition.dim() == 3:
            scaled_node_counts = global_condition[:, 0, self.node_count_condition_index]
        else:
            scaled_node_counts = global_condition[:, self.node_count_condition_index]
        if abs(self.node_count_condition_scale) < 1e-12:
            return torch.full_like(scaled_node_counts, self.node_count_condition_min)
        return (scaled_node_counts - self.node_count_condition_min) / self.node_count_condition_scale

    @staticmethod
    def _compute_node_count_loss(
        logits_exist: torch.Tensor,
        target_node_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Match expected node count to the conditioned graph size target."""
        expected_node_counts = torch.sigmoid(logits_exist).sum(dim=1)
        return ConditionalNodeFieldModule._scale_normalized_huber_loss(
            expected_node_counts,
            target_node_counts.to(dtype=expected_node_counts.dtype),
            target_node_counts.to(dtype=expected_node_counts.dtype),
        )

    def _compute_degree_edge_consistency_loss(
        self,
        logits_deg: torch.Tensor,
        node_presence_mask: torch.Tensor,
        target_edge_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Match expected total degree to twice the target edge count.

        Args:
            logits_deg (torch.Tensor): Degree logits with shape (B, N, D_max+1).
            node_presence_mask (torch.Tensor): Boolean node-validity mask with shape (B, N).
            target_edge_counts (torch.Tensor): True graph edge counts with shape (B,).

        Returns:
            torch.Tensor: Scalar Huber loss on the handshake identity.
        """
        degree_values = torch.arange(
            logits_deg.shape[-1],
            device=logits_deg.device,
            dtype=logits_deg.dtype,
        )
        deg_probs = torch.softmax(logits_deg, dim=-1)
        expected_degrees = (deg_probs * degree_values.view(1, 1, -1)).sum(dim=-1)
        expected_total_degree = (
            expected_degrees * node_presence_mask.to(dtype=expected_degrees.dtype)
        ).sum(dim=1)
        degree_target = 2.0 * target_edge_counts.to(dtype=expected_total_degree.dtype)
        return self._scale_normalized_huber_loss(
            expected_total_degree,
            degree_target,
            degree_target,
        )

    def _compute_edge_label_logits(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        """Evaluate the edge-label head on every ordered node pair.

        Args:
            latent_tokens (torch.Tensor): Input value.

        Returns:
            torch.Tensor: Computed result.
        """
        batch_size, node_count, latent_dim = latent_tokens.shape
        src = latent_tokens.unsqueeze(2).expand(batch_size, node_count, node_count, latent_dim)
        dst = latent_tokens.unsqueeze(1).expand(batch_size, node_count, node_count, latent_dim)
        edge_label_logits = self.edge_label_head(
            src.reshape(-1, latent_dim),
            dst.reshape(-1, latent_dim),
        ).reshape(batch_size, node_count, node_count, self.num_edge_label_classes)
        return edge_label_logits

    def _encode_with_condition(
        self,
        input_rows: torch.Tensor,
        global_condition_vector: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if node_mask is not None:
            input_rows = input_rows * node_mask.unsqueeze(-1).to(dtype=input_rows.dtype)

        x_norm = self.layernorm_in(input_rows)
        latent_tokens = self.linear_encoder_input_to_latent(x_norm)

        return self._run_conditioned_transformer(latent_tokens, global_condition_vector, node_mask)

    def _run_conditioned_transformer(self, latent_tokens, global_condition_vector, node_mask=None):
        if global_condition_vector.dim() == 2:
            cond_tokens = global_condition_vector.unsqueeze(1)
        elif global_condition_vector.dim() == 3:
            cond_tokens = global_condition_vector
        else:
            raise ValueError(
                "global_condition_vector must have shape (B, C) or (B, M, C); "
                f"received {tuple(global_condition_vector.shape)}"
            )

        if self.pool_condition_tokens and cond_tokens.size(1) > 1:
            cond_tokens = cond_tokens.mean(dim=1, keepdim=True)

        weight = self.linear_encoder_condition_to_latent.weight.transpose(0, 1)
        cond_proj = torch.matmul(cond_tokens, weight)
        bias = self.linear_encoder_condition_to_latent.bias
        if bias is not None:
            cond_proj = cond_proj + bias

        if node_mask is not None:
            latent_tokens = latent_tokens * node_mask.unsqueeze(-1).to(dtype=latent_tokens.dtype)

        self_padding_mask = None if node_mask is None else ~node_mask
        for layer in self.shared_transformer:
            latent_tokens = layer(
                latent_tokens,
                k=cond_proj,
                v=cond_proj,
                self_key_padding_mask=self_padding_mask,
                query_mask=node_mask,
            )
            if node_mask is not None:
                latent_tokens = latent_tokens * node_mask.unsqueeze(-1).to(dtype=latent_tokens.dtype)
        return latent_tokens

    def _build_noise_scale(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, self.node_field_sigma)

    def _build_node_field_score_mask(
        self,
        input_examples: torch.Tensor,
        node_presence_mask: Optional[torch.Tensor],
        *,
        apply_sparse_supervision: bool,
    ) -> torch.Tensor:
        if node_presence_mask is not None:
            score_mask = node_presence_mask.unsqueeze(-1).to(dtype=input_examples.dtype)
            score_mask = score_mask.expand_as(input_examples).clone()
        else:
            score_mask = torch.ones_like(input_examples)

        if not apply_sparse_supervision or self.sparse_supervision_mask_ratio <= 0.0:
            return score_mask

        keep_probability = 1.0 - self.sparse_supervision_mask_ratio
        sparse_mask = (torch.rand_like(input_examples) < keep_probability).to(dtype=input_examples.dtype)
        sparse_score_mask = score_mask * sparse_mask
        if sparse_score_mask.sum() > 0:
            return sparse_score_mask

        valid_indices = torch.nonzero(score_mask > 0, as_tuple=False)
        if valid_indices.numel() == 0:
            return sparse_score_mask
        selected = valid_indices[torch.randint(valid_indices.shape[0], (1,), device=valid_indices.device)[0]]
        sparse_score_mask[selected[0], selected[1], selected[2]] = 1.0
        return sparse_score_mask

    def _has_target_conditioning(self) -> bool:
        return self.guidance_enabled and self.target_condition_feature_count > 0

    def _target_condition_slice(self) -> slice:
        start = self.target_condition_start_index
        end = start + self.target_condition_feature_count
        return slice(start, end)

    def _null_target_conditioning(self, global_condition: torch.Tensor) -> torch.Tensor:
        if not self._has_target_conditioning():
            return global_condition
        cond = global_condition.clone()
        if cond.dim() == 3:
            cond[:, :, self._target_condition_slice()] = 0.0
        else:
            cond[:, self._target_condition_slice()] = 0.0
        return cond

    def _apply_cfg_dropout(self, global_condition: torch.Tensor) -> torch.Tensor:
        if not self._has_target_conditioning():
            return global_condition
        if self.cfg_condition_dropout_prob <= 0.0:
            return global_condition
        batch_size = global_condition.shape[0]
        drop_mask = (torch.rand(batch_size, device=global_condition.device) < self.cfg_condition_dropout_prob)
        if not torch.any(drop_mask):
            return global_condition
        cond = global_condition.clone()
        if cond.dim() == 3:
            cond[drop_mask, :, self._target_condition_slice()] = 0.0
        else:
            cond[drop_mask, self._target_condition_slice()] = 0.0
        return cond

    def _compute_score_field(
        self,
        noisy_input: torch.Tensor,
        global_condition_vector: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
        *,
        create_graph: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent_tokens = self._encode_with_condition(noisy_input, global_condition_vector, node_mask=node_mask)
        phi_per_node = self.potential_head(latent_tokens).squeeze(-1)
        if node_mask is not None:
            phi_per_node = phi_per_node * node_mask.to(dtype=phi_per_node.dtype)
        phi = phi_per_node.sum(dim=1)
        score = -torch.autograd.grad(
            phi.sum(),
            noisy_input,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        return score, phi, latent_tokens

    def _node_field_loss(
        self,
        input_examples: torch.Tensor,
        global_condition: torch.Tensor,
        node_presence_mask: Optional[torch.Tensor] = None,
        node_degree_targets: Optional[torch.Tensor] = None,
        node_label_targets: Optional[torch.Tensor] = None,
        *,
        create_graph: bool,
        apply_sparse_supervision: bool = False,
    ) -> Tuple[dict, torch.Tensor]:
        eps = torch.randn_like(input_examples)
        noise_scale = self._build_noise_scale(input_examples)
        noisy_input = (input_examples + noise_scale * eps).detach().requires_grad_(True)
        score_mask = self._build_node_field_score_mask(
            input_examples,
            node_presence_mask,
            apply_sparse_supervision=apply_sparse_supervision,
        )

        score, _, latent_noisy = self._compute_score_field(
            noisy_input,
            global_condition,
            node_mask=node_presence_mask,
            create_graph=create_graph,
        )
        target_score = -eps / noise_scale
        node_field_error = (score - target_score).pow(2) * score_mask
        loss_node_field = node_field_error.sum() / score_mask.sum().clamp_min(1.0)

        denoised = noisy_input + noise_scale.pow(2) * score
        latent_clean = self._encode_with_condition(denoised, global_condition, node_mask=node_presence_mask)
        losses = self._node_structural_losses(
            latent_clean, loss_node_field, input_examples, node_presence_mask,
            node_degree_targets, node_label_targets,
        )
        mixture = getattr(self, "embedding_mixture", None)
        if mixture is not None:
            mixture_loss = mixture(latent_noisy, input_examples, node_presence_mask)
            losses["embedding_mixture"] = mixture_loss
            losses["total"] = losses["total"] + self.lambda_embedding_mixture_importance * mixture_loss
        return losses, latent_clean if self.use_locality_supervision else latent_noisy

    def _node_structural_losses(self, latent_clean, loss_node_field, input_examples,
                                node_presence_mask, node_degree_targets, node_label_targets):
        logits_deg = self.degree_head(latent_clean)
        logits_exist = self.exist_head(latent_clean).squeeze(-1) if self.use_existence_head else None
        logits_label = self.node_label_head(latent_clean) if self.use_node_label_head else None

        if self.use_existence_head:
            if node_presence_mask is None:
                raise RuntimeError("Existence supervision requires explicit node_presence_mask targets.")
            target_exist = node_presence_mask.float()
            exist_loss_map = F.binary_cross_entropy_with_logits(
                logits_exist,
                target_exist,
                pos_weight=self.exist_pos_weight,
                reduction="none",
            )
            # Train existence on all slots so padded nodes contribute true negatives.
            loss_exist = exist_loss_map.mean()
            presence_mask = node_presence_mask.to(dtype=exist_loss_map.dtype)
        else:
            presence_mask = (
                node_presence_mask.to(dtype=input_examples.dtype)
                if node_presence_mask is not None
                else torch.ones_like(input_examples[..., 0])
            )
            loss_exist = input_examples.new_zeros(())

        if node_degree_targets is None:
            raise RuntimeError("Degree supervision requires explicit node_degree_targets.")
        true_deg_class = torch.clamp(node_degree_targets.long(), 0, self.max_degree)

        if self.degree_temperature is not None and self.degree_temperature > 0:
            logits_for_loss = logits_deg / self.degree_temperature
        else:
            logits_for_loss = logits_deg

        deg_loss_map = F.cross_entropy(
            logits_for_loss.reshape(-1, self.max_degree + 1),
            true_deg_class.reshape(-1),
            reduction="none",
        )
        deg_mask = presence_mask.reshape(-1)
        loss_deg_ce = (deg_loss_map * deg_mask).sum() / deg_mask.sum().clamp_min(1.0)
        if self.use_node_label_head and node_label_targets is not None:
            label_valid_mask = node_presence_mask if node_presence_mask is not None else torch.ones_like(node_label_targets, dtype=torch.bool)
            safe_targets = torch.where(label_valid_mask, node_label_targets, torch.zeros_like(node_label_targets))
            label_loss_map = F.cross_entropy(
                logits_label.reshape(-1, self.num_node_label_classes),
                safe_targets.reshape(-1),
                reduction="none",
            ).reshape_as(safe_targets)
            label_mask = label_valid_mask.to(dtype=label_loss_map.dtype)
            loss_label_ce = (label_loss_map * label_mask).sum() / label_mask.sum().clamp_min(1.0)
        else:
            loss_label_ce = input_examples.new_zeros(())

        total_loss = (
            loss_node_field
            + self.lambda_degree_importance * loss_deg_ce
        )
        if self.use_existence_head:
            total_loss = total_loss + self.lambda_node_exist_importance * loss_exist
        if self.use_node_label_head:
            total_loss = total_loss + self.lambda_node_label_importance * loss_label_ce

        return {
            "total": total_loss, "node_field": loss_node_field, "exist": loss_exist,
            "deg_ce": loss_deg_ce, "label_ce": loss_label_ce,
        }

    def _additional_structural_losses(self, total_loss, latent_tokens, global_condition,
                                      node_presence_mask, edge_idx, edge_labels,
                                      edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels):
        metrics = {}
        if self.use_locality_supervision and edge_idx.numel() > 0:
            b, i, j = edge_idx.unbind(1)
            h_i = latent_tokens[b, i]
            h_j = latent_tokens[b, j]
            edge_logits = self.edge_head(h_i, h_j)
            edge_loss = F.binary_cross_entropy_with_logits(
                edge_logits,
                edge_labels,
                pos_weight=self.edge_pos_weight,
            )
            total_loss = total_loss + self.lambda_direct_edge_importance * edge_loss

            with torch.no_grad():
                edge_pred = (torch.sigmoid(edge_logits) > 0.5).float()
                edge_acc = (edge_pred == edge_labels).float().mean()

            metrics["edge_ce"] = edge_loss
            metrics["edge_acc"] = edge_acc

        if self.use_locality_supervision and self.lambda_edge_count_importance > 0.0:
            edge_probs_full = self._compute_edge_probability_matrices(latent_tokens)
            edge_count_loss = self._compute_edge_count_loss(
                edge_probs=edge_probs_full,
                node_presence_mask=node_presence_mask,
                target_edge_counts=self._recover_edge_count_targets(global_condition),
            )
            total_loss = total_loss + self.lambda_edge_count_importance * edge_count_loss
            metrics["edge_count_loss"] = edge_count_loss
        if self.use_existence_head and self.lambda_node_count_importance > 0.0:
            node_count_loss = self._compute_node_count_loss(
                logits_exist=self.exist_head(latent_tokens).squeeze(-1),
                target_node_counts=self._recover_node_count_targets(global_condition),
            )
            total_loss = total_loss + self.lambda_node_count_importance * node_count_loss
            metrics["node_count_loss"] = node_count_loss
        if self.lambda_degree_edge_consistency_importance > 0.0:
            degree_edge_consistency_loss = self._compute_degree_edge_consistency_loss(
                logits_deg=self.degree_head(latent_tokens),
                node_presence_mask=node_presence_mask,
                target_edge_counts=self._recover_edge_count_targets(global_condition),
            )
            total_loss = (
                total_loss
                + self.lambda_degree_edge_consistency_importance * degree_edge_consistency_loss
            )
            metrics["degree_edge_consistency_loss"] = degree_edge_consistency_loss

        if self.use_edge_label_head and edge_label_idx.numel() > 0:
            b, i, j = edge_label_idx.unbind(1)
            h_i = latent_tokens[b, i]
            h_j = latent_tokens[b, j]
            edge_label_logits = self.edge_label_head(h_i, h_j)
            edge_label_loss = F.cross_entropy(edge_label_logits, edge_label_targets)
            total_loss = total_loss + self.lambda_edge_label_importance * edge_label_loss
            metrics["edge_label_ce"] = edge_label_loss

        if self.use_auxiliary_locality_supervision and aux_edge_idx.numel() > 0:
            b, i, j = aux_edge_idx.unbind(1)
            h_i = latent_tokens[b, i]
            h_j = latent_tokens[b, j]
            aux_edge_logits = self.auxiliary_edge_head(h_i, h_j)
            aux_edge_loss = F.binary_cross_entropy_with_logits(
                aux_edge_logits,
                aux_edge_labels,
                pos_weight=self.auxiliary_edge_pos_weight,
            )
            total_loss = total_loss + self.lambda_auxiliary_edge_importance * aux_edge_loss

            with torch.no_grad():
                aux_edge_pred = (torch.sigmoid(aux_edge_logits) > 0.5).float()
                aux_edge_acc = (aux_edge_pred == aux_edge_labels).float().mean()

            metrics["aux_locality_ce"] = aux_edge_loss
            metrics["aux_edge_acc"] = aux_edge_acc

        return total_loss, metrics

    def training_step(self, batch, batch_idx):
        if getattr(self, "node_field_mode", "baseline") == "recurrent_energy":
            return self._recurrent_batch_step(batch, training=True)
        batch_started_at = time.perf_counter()
        uses_pairwise_supervision = (
            self.use_locality_supervision
            or self.use_edge_label_head
            or self.use_auxiliary_locality_supervision
        )
        if uses_pairwise_supervision:
            if self.use_node_label_head:
                input_examples, global_condition, edge_idx, edge_labels, edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels, node_presence_mask, node_degree_targets, node_label_targets = batch
            else:
                input_examples, global_condition, edge_idx, edge_labels, edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels, node_presence_mask, node_degree_targets = batch
                node_label_targets = None
        else:
            if self.use_node_label_head:
                input_examples, global_condition, node_presence_mask, node_degree_targets, node_label_targets = batch
            else:
                input_examples, global_condition, node_presence_mask, node_degree_targets = batch
                node_label_targets = None
            edge_label_idx = torch.empty((0, 3), dtype=torch.long, device=input_examples.device)
            edge_label_targets = torch.empty((0,), dtype=torch.long, device=input_examples.device)
            aux_edge_idx = torch.empty((0, 3), dtype=torch.long, device=input_examples.device)
            aux_edge_labels = torch.empty((0,), dtype=torch.float32, device=input_examples.device)

        batch_size = int(node_presence_mask.shape[0])
        conditioned_global = self._apply_cfg_dropout(global_condition)
        losses, latent_tokens = self._node_field_loss(
            input_examples,
            conditioned_global,
            node_presence_mask=node_presence_mask,
            node_degree_targets=node_degree_targets,
            node_label_targets=node_label_targets,
            create_graph=True,
            apply_sparse_supervision=True,
        )
        total_loss = losses["total"]

        total_loss, extra_metrics = self._additional_structural_losses(
            total_loss, latent_tokens, global_condition, node_presence_mask,
            edge_idx if uses_pairwise_supervision else None,
            edge_labels if uses_pairwise_supervision else None,
            edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels,
        )
        for key, value in extra_metrics.items():
            self.log("train_" + key, value, on_step=False, on_epoch=True, batch_size=batch_size)

        self.log("train_total", total_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log(
            "train_node_field",
            losses["node_field"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log("train_deg_ce", losses["deg_ce"], on_step=False, on_epoch=True, batch_size=batch_size)
        if "embedding_mixture" in losses:
            self.log("train_embedding_mixture", losses["embedding_mixture"], on_step=False, on_epoch=True, batch_size=batch_size)
        if self.use_existence_head:
            self.log("train_exist", losses["exist"], on_step=False, on_epoch=True, batch_size=batch_size)
        if self.use_node_label_head:
            self.log("train_node_label_ce", losses["label_ce"], on_step=False, on_epoch=True, batch_size=batch_size)
        if getattr(self, "log_train_every_batch", False):
            progress_owner = getattr(self, "_stream_progress_owner", None)
            progress_prefix = ""
            if progress_owner is not None:
                progress_prefix = (
                    f"accepted={int(getattr(progress_owner, 'stream_training_accepted_', 0)):>7d} "
                    f"(epoch={int(getattr(progress_owner, 'stream_epoch_training_accepted_', 0)):>7d}) "
                    f"skipped={int(getattr(progress_owner, 'stream_training_skipped_', 0)):>7d} "
                    f"(epoch={int(getattr(progress_owner, 'stream_epoch_training_skipped_', 0)):>7d}) | "
                )
            trainer = getattr(self, "trainer", None)
            current_epoch = int(getattr(trainer, "current_epoch", -1)) + 1 if trainer is not None else None
            max_epochs = getattr(trainer, "max_epochs", None) if trainer is not None else None
            epoch_index = int(getattr(trainer, "current_epoch", -1)) if trainer is not None else -1
            if getattr(self, "_batch_timing_epoch_index", None) != epoch_index:
                self._batch_timing_epoch_index = epoch_index
                self._batch_timing_total_seconds = 0.0
                self._batch_timing_count = 0
            batch_elapsed_seconds = max(0.0, time.perf_counter() - batch_started_at)
            self._batch_timing_total_seconds = float(
                getattr(self, "_batch_timing_total_seconds", 0.0)
            ) + batch_elapsed_seconds
            self._batch_timing_count = int(getattr(self, "_batch_timing_count", 0)) + 1
            average_batch_seconds = self._batch_timing_total_seconds / max(1, self._batch_timing_count)
            eta_suffix = ""
            num_training_batches = getattr(trainer, "num_training_batches", None) if trainer is not None else None
            if isinstance(num_training_batches, int) and num_training_batches > 0:
                remaining_batches = max(0, num_training_batches - int(batch_idx) - 1)
                eta_suffix = f" ETA {self._format_duration(average_batch_seconds * remaining_batches)}"
            epoch_prefix = ""
            if current_epoch is not None and current_epoch > 0:
                epoch_prefix = (
                    f"epoch {current_epoch}/{max_epochs} | "
                    if isinstance(max_epochs, int) and max_epochs > 0
                    else f"epoch {current_epoch} | "
                )
            verbose_log(
                self,
                epoch_prefix
                + "train batch "
                f"{batch_idx + 1:>4d}: "
                f"{progress_prefix}"
                f"total={float(total_loss.detach().cpu()):>10.4f} "
                f"node_field={float(losses['node_field'].detach().cpu()):>10.4f} "
                f"deg={float(losses['deg_ce'].detach().cpu()):>8.4f} "
                f"batch_time={batch_elapsed_seconds:>5.2f}s"
                f"{eta_suffix}",
                level=1,
            )
        return total_loss

    def validation_step(self, batch, batch_idx):
        if getattr(self, "node_field_mode", "baseline") == "recurrent_energy":
            return self._recurrent_batch_step(batch, training=False)
        with torch.enable_grad():
            uses_pairwise_supervision = (
                self.use_locality_supervision
                or self.use_edge_label_head
                or self.use_auxiliary_locality_supervision
            )
            if uses_pairwise_supervision:
                if self.use_node_label_head:
                    input_examples, global_condition, edge_idx, edge_labels, edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels, node_presence_mask, node_degree_targets, node_label_targets = batch
                else:
                    input_examples, global_condition, edge_idx, edge_labels, edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels, node_presence_mask, node_degree_targets = batch
                    node_label_targets = None
            else:
                if self.use_node_label_head:
                    input_examples, global_condition, node_presence_mask, node_degree_targets, node_label_targets = batch
                else:
                    input_examples, global_condition, node_presence_mask, node_degree_targets = batch
                    node_label_targets = None
                edge_label_idx = torch.empty((0, 3), dtype=torch.long, device=input_examples.device)
                edge_label_targets = torch.empty((0,), dtype=torch.long, device=input_examples.device)
                aux_edge_idx = torch.empty((0, 3), dtype=torch.long, device=input_examples.device)
                aux_edge_labels = torch.empty((0,), dtype=torch.float32, device=input_examples.device)

            batch_size = int(node_presence_mask.shape[0])
            losses, latent_tokens = self._node_field_loss(
                input_examples,
                global_condition,
                node_presence_mask=node_presence_mask,
                node_degree_targets=node_degree_targets,
                node_label_targets=node_label_targets,
                create_graph=False,
                apply_sparse_supervision=False,
            )
            total_loss = losses["total"]

            total_loss, extra_metrics = self._additional_structural_losses(
                total_loss, latent_tokens, global_condition, node_presence_mask,
                edge_idx if uses_pairwise_supervision else None,
                edge_labels if uses_pairwise_supervision else None,
                edge_label_idx, edge_label_targets, aux_edge_idx, aux_edge_labels,
            )
            for key, value in extra_metrics.items():
                self.log("val_" + key, value, on_step=False, on_epoch=True, batch_size=batch_size)

            self.log("val_total", total_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
            self.log(
                "val_node_field",
                losses["node_field"],
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
            self.log("val_deg_ce", losses["deg_ce"], on_step=False, on_epoch=True, batch_size=batch_size)
            if "embedding_mixture" in losses:
                self.log("val_embedding_mixture", losses["embedding_mixture"], on_step=False, on_epoch=True, batch_size=batch_size)
            if self.use_existence_head:
                self.log("val_exist", losses["exist"], on_step=False, on_epoch=True, batch_size=batch_size)
            if self.use_node_label_head:
                self.log("val_node_label_ce", losses["label_ce"], on_step=False, on_epoch=True, batch_size=batch_size)
        return total_loss.detach()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    def set_guidance_classifier(self, num_classes: int) -> None:
        raise NotImplementedError(
            "Guidance classifiers are managed by the ConditionalNodeFieldGenerator wrapper, "
            "not the underlying ConditionalNodeFieldModule."
        )

    def train_guidance_classifier(self, *args, **kwargs):
        raise NotImplementedError(
            "Guidance classifiers are managed by the ConditionalNodeFieldGenerator wrapper, "
            "not the underlying ConditionalNodeFieldModule."
        )

    def generate(
        self,
        global_condition: torch.Tensor,
        total_steps: Optional[int] = None,
        desired_target: Optional[Union[int, float, Sequence[Any]]] = None,
        guidance_scale: float = 1.0,
        global_condition_unconditional: Optional[torch.Tensor] = None,
        classifier_guidance_fn: Optional[Any] = None,
        classifier_scale: float = 0.0,
        use_heads_projection: bool = False,
        exist_threshold: float = 0.5,
        initial_embeddings: Optional[torch.Tensor] = None,
        refinement_step_size: Optional[float] = None,
        refinement_noise_scale: Optional[float] = None,
        initial_node_mask: Optional[torch.Tensor] = None,
        joint_score_model=None,
        additive_feature_indices=None,
        additive_sum_target: Optional[torch.Tensor] = None,
        joint_guidance=None,
    ) -> torch.Tensor:
        if getattr(self, "node_field_mode", "baseline") == "recurrent_energy":
            if initial_embeddings is not None or refinement_step_size is not None or refinement_noise_scale is not None or initial_node_mask is not None or joint_score_model is not None or additive_sum_target is not None or additive_feature_indices is not None or joint_guidance is not None:
                raise ValueError("Explicit initial embeddings/refinement overrides require baseline node-field mode.")
            return self.generate_recurrent(
                global_condition, total_steps=total_steps, desired_target=desired_target,
                guidance_scale=guidance_scale,
                global_condition_unconditional=global_condition_unconditional,
                classifier_guidance_fn=classifier_guidance_fn, classifier_scale=classifier_scale,
                use_heads_projection=use_heads_projection, exist_threshold=exist_threshold,
            )
        del desired_target
        if guidance_scale < 0:
            raise ValueError(f"guidance_scale must be >= 0 (got {guidance_scale}).")
        if classifier_scale < 0:
            raise ValueError(f"classifier_scale must be >= 0 (got {classifier_scale}).")
        self.eval()
        score_model=self if joint_score_model is None else joint_score_model
        if joint_score_model is not None:
            if initial_node_mask is None:
                raise ValueError("A proposal-aware joint score model requires an explicit population mask.")
            if (score_model.input_feature_dimension!=self.input_feature_dimension
                    or score_model.condition_feature_dimension!=self.condition_feature_dimension
                    or score_model.number_of_rows_per_example!=self.number_of_rows_per_example):
                raise ValueError("Joint score model dimensions must match the fitted field.")
            score_model=score_model.to(device=global_condition.device,dtype=global_condition.dtype).eval()
        steps = int(total_steps if total_steps is not None else self.sampling_steps)
        eta = self.sampling_step_size if refinement_step_size is None else float(refinement_step_size)
        noise_scale = self.langevin_noise_scale if refinement_noise_scale is None else float(refinement_noise_scale)
        if not math.isfinite(eta) or eta <= 0:
            raise ValueError("refinement_step_size must be finite and positive.")
        if not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError("refinement_noise_scale must be finite and nonnegative.")
        batch_size = global_condition.size(0)
        device = global_condition.device
        use_cfg = global_condition_unconditional is not None
        use_classifier_guidance = classifier_guidance_fn is not None
        if use_cfg and global_condition_unconditional.shape != global_condition.shape:
            raise ValueError(
                "global_condition_unconditional must have the same shape as global_condition "
                f"(got {tuple(global_condition_unconditional.shape)} vs {tuple(global_condition.shape)})."
            )
        if use_cfg and use_classifier_guidance:
            raise ValueError(
                "CFG and classifier guidance must use separate sampling paths; "
                "do not pass both global_condition_unconditional and classifier_guidance_fn."
            )
        self._last_edge_probability_matrices = None
        self._last_edge_existence_probabilities = None
        self._last_edge_label_matrices = None
        self._last_edge_label_logits = None
        self._last_edge_label_probabilities = None
        self._last_horizon_probability_matrices = None
        self._last_node_presence_mask = None
        self._last_node_existence_probabilities = None
        self._last_deg_classes = None
        self._last_node_label_classes = None
        self._last_node_label_logits = None
        self._last_node_label_probabilities = None

        node_mask = None
        shape = (batch_size, self.number_of_rows_per_example, self.input_feature_dimension)
        if initial_node_mask is not None:
            if (not isinstance(initial_node_mask, torch.Tensor)
                    or initial_node_mask.dtype != torch.bool
                    or tuple(initial_node_mask.shape) != shape[:2]
                    or not torch.all(initial_node_mask.any(dim=1))):
                raise ValueError("initial_node_mask must be a Boolean (batch, slots) mask with a present node per graph.")
            # The mask can come from a learned size-conditioned proposal. It
            # is not an extra target supplied by the caller.
            node_mask = initial_node_mask.to(device=device).clone()
        if initial_embeddings is None:
            x = torch.randn(*shape, device=device)
        else:
            if not isinstance(initial_embeddings, torch.Tensor) or tuple(initial_embeddings.shape) != shape:
                raise ValueError(f"initial_embeddings must be a tensor with shape {shape}.")
            if not initial_embeddings.is_floating_point() or not torch.isfinite(initial_embeddings).all():
                raise ValueError("initial_embeddings must contain finite floating-point values.")
            # The initializer and the score field use exactly the same scaled
            # coordinates. Clone to avoid mutating the caller's proposals.
            x = initial_embeddings.detach().to(device=device, dtype=global_condition.dtype).clone()

        if (additive_feature_indices is None)!=(additive_sum_target is None):
            raise ValueError("Additive feature indices and a sum target must be provided together.")
        project_sum=None
        if additive_sum_target is not None:
            if node_mask is None:
                raise ValueError("An additive sum constraint requires an explicit population mask.")
            indices=torch.as_tensor(additive_feature_indices,device=device)
            if (indices.ndim!=1 or not len(indices) or indices.dtype not in (torch.int32,torch.int64)
                    or torch.any(indices<0) or torch.any(indices>=shape[-1])
                    or len(torch.unique(indices))!=len(indices)):
                raise ValueError("Additive feature indices must be distinct valid coordinate indices.")
            indices=indices.long()
            target=torch.as_tensor(additive_sum_target,device=device,dtype=global_condition.dtype)
            if target.shape!=(batch_size,len(indices)) or not torch.isfinite(target).all():
                raise ValueError("Additive sum target must be finite with shape (batch, additive coordinates).")
            count=node_mask.sum(1,keepdim=True).to(dtype=global_condition.dtype)
            def project_sum(values):
                # Orthogonal affine projection on sum_i x_i = target in the
                # selected scaled coordinates. The remaining coordinates and
                # inactive rows are unchanged. Applying after every update
                # projects the field's score onto the constraint tangent.
                component=values.index_select(-1,indices)
                correction=(target-component.masked_fill(~node_mask[...,None],0.).sum(1))/count
                values=values.clone()
                values[...,indices]=component+correction[:,None,:]*node_mask[...,None]
                return values
        if node_mask is not None:
            x = torch.where(node_mask[..., None], x, 0.)
        if project_sum is not None:x=project_sum(x)
        for _ in range(steps):
            x = x.detach().requires_grad_(True)
            with torch.enable_grad():
                score_cond, _, latent_tokens = score_model._compute_score_field(
                    x,
                    global_condition,
                    node_mask=node_mask,
                    create_graph=False,
                )
                if use_cfg:
                    score_uncond, _, _ = score_model._compute_score_field(
                        x,
                        global_condition_unconditional,
                        node_mask=node_mask,
                        create_graph=False,
                    )
                    score = score_uncond + guidance_scale * (score_cond - score_uncond)
                else:
                    score = score_cond
                if use_classifier_guidance:
                    score = score + classifier_scale * classifier_guidance_fn(x)
                if joint_guidance is not None:
                    score=joint_guidance(x,global_condition,node_mask,score)
                    if score.shape!=x.shape or not torch.isfinite(score).all():
                        raise ValueError("Joint guidance must return a finite score with the node embedding shape.")
            x = (x + eta * score).detach()
            if noise_scale > 0:
                x = x + np.sqrt(2.0 * eta) * noise_scale * torch.randn_like(x)
            if node_mask is not None:
                x = torch.where(node_mask[..., None], x, 0.)
            if project_sum is not None:x=project_sum(x)

        if use_heads_projection:
            with torch.enable_grad():
                x_for_heads = x.detach().requires_grad_(True)
                _, _, latent_tokens = self._compute_score_field(
                    x_for_heads,
                    global_condition,
                    node_mask=node_mask,
                    create_graph=False,
                )
            self._cache_generation_heads(latent_tokens, exist_threshold)
            if node_mask is not None:
                # Keep the inferred proposal population during refinement.
                # Preserve the head's probabilities as a separate diagnostic.
                self._last_node_presence_mask = node_mask.detach().cpu()

        return x.detach()

    def _cache_generation_heads(self, latent_tokens, exist_threshold=0.5):
        batch_size = latent_tokens.shape[0]
        with torch.no_grad():
            logits_deg = self.degree_head(latent_tokens)
            logits_exist = self.exist_head(latent_tokens).squeeze(-1) if self.use_existence_head else None
            logits_label = self.node_label_head(latent_tokens) if self.use_node_label_head else None

        if self.use_existence_head:
            exist_probs = torch.sigmoid(logits_exist)
            self._last_node_existence_probabilities = exist_probs.detach().cpu()
            self._last_node_presence_mask = (exist_probs >= exist_threshold).detach().cpu()
        else:
            self._last_node_existence_probabilities = torch.ones(
                batch_size,
                self.number_of_rows_per_example,
                dtype=torch.float32,
                device=latent_tokens.device,
            ).cpu()
            self._last_node_presence_mask = torch.ones(
                batch_size,
                self.number_of_rows_per_example,
                dtype=torch.bool,
                device=latent_tokens.device,
            ).cpu()
        self._last_deg_classes = torch.argmax(logits_deg, dim=-1).detach().cpu()
        if logits_label is not None:
            self._last_node_label_logits = logits_label.detach().cpu()
            self._last_node_label_probabilities = torch.softmax(logits_label, dim=-1).detach().cpu()
            self._last_node_label_classes = torch.argmax(logits_label, dim=-1).detach().cpu()
        if self.use_locality_supervision:
            edge_probs = self._compute_edge_probability_matrices(latent_tokens)
            self._last_edge_existence_probabilities = edge_probs.detach().cpu()
            self._last_edge_probability_matrices = edge_probs.detach().cpu()
        if self.use_auxiliary_locality_supervision:
            horizon_probs = self._compute_horizon_probability_matrices(latent_tokens)
            self._last_horizon_probability_matrices = horizon_probs.detach().cpu()
        if self.use_edge_label_head:
            edge_label_logits = self._compute_edge_label_logits(latent_tokens)
            self._last_edge_label_logits = edge_label_logits.detach().cpu()
            self._last_edge_label_probabilities = torch.softmax(edge_label_logits, dim=-1).detach().cpu()
            edge_label_classes = torch.argmax(edge_label_logits, dim=-1)
            self._last_edge_label_matrices = edge_label_classes.detach().cpu()



class ConditionalNodeFieldGenerator(ConditionalNodeGeneratorBase):
    """Scikit-learn friendly facade for a conditional node-field generator."""

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(round(float(seconds))))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _current_training_policy(self, *, suppress_non_batch_output: bool = True) -> TrainingPolicy:
        return TrainingPolicy(
            maximum_epochs=int(self.maximum_epochs),
            early_stopping_monitor=str(self.early_stopping_monitor),
            early_stopping_mode=str(self.early_stopping_mode),
            enable_early_stopping=bool(self.enable_early_stopping),
            early_stopping_patience=int(self.early_stopping_patience),
            early_stopping_min_delta=float(self.early_stopping_min_delta),
            suppress_non_batch_output=bool(suppress_non_batch_output),
        )

    def _current_checkpoint_policy(self) -> CheckpointPolicy:
        return CheckpointPolicy(
            restore_best_checkpoint=bool(self.restore_best_checkpoint),
            checkpoint_root_dir=str(self.checkpoint_root_dir),
        )

    @staticmethod
    def _require_training_dependencies() -> None:
        if _PYTORCH_LIGHTNING_IMPORT_ERROR is not None:
            raise ImportError(
                "Training support requires the optional 'pytorch-lightning' dependency. "
                "Install the training extras for NodeField to enable fitting."
            ) from _PYTORCH_LIGHTNING_IMPORT_ERROR

    def _ensure_training_coordinator(self):
        self._require_training_dependencies()
        if self.training_coordinator_ is None:
            from .training_coordinator import TrainingCoordinator

            self.training_coordinator_ = TrainingCoordinator(self)
        return self.training_coordinator_

    def __init__(
        self,
        latent_embedding_dimension: int = 128,
        number_of_transformer_layers: int = 4,
        transformer_attention_head_count: int = 4,
        transformer_dropout: float = 0.1,
        learning_rate: float = 1e-3,
        maximum_epochs: int = 10,
        batch_size: int = 32,
        train_on_all_examples: bool = False,
        training_num_workers: int = 0,
        total_steps: int = 100,
        verbose: bool = False,
        verbose_epoch_interval: int = 10,
        enable_early_stopping: bool = True,
        early_stopping_monitor: str = "val_total",
        early_stopping_mode: str = "min",
        early_stopping_patience: int = 30,
        early_stopping_min_delta: float = 0.0,
        early_stopping_ema_alpha: float = 0.3,
        restore_best_checkpoint: bool = True,
        artifact_root_dir: Optional[str] = None,
        checkpoint_root_dir: Optional[str] = None,
        important_feature_index: int = 1,
        lambda_degree_importance: float = 1.0,
        degree_temperature: Optional[float] = None,
        lambda_node_exist_importance: float = 1.0,
        lambda_node_count_importance: float = 0.0,
        lambda_node_label_importance: float = 1.0,
        default_exist_pos_weight: float = 1.0,
        lambda_direct_edge_importance: float = 1.0,
        lambda_edge_count_importance: float = 0.0,
        lambda_degree_edge_consistency_importance: float = 0.0,
        lambda_auxiliary_edge_importance: float = 1.0,
        lambda_edge_label_importance: float = 1.0,
        pool_condition_tokens: bool = False,
        node_field_sigma: float = 0.2,
        sparse_supervision_mask_ratio: float = 0.0,
        sampling_step_size: float = 0.05,
        sampling_steps: Optional[int] = None,
        langevin_noise_scale: float = 0.0,
        cfg_target_mode: Optional[str] = None,
        cfg_condition_dropout_prob: float = 0.1,
        cfg_null_target_strategy: str = "zero",
        model_name: Optional[str] = None,
        model_dir: Optional[str] = None,
        node_field_mode: str = "baseline",
        recurrent_hidden_dimension: Optional[int] = None,
        recurrent_training_steps: int = 8,
        recurrent_detach_interval: Optional[int] = 4,
        recurrent_update_scale: float = 1.0,
        recurrent_initial_state: str = "zeros",
        recurrent_state_normalization: bool = True,
        recurrent_corruption_schedule: str = "annealed",
        recurrent_sigma_min: float = 0.02,
        recurrent_sigma_max: Optional[float] = None,
        recurrent_supervise_all_steps: bool = True,
        recurrent_loss_discount: float = 1.0,
        lambda_embedding_mixture_importance: float = 0.0,
        embedding_mixture_components: int = 32,
        embedding_mixture_concentration: float = 16.0,
        normalize_node_inputs: bool = True,
    ):
        self.latent_embedding_dimension = latent_embedding_dimension
        self.number_of_transformer_layers = number_of_transformer_layers
        self.transformer_attention_head_count = transformer_attention_head_count
        self.transformer_dropout = transformer_dropout
        self.learning_rate = learning_rate
        self.maximum_epochs = maximum_epochs
        self.batch_size = batch_size
        self.train_on_all_examples = bool(train_on_all_examples)
        self.training_num_workers = int(training_num_workers)
        if self.training_num_workers < 0:
            raise ValueError("training_num_workers must be >= 0")
        self.total_steps = int(total_steps)
        self.verbose = verbose
        self.verbose_epoch_interval = int(verbose_epoch_interval)
        self.enable_early_stopping = bool(enable_early_stopping)
        self.early_stopping_monitor = str(early_stopping_monitor)
        self.early_stopping_mode = str(early_stopping_mode)
        self.early_stopping_patience = int(early_stopping_patience)
        self.early_stopping_min_delta = float(early_stopping_min_delta)
        self.early_stopping_ema_alpha = float(early_stopping_ema_alpha)
        self.restore_best_checkpoint = bool(restore_best_checkpoint)
        if artifact_root_dir is None:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            artifact_root_dir = os.path.join(repo_root, ".artifacts")
        self.artifact_root_dir = str(artifact_root_dir)
        if checkpoint_root_dir is None:
            checkpoint_root_dir = os.path.join(self.artifact_root_dir, "checkpoints", "node_field")
        self.checkpoint_root_dir = str(checkpoint_root_dir)
        self.training_policy_ = self._current_training_policy()
        self.checkpoint_policy_ = self._current_checkpoint_policy()
        self.metrics_policy_ = MetricsPolicy(plot_on_train_end=True)
        self.training_coordinator_ = None
        self.important_feature_index = important_feature_index
        validate_embedding_mixture(
            lambda_embedding_mixture_importance, embedding_mixture_components,
            embedding_mixture_concentration, node_field_mode,
        )
        self.lambda_embedding_mixture_importance = float(lambda_embedding_mixture_importance)
        self.embedding_mixture_components = int(embedding_mixture_components)
        self.embedding_mixture_concentration = float(embedding_mixture_concentration)
        self.lambda_degree_importance = lambda_degree_importance
        self.degree_temperature = degree_temperature
        self.lambda_node_exist_importance = lambda_node_exist_importance
        self.lambda_node_count_importance = float(lambda_node_count_importance)
        self.lambda_node_label_importance = lambda_node_label_importance
        self.lambda_edge_label_importance = lambda_edge_label_importance
        self.default_exist_pos_weight = default_exist_pos_weight
        self.lambda_direct_edge_importance = float(lambda_direct_edge_importance)
        self.lambda_edge_count_importance = float(lambda_edge_count_importance)
        self.lambda_degree_edge_consistency_importance = float(lambda_degree_edge_consistency_importance)
        self.lambda_auxiliary_edge_importance = float(lambda_auxiliary_edge_importance)
        self.pool_condition_tokens = bool(pool_condition_tokens)
        self.use_guidance = False
        self.use_locality_supervision = False
        self.locality_horizon_ = 1
        self.node_field_sigma = float(node_field_sigma)
        self.normalize_node_inputs = bool(normalize_node_inputs)
        self.sparse_supervision_mask_ratio = float(sparse_supervision_mask_ratio)
        self.sampling_step_size = float(sampling_step_size)
        self.sampling_steps = int(sampling_steps if sampling_steps is not None else total_steps)
        self.langevin_noise_scale = float(langevin_noise_scale)
        self.model_name = None if model_name is None else sanitize_model_token(model_name)
        self.model_dir = model_dir
        self.cfg_target_mode = self._normalize_cfg_target_mode(cfg_target_mode)
        self.cfg_condition_dropout_prob = float(cfg_condition_dropout_prob)
        self.cfg_null_target_strategy = str(cfg_null_target_strategy)
        if not 0.0 <= self.cfg_condition_dropout_prob <= 1.0:
            raise ValueError(
                f"cfg_condition_dropout_prob must be in [0, 1] (got {self.cfg_condition_dropout_prob})."
            )
        if not 0.0 <= self.sparse_supervision_mask_ratio < 1.0:
            raise ValueError(
                "sparse_supervision_mask_ratio must be in [0, 1) "
                f"(got {self.sparse_supervision_mask_ratio})."
            )
        if self.cfg_null_target_strategy not in {"zero"}:
            raise ValueError(
                f"cfg_null_target_strategy must be one of ['zero'] (got {self.cfg_null_target_strategy!r})."
            )
        if not 0.0 < self.early_stopping_ema_alpha <= 1.0:
            raise ValueError(
                f"early_stopping_ema_alpha must be in (0, 1] (got {self.early_stopping_ema_alpha})."
            )
        self.use_existence_head = True
        self.constant_existence_value = 1.0
        self.use_node_label_head = False
        self.node_label_classes_ = None
        self.node_label_to_index_ = None
        self.edge_label_classes_ = None
        self.edge_label_to_index_ = None
        self.base_condition_feature_dimension = None
        self.base_condition_scaler_ = None
        self.num_node_label_classes_ = 0
        self.last_predicted_node_label_classes_ = None
        self.last_predicted_node_label_logits_ = None
        self.last_predicted_node_label_probabilities_ = None
        self.last_predicted_node_existence_probabilities_ = None
        self.last_predicted_edge_probability_matrices_ = None
        self.last_predicted_edge_existence_probabilities_ = None
        self.last_predicted_horizon_probability_matrices_ = None
        self.last_predicted_edge_label_matrices_ = None
        self.last_predicted_edge_label_logits_ = None
        self.last_predicted_edge_label_probabilities_ = None
        self.target_mode_ = None
        self.target_classes_ = None
        self.target_to_index_ = None
        self.target_scaler_ = None
        self.target_condition_dim_ = 0
        self.target_condition_start_ = None
        self.guidance_enabled_ = False
        self.node_count_condition_index_ = None
        self.edge_count_condition_index_ = None
        self.guidance_predictor_ = None
        self.guidance_predictor_mode_ = None
        self.guidance_predictor_label_to_index_ = None
        self.guidance_predictor_classes_ = None
        self.guidance_predictor_output_dimension_ = 0
        self.guidance_predictor_target_scaler_ = None
        self.guidance_predictor_noise_scale_ = float(node_field_sigma)

        self.number_of_rows_per_example = None
        self.input_feature_dimension = None
        self.model = None
        self.x_scaler = None
        self.y_scaler = None
        self.D_max = None
        self.condition_token_count = 1
        self.condition_feature_dimension = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.best_checkpoint_path_ = None
        self.best_checkpoint_score_ = None
        self.best_checkpoint_epoch_ = None
        self.is_setup_ = False

        configure_recurrence(self, latent_embedding_dimension, node_field_sigma, **{
            "node_field_mode": node_field_mode,
            "recurrent_hidden_dimension": recurrent_hidden_dimension,
            "recurrent_training_steps": recurrent_training_steps,
            "recurrent_detach_interval": recurrent_detach_interval,
            "recurrent_update_scale": recurrent_update_scale,
            "recurrent_initial_state": recurrent_initial_state,
            "recurrent_state_normalization": recurrent_state_normalization,
            "recurrent_corruption_schedule": recurrent_corruption_schedule,
            "recurrent_sigma_min": recurrent_sigma_min,
            "recurrent_sigma_max": recurrent_sigma_max,
            "recurrent_supervise_all_steps": recurrent_supervise_all_steps,
            "recurrent_loss_discount": recurrent_loss_discount,
        })

    @staticmethod
    def _normalize_cfg_target_mode(cfg_target_mode: Optional[str]) -> Optional[str]:
        if cfg_target_mode is None:
            return None
        normalized_mode = str(cfg_target_mode).strip().lower()
        if normalized_mode not in {"classification", "regression"}:
            raise ValueError(
                "cfg_target_mode must be 'classification', 'regression', or None "
                f"(got {cfg_target_mode!r})."
            )
        return normalized_mode

    def _plan_channel(self, channel_name: str):
        """Return the named channel from the orchestration supervision plan when available.

        Args:
            channel_name (str): Input value.

        Returns:
            Any: Computed result.
        """
        plan = getattr(self, "supervision_plan_", None)
        if plan is None:
            return None
        return getattr(plan, channel_name, None)

    def _planned_enabled(self, channel_name: str, fallback: bool) -> bool:
        """Resolve whether a supervision channel is intended to be active.

        Args:
            channel_name (str): Input value.
            fallback (bool): Input value.

        Returns:
            bool: Computed result.
        """
        channel = self._plan_channel(channel_name)
        if channel is None:
            return fallback
        return bool(getattr(channel, "enabled", fallback))

    def _effective_supervision_flags(
        self,
        edge_pairs: Optional[List[Tuple[int, int, int]]],
        edge_targets: Optional[np.ndarray],
        edge_label_pairs: Optional[List[Tuple[int, int, int]]],
        edge_label_targets: Optional[np.ndarray],
        auxiliary_edge_pairs: Optional[List[Tuple[int, int, int]]],
        auxiliary_edge_targets: Optional[np.ndarray],
    ) -> Tuple[bool, bool, bool]:
        """Combine the supervision plan with the actually supplied arrays.

        Args:
            edge_pairs (Optional[List[Tuple[int, int, int]]]): Input value.
            edge_targets (Optional[np.ndarray]): Input value.
            edge_label_pairs (Optional[List[Tuple[int, int, int]]]): Input value.
            edge_label_targets (Optional[np.ndarray]): Input value.
            auxiliary_edge_pairs (Optional[List[Tuple[int, int, int]]]): Input value.
            auxiliary_edge_targets (Optional[np.ndarray]): Input value.

        Returns:
            Tuple[bool, bool, bool]: Computed result.
        """
        planned_direct_edges = self._planned_enabled("direct_edges", False)
        planned_aux_locality = self._planned_enabled("auxiliary_locality", False)
        planned_edge_labels = self._planned_enabled(
            "edge_labels",
            edge_label_pairs is not None and edge_label_targets is not None,
        )

        effective_locality = planned_direct_edges and edge_pairs is not None and edge_targets is not None
        effective_auxiliary_locality = (
            planned_aux_locality and auxiliary_edge_pairs is not None and auxiliary_edge_targets is not None
        )
        effective_edge_labels = planned_edge_labels and edge_label_pairs is not None and edge_label_targets is not None
        return effective_locality, effective_auxiliary_locality, effective_edge_labels

    def _fit_scalers(self, X_array: np.ndarray, y_array: np.ndarray) -> None:
        self.x_scaler = MinMaxScaler()
        self.y_scaler = MinMaxScaler()
        self.x_scaler.fit(X_array.reshape(-1, X_array.shape[2]))
        if y_array.ndim == 3:
            self.y_scaler.fit(y_array.reshape(-1, y_array.shape[-1]))
        else:
            self.y_scaler.fit(y_array)

    @staticmethod
    def _build_padded_node_array(node_encodings_list: List[np.ndarray], max_num_rows: int) -> np.ndarray:
        if any(encoding.shape[0] > max_num_rows for encoding in node_encodings_list):
            raise ValueError(
                "node_encodings_list contains an example with more rows than the configured maximum "
                f"({max_num_rows})."
            )
        return np.stack(
            [
                np.pad(
                    x,
                    ((0, max_num_rows - x.shape[0]), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )
                for x in node_encodings_list
            ],
            axis=0,
        )

    def _transform_data(self, X_array: np.ndarray, y_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        batch_size, row_count, feature_count = X_array.shape
        X_scaled = self.x_scaler.transform(X_array.reshape(-1, feature_count)).reshape(batch_size, row_count, feature_count)
        y_scaled = self._transform_condition_array(y_array)
        return X_scaled, y_scaled

    def _transform_condition_array(self, y_array: np.ndarray) -> np.ndarray:
        if y_array.ndim == 3:
            cond_batch, token_count, cond_dim = y_array.shape
            return self.y_scaler.transform(y_array.reshape(-1, cond_dim)).reshape(cond_batch, token_count, cond_dim)
        return self.y_scaler.transform(y_array)

    def _inverse_transform_input(self, X_array: np.ndarray) -> np.ndarray:
        batch_size, row_count, feature_count = X_array.shape
        return self.x_scaler.inverse_transform(X_array.reshape(-1, feature_count)).reshape(batch_size, row_count, feature_count)

    def _fit_node_label_vocab(self, node_label_targets: List[np.ndarray]) -> None:
        flat_labels = [label for labels in node_label_targets for label in np.asarray(labels, dtype=object).tolist()]
        if len(flat_labels) == 0:
            self.node_label_classes_ = np.asarray([], dtype=object)
            self.node_label_to_index_ = {}
            self.use_node_label_head = False
            self.num_node_label_classes_ = 0
            return
        self.node_label_classes_ = np.unique(np.asarray(flat_labels, dtype=object))
        self.node_label_to_index_ = {label: idx for idx, label in enumerate(self.node_label_classes_)}
        self.num_node_label_classes_ = int(len(self.node_label_classes_))
        self.use_node_label_head = self.num_node_label_classes_ > 1

    def _fit_edge_label_vocab(self, edge_label_targets: np.ndarray) -> None:
        flat_labels = np.asarray(edge_label_targets, dtype=object).tolist()
        if len(flat_labels) == 0:
            self.edge_label_classes_ = np.asarray([], dtype=object)
            self.edge_label_to_index_ = {}
            self.use_edge_label_head = False
            return
        self.edge_label_classes_ = np.unique(np.asarray(flat_labels, dtype=object))
        self.edge_label_to_index_ = {label: idx for idx, label in enumerate(self.edge_label_classes_)}
        self.use_edge_label_head = len(self.edge_label_classes_) > 1

    def _encode_edge_label_targets(
        self,
        edge_label_targets: np.ndarray,
    ) -> np.ndarray:
        return np.asarray([self.edge_label_to_index_[label] for label in np.asarray(edge_label_targets, dtype=object)], dtype=np.int64)

    def _encode_node_label_targets(
        self,
        node_label_targets: List[np.ndarray],
        max_num_rows: int,
    ) -> np.ndarray:
        encoded = np.zeros((len(node_label_targets), max_num_rows), dtype=np.int64)
        for graph_idx, labels in enumerate(node_label_targets):
            labels = np.asarray(labels, dtype=object)
            for node_idx, label in enumerate(labels[:max_num_rows]):
                encoded[graph_idx, node_idx] = self.node_label_to_index_[label]
        return encoded

    def _compose_condition_array(self, graph_conditioning: GraphConditioningBatch) -> np.ndarray:
        """Compose a concrete NN conditioning matrix from explicit semantic fields.

        Args:
            graph_conditioning (GraphConditioningBatch): Input value.

        Returns:
            np.ndarray: Computed result.
        """
        graph_embeddings = np.asarray(graph_conditioning.graph_embeddings, dtype=float)
        if graph_embeddings.ndim == 1:
            graph_embeddings = graph_embeddings[:, None]
        node_counts = np.asarray(graph_conditioning.node_counts, dtype=float).reshape(-1, 1)
        edge_counts = np.asarray(graph_conditioning.edge_counts, dtype=float).reshape(-1, 1)
        condition_node_embeddings = graph_conditioning.condition_node_embeddings
        if condition_node_embeddings is not None:
            if isinstance(condition_node_embeddings, np.ndarray):
                condition_tokens = np.asarray(condition_node_embeddings, dtype=float)
                if condition_tokens.ndim != 3:
                    raise ValueError(
                        "condition_node_embeddings ndarray must have shape (B, M, C); "
                        f"received {condition_tokens.shape}."
                    )
            else:
                condition_node_embeddings = [
                    np.asarray(embedding, dtype=float)
                    for embedding in condition_node_embeddings
                ]
                if len(condition_node_embeddings) != len(graph_embeddings):
                    raise ValueError(
                        "condition_node_embeddings length must match graph_embeddings length "
                        f"({len(condition_node_embeddings)} != {len(graph_embeddings)})."
                    )
                max_tokens = max((embedding.shape[0] for embedding in condition_node_embeddings), default=0)
                feature_dims = {
                    int(embedding.shape[1])
                    for embedding in condition_node_embeddings
                    if embedding.ndim == 2
                }
                if len(feature_dims) != 1:
                    raise ValueError(
                        "All condition_node_embeddings entries must be 2D arrays with the same feature dimension."
                    )
                feature_dim = int(next(iter(feature_dims)))
                condition_tokens = np.zeros(
                    (len(condition_node_embeddings), max_tokens, feature_dim),
                    dtype=float,
                )
                for index, embedding in enumerate(condition_node_embeddings):
                    if embedding.ndim != 2:
                        raise ValueError(
                            "Each condition_node_embeddings entry must have shape (M_i, C); "
                            f"entry {index} has shape {embedding.shape}."
                        )
                    condition_tokens[index, :embedding.shape[0], :] = embedding
            if condition_tokens.shape[0] != graph_embeddings.shape[0]:
                raise ValueError(
                    "condition_node_embeddings batch size must match graph_embeddings batch size "
                    f"({condition_tokens.shape[0]} != {graph_embeddings.shape[0]})."
                )
            token_count = int(condition_tokens.shape[1])
            if token_count < 1:
                raise ValueError("condition_node_embeddings must contain at least one token per batch item.")
            if graph_conditioning.condition_node_presence_mask is None:
                active_mask = np.any(np.abs(condition_tokens) > 0.0, axis=2)
                active_mask[~np.any(active_mask, axis=1), 0] = True
            else:
                active_mask = np.asarray(graph_conditioning.condition_node_presence_mask, dtype=float)
                if active_mask.shape != condition_tokens.shape[:2]:
                    raise ValueError(
                        "condition_node_presence_mask must have shape (B, M) matching condition_node_embeddings "
                        f"({active_mask.shape} != {condition_tokens.shape[:2]})."
                    )
            repeated_graph_embeddings = np.repeat(graph_embeddings[:, None, :], token_count, axis=1)
            active_feature = np.asarray(active_mask, dtype=float).reshape(len(graph_embeddings), token_count, 1)
            repeated_node_counts = np.repeat(node_counts[:, None, :], token_count, axis=1)
            repeated_edge_counts = np.repeat(edge_counts[:, None, :], token_count, axis=1)
            return np.concatenate(
                [
                    condition_tokens,
                    repeated_graph_embeddings,
                    active_feature,
                    repeated_node_counts,
                    repeated_edge_counts,
                ],
                axis=2,
            )
        return np.concatenate([graph_embeddings, node_counts, edge_counts], axis=1)

    def _fit_target_encoder(self, targets: Sequence[Any]) -> None:
        if self.cfg_target_mode is None:
            raise ValueError(
                "CFG targets were provided, but cfg_target_mode is not set. "
                "Choose cfg_target_mode='classification' or cfg_target_mode='regression' "
                "to configure the classifier-free target-conditioning path explicitly."
            )
        targets_array = np.asarray(targets, dtype=object)
        unique_targets = np.unique(targets_array)
        if self.cfg_target_mode == "classification":
            self.target_mode_ = "classification"
            self.target_classes_ = unique_targets
            self.target_to_index_ = {
                target_value: int(index)
                for index, target_value in enumerate(self.target_classes_.tolist())
            }
            self.target_scaler_ = None
            self.target_condition_dim_ = int(len(self.target_classes_))
        else:
            self.target_mode_ = "regression"
            self.target_classes_ = None
            self.target_to_index_ = None
            self.target_scaler_ = MinMaxScaler()
            numeric_targets = np.asarray(targets, dtype=float).reshape(-1, 1)
            self.target_scaler_.fit(numeric_targets)
            self.target_condition_dim_ = 1
        self.guidance_enabled_ = True

    def _reset_target_encoder(self) -> None:
        self.target_mode_ = None
        self.target_classes_ = None
        self.target_to_index_ = None
        self.target_scaler_ = None
        self.target_condition_dim_ = 0
        self.target_condition_start_ = None
        self.guidance_enabled_ = False

    def _encode_targets(self, targets: Sequence[Any]) -> np.ndarray:
        if not self.guidance_enabled_ or self.target_mode_ is None:
            return np.zeros((len(targets), 0), dtype=float)
        if self.target_mode_ == "classification":
            encoded = np.zeros((len(targets), self.target_condition_dim_), dtype=float)
            for row, target in enumerate(targets):
                if target not in self.target_to_index_:
                    raise ValueError(f"Unknown classification target value: {target!r}")
                encoded[row, self.target_to_index_[target]] = 1.0
            return encoded
        numeric_targets = np.asarray(targets, dtype=float).reshape(-1, 1)
        return self.target_scaler_.transform(numeric_targets)

    def _normalize_desired_target(
        self,
        desired_target: Optional[Union[int, float, Sequence[Any]]],
        batch_size: int,
    ) -> Optional[List[Any]]:
        if desired_target is None:
            return None
        if isinstance(desired_target, (list, tuple, np.ndarray)):
            values = list(desired_target)
            if len(values) != batch_size:
                raise ValueError(
                    "desired_target sequence length must match the batch size "
                    f"(got {len(values)} values for batch size {batch_size})."
                )
            return values
        return [desired_target] * batch_size

    def _compute_binary_pos_weight(self, targets: Optional[np.ndarray], default: float = 1.0) -> float:
        """Compute a BCE positive-class weight from binary targets.

        Args:
            targets (Optional[np.ndarray]): Input value.
            default (float): Optional input value.

        Returns:
            float: Computed result.
        """
        if targets is None:
            return float(default)
        targets_array = np.asarray(targets, dtype=float).reshape(-1)
        if targets_array.size == 0:
            return float(default)
        positive = int(np.sum(targets_array >= 0.5))
        negative = int(targets_array.size - positive)
        if positive == 0:
            return float(default)
        if negative > positive:
            return float(negative) / float(positive)
        return 1.0

    @staticmethod
    def _build_train_val_subsets(dataset, *, train_on_all_examples: bool = False):
        """Create non-empty train/validation subsets for tiny datasets.

        For a single-example dataset, reuse the same sample for both training and
        validation so Lightning callbacks that monitor validation metrics still work.
        Deliberate overfit diagnostics can also reuse the complete dataset on both
        sides, ensuring every requested seen example contributes gradients.
        """
        dataset_size = len(dataset)
        if dataset_size < 1:
            raise ValueError("Training dataset must contain at least one example.")
        if train_on_all_examples:
            indices = list(range(dataset_size))
            subset = torch.utils.data.Subset(dataset, indices)
            return subset, subset
        if dataset_size == 1:
            single_index = [0]
            subset = torch.utils.data.Subset(dataset, single_index)
            return subset, subset

        train_size = int(0.9 * dataset_size)
        train_size = max(1, min(train_size, dataset_size - 1))
        indices = torch.randperm(dataset_size).tolist()
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        val_dataset = torch.utils.data.Subset(dataset, val_indices)
        return train_dataset, val_dataset

    def _require_fitted_for_prediction(self) -> None:
        if self.model is None or self.x_scaler is None or self.y_scaler is None or not self.is_setup_:
            raise RuntimeError(
                "ConditionalNodeFieldGenerator is not fitted. Call setup() or fit() before predict()."
            )

    def _require_trained_guidance_predictor(self) -> None:
        if self.guidance_predictor_ is None or self.guidance_predictor_mode_ is None:
            raise RuntimeError(
                "Separate guidance is not available. Call set_guidance_predictor() and "
                "train_guidance_predictor() first."
            )

    def _normalize_guidance_target(
        self,
        desired_target: Union[Any, Sequence[Any]],
        batch_size: int,
    ) -> List[Any]:
        if isinstance(desired_target, (list, tuple, np.ndarray)):
            values = list(desired_target)
            if len(values) != batch_size:
                raise ValueError(
                    "guidance target sequence length must match the batch size "
                    f"(got {len(values)} values for batch size {batch_size})."
                )
            return values
        return [desired_target] * batch_size

    def _infer_guidance_predictor_mode(self, targets: Sequence[Any], mode: Optional[str] = None) -> str:
        if mode is not None:
            normalized_mode = str(mode).strip().lower()
            if normalized_mode not in {"classification", "regression"}:
                raise ValueError(
                    f"guidance predictor mode must be 'classification' or 'regression' (got {mode!r})."
                )
            return normalized_mode
        raise ValueError(
            "guidance predictor mode must be provided explicitly. "
            "Choose mode='classification' or mode='regression'."
        )

    def _encode_guidance_class_targets(self, targets: Sequence[Any]) -> np.ndarray:
        if self.guidance_predictor_label_to_index_ is None:
            raise RuntimeError("Guidance predictor label mapping is not initialized.")
        encoded = np.empty(len(targets), dtype=np.int64)
        for index, target in enumerate(targets):
            if target not in self.guidance_predictor_label_to_index_:
                raise ValueError(f"Unknown guidance classification target value: {target!r}")
            encoded[index] = self.guidance_predictor_label_to_index_[target]
        return encoded

    def _scale_guidance_regression_targets(self, targets: Sequence[Any]) -> np.ndarray:
        if self.guidance_predictor_target_scaler_ is None:
            raise RuntimeError("Guidance predictor target scaler is not initialized.")
        numeric_targets = np.asarray(targets, dtype=float).reshape(-1, 1)
        return self.guidance_predictor_target_scaler_.transform(numeric_targets).reshape(-1)

    def setup(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Optional[Sequence[Any]] = None,
    ):
        node_encodings_list = node_batch.node_embeddings_list
        edge_pairs = node_batch.edge_pairs
        edge_targets = node_batch.edge_targets
        edge_label_pairs = node_batch.edge_label_pairs
        edge_label_targets = node_batch.edge_label_targets
        auxiliary_edge_pairs = node_batch.auxiliary_edge_pairs
        auxiliary_edge_targets = node_batch.auxiliary_edge_targets
        node_label_targets = node_batch.node_label_targets
        edge_label_plan = self._plan_channel("edge_labels")
        planned_direct_edges = self._planned_enabled("direct_edges", False)
        planned_aux_locality = self._planned_enabled("auxiliary_locality", False)
        planned_learned_edge_labels = (
            getattr(edge_label_plan, "mode", None) == "learned"
            if edge_label_plan is not None
            else edge_label_pairs is not None and edge_label_targets is not None
        )
        effective_locality, effective_auxiliary_locality, effective_edge_labels = self._effective_supervision_flags(
            edge_pairs,
            edge_targets,
            edge_label_pairs,
            edge_label_targets,
            auxiliary_edge_pairs,
            auxiliary_edge_targets,
        )
        auxiliary_locality_plan = self._plan_channel("auxiliary_locality")
        planned_horizon = (
            getattr(auxiliary_locality_plan, "horizon", None)
            if effective_auxiliary_locality and auxiliary_locality_plan is not None
            else None
        )
        self.locality_horizon_ = int(planned_horizon if planned_horizon is not None else 1)
        if planned_direct_edges and not effective_locality and self.verbose:
            verbose_log(
                self,
                "Direct-edge channel planned as learned, but usable edge_pairs/edge_targets were not supplied.",
                level=1,
            )
        if planned_aux_locality and not effective_auxiliary_locality and self.verbose:
            verbose_log(
                self,
                "Auxiliary-locality channel planned as learned, but usable auxiliary_edge_pairs/auxiliary_edge_targets were not supplied.",
                level=1,
            )
        if planned_learned_edge_labels and not effective_edge_labels and self.verbose:
            verbose_log(
                self,
                "Edge-label channel planned as learned, but usable edge_label_pairs/edge_label_targets were not supplied.",
                level=1,
            )
        if not effective_locality:
            edge_pairs = None
            edge_targets = None
        if not effective_auxiliary_locality:
            auxiliary_edge_pairs = None
            auxiliary_edge_targets = None
        if not effective_edge_labels:
            edge_label_pairs = None
            edge_label_targets = None

        max_num_rows = max(x.shape[0] for x in node_encodings_list)
        self.number_of_rows_per_example = max_num_rows

        X_array = self._build_padded_node_array(node_encodings_list, max_num_rows)
        base_condition_array = self._compose_condition_array(graph_conditioning)
        self.target_condition_start_ = int(base_condition_array.shape[-1])
        if targets is not None:
            if len(targets) != len(node_encodings_list):
                raise ValueError(
                    "targets length must match node batch size "
                    f"(got {len(targets)} targets for {len(node_encodings_list)} graphs)."
                )
            self._fit_target_encoder(targets)
            target_condition_array = self._encode_targets(targets)
            if base_condition_array.ndim == 3:
                target_condition_array = np.repeat(
                    target_condition_array[:, None, :],
                    base_condition_array.shape[1],
                    axis=1,
                )
                y_array = np.concatenate([base_condition_array, target_condition_array], axis=2)
            else:
                y_array = np.concatenate([base_condition_array, target_condition_array], axis=1)
        else:
            self._reset_target_encoder()
            y_array = base_condition_array
        self.condition_token_count = int(base_condition_array.shape[1]) if base_condition_array.ndim == 3 else 1
        valid_mask = np.asarray(node_batch.node_presence_mask, dtype=bool)

        encoded_node_label_targets = None
        if node_label_targets is not None:
            self._fit_node_label_vocab(node_label_targets)
            encoded_node_label_targets = self._encode_node_label_targets(node_label_targets, max_num_rows)
            self.base_condition_feature_dimension = base_condition_array.shape[-1]
        else:
            self.base_condition_feature_dimension = base_condition_array.shape[-1]
            self.use_node_label_head = False
            self.num_node_label_classes_ = 0
            self.node_label_classes_ = None
            self.node_label_to_index_ = None

        if edge_label_targets is not None:
            self._fit_edge_label_vocab(edge_label_targets)
        else:
            self.use_edge_label_head = False
            self.edge_label_classes_ = None
            self.edge_label_to_index_ = None

        self.condition_feature_dimension = y_array.shape[-1]
        self.node_count_condition_index_ = int(base_condition_array.shape[-1] - 2)
        self.edge_count_condition_index_ = int(base_condition_array.shape[-1] - 1)
        self.base_condition_scaler_ = MinMaxScaler()
        if base_condition_array.ndim == 3:
            self.base_condition_scaler_.fit(base_condition_array.reshape(-1, base_condition_array.shape[-1]))
        else:
            self.base_condition_scaler_.fit(base_condition_array)

        self._fit_scalers(X_array, y_array)

        ones = int(valid_mask.sum())
        zeros = int(valid_mask.size) - ones
        if ones == 0:
            exist_pos_weight = float(self.default_exist_pos_weight)
        elif zeros > ones:
            exist_pos_weight = float(zeros) / float(ones)
        else:
            exist_pos_weight = 1.0
        edge_pos_weight = self._compute_binary_pos_weight(edge_targets, default=1.0)
        auxiliary_edge_pos_weight = self._compute_binary_pos_weight(auxiliary_edge_targets, default=1.0)

        deg_column = np.asarray(node_batch.node_degree_targets, dtype=float).reshape(-1, 1)
        degree_scaler = MinMaxScaler().fit(deg_column)
        deg_min_val = degree_scaler.data_min_[0]
        deg_range_val = degree_scaler.data_range_[0]
        if deg_range_val == 0:
            deg_range_val = 1e-8

        X_scaled, y_scaled = self._transform_data(X_array, y_array)
        self.input_feature_dimension = X_scaled.shape[2]
        self.D_max = int(np.asarray(node_batch.node_degree_targets, dtype=np.int64).max())
        valid_exist_targets = valid_mask[valid_mask]
        all_same_node_size = np.all(valid_mask.sum(axis=1) == valid_mask.sum(axis=1)[0])
        disable_existence = (
            all_same_node_size
            and valid_exist_targets.size > 0
            and np.all(valid_exist_targets == valid_exist_targets.flat[0])
        )
        self.use_existence_head = not disable_existence
        if disable_existence:
            self.constant_existence_value = float(valid_exist_targets.flat[0])
            verbose_log(
                self,
                "Existence supervision disabled: all training graphs have the same node count "
                "and the valid existence target is constant.",
            )
        else:
            self.constant_existence_value = 1.0

        if self.verbose:
            lambda_summary = [
                f"degree={self.lambda_degree_importance:.3f}",
                f"node_exist={self.lambda_node_exist_importance:.3f}",
                f"node_count={self.lambda_node_count_importance:.3f}",
                f"node_label={self.lambda_node_label_importance:.3f}",
                f"edge_label={self.lambda_edge_label_importance:.3f}",
                f"direct_edge={self.lambda_direct_edge_importance:.3f}",
                f"edge_count={self.lambda_edge_count_importance:.3f}",
                f"deg_edge_consistency={self.lambda_degree_edge_consistency_importance:.3f}",
                f"aux_edge={self.lambda_auxiliary_edge_importance:.3f}",
            ]
            verbose_log(self, "Lambda settings: " + ", ".join(lambda_summary))
            if effective_locality:
                verbose_log(self, "Direct edge supervision enabled: horizon-1 edge presence will be learned and used by the decoder.")
                if self.lambda_edge_count_importance > 0.0:
                    verbose_log(
                        self,
                        "Soft edge-count supervision enabled: "
                        f"lambda_edge_count_importance={self.lambda_edge_count_importance:.3f}.",
                    )
                if self.lambda_node_count_importance > 0.0:
                    verbose_log(
                        self,
                        "Soft node-count supervision enabled: "
                        f"lambda_node_count_importance={self.lambda_node_count_importance:.3f}.",
                    )
                if self.lambda_degree_edge_consistency_importance > 0.0:
                    verbose_log(
                        self,
                        "Degree/edge-count consistency supervision enabled: "
                        f"lambda_degree_edge_consistency_importance="
                        f"{self.lambda_degree_edge_consistency_importance:.3f}.",
                    )
            elif planned_direct_edges:
                verbose_log(self, "Direct edge supervision disabled at setup time: the plan requested it but usable training pairs were not supplied.")
            else:
                verbose_log(self, "Direct edge supervision disabled: the supervision plan does not request horizon-1 edge prediction.")
            if self.lambda_node_count_importance > 0.0 and not self.use_existence_head:
                verbose_log(
                    self,
                    "Soft node-count supervision requested, but the existence head is disabled; "
                    "the node-count loss will be skipped.",
                )
            if self.lambda_edge_count_importance > 0.0 and not effective_locality:
                verbose_log(
                    self,
                    "Soft edge-count supervision requested, but no direct edge head is active; "
                    "the edge-count loss will be skipped.",
                )

            if effective_auxiliary_locality:
                verbose_log(self, "Auxiliary locality supervision enabled: higher-horizon locality pairs will be used only as an encoding regularizer.")
            elif effective_locality:
                verbose_log(self, "Auxiliary locality supervision disabled: only direct edge supervision will be used; no extra locality head is trained.")
            elif planned_aux_locality:
                verbose_log(self, "Auxiliary locality supervision disabled at setup time: the plan requested it but usable higher-horizon pairs were not supplied.")
            else:
                verbose_log(self, "Auxiliary locality supervision disabled: the supervision plan does not request higher-horizon locality regularization.")

            if self.use_edge_label_head and effective_edge_labels:
                verbose_log(
                    self,
                    "Edge-label supervision enabled: discrete edge labels will be predicted by the generator."
                )
            elif planned_learned_edge_labels:
                verbose_log(self, "Edge-label supervision disabled at setup time: the plan requested it but usable labelled edges were not supplied.")
            elif edge_label_plan is not None and edge_label_plan.mode == "constant":
                verbose_log(
                    self,
                    f"Edge-label supervision collapsed to a constant label: {edge_label_plan.constant_value}."
                )
            elif edge_label_targets is not None:
                verbose_log(
                    self,
                    "Edge-label supervision collapsed to a constant label: no edge-label head will be trained."
                )
            else:
                verbose_log(self, "Edge-label supervision disabled: the supervision plan does not request learned edge-label prediction.")
            if effective_locality:
                verbose_log(self, f"Direct-edge BCE positive weight: {edge_pos_weight:.3f}.")
            if effective_auxiliary_locality:
                verbose_log(self, f"Auxiliary-locality BCE positive weight: {auxiliary_edge_pos_weight:.3f}.")

        self._require_training_dependencies()
        self.model = ConditionalNodeFieldModule(
            number_of_rows_per_example=self.number_of_rows_per_example,
            input_feature_dimension=self.input_feature_dimension,
            condition_feature_dimension=self.condition_feature_dimension,
            latent_embedding_dimension=self.latent_embedding_dimension,
            number_of_transformer_layers=self.number_of_transformer_layers,
            transformer_attention_head_count=self.transformer_attention_head_count,
            transformer_dropout=self.transformer_dropout,
            learning_rate=self.learning_rate,
            verbose=self.verbose,
            verbose_epoch_interval=self.verbose_epoch_interval,
            important_feature_index=self.important_feature_index,
            max_degree=self.D_max,
            lambda_degree_importance=self.lambda_degree_importance,
            lambda_embedding_mixture_importance=getattr(self, "lambda_embedding_mixture_importance", 0.0),
            embedding_mixture_components=getattr(self, "embedding_mixture_components", 32),
            embedding_mixture_concentration=getattr(self, "embedding_mixture_concentration", 16.0),
            degree_temperature=self.degree_temperature,
            degree_min_val=deg_min_val,
            degree_range_val=deg_range_val,
            lambda_node_exist_importance=self.lambda_node_exist_importance,
            lambda_node_count_importance=self.lambda_node_count_importance,
            lambda_node_label_importance=self.lambda_node_label_importance,
            lambda_edge_label_importance=self.lambda_edge_label_importance,
            use_locality_supervision=effective_locality,
            lambda_direct_edge_importance=self.lambda_direct_edge_importance,
            lambda_edge_count_importance=self.lambda_edge_count_importance,
            lambda_degree_edge_consistency_importance=self.lambda_degree_edge_consistency_importance,
            use_auxiliary_locality_supervision=effective_auxiliary_locality,
            lambda_auxiliary_edge_importance=self.lambda_auxiliary_edge_importance,
            exist_pos_weight=exist_pos_weight,
            edge_pos_weight=edge_pos_weight,
            auxiliary_edge_pos_weight=auxiliary_edge_pos_weight,
            num_node_label_classes=self.num_node_label_classes_,
            use_node_label_head=self.use_node_label_head,
            num_edge_label_classes=0 if self.edge_label_classes_ is None else len(self.edge_label_classes_),
            use_edge_label_head=self.use_edge_label_head,
            node_field_mode=getattr(self, "node_field_mode", "baseline"),
            recurrent_hidden_dimension=getattr(self, "recurrent_hidden_dimension", None),
            recurrent_training_steps=getattr(self, "recurrent_training_steps", 8),
            recurrent_detach_interval=getattr(self, "recurrent_detach_interval", 4),
            recurrent_update_scale=getattr(self, "recurrent_update_scale", 1.0),
            recurrent_initial_state=getattr(self, "recurrent_initial_state", 'zeros'),
            recurrent_state_normalization=getattr(self, "recurrent_state_normalization", True),
            recurrent_corruption_schedule=getattr(self, "recurrent_corruption_schedule", 'annealed'),
            recurrent_sigma_min=getattr(self, "recurrent_sigma_min", 0.02),
            recurrent_sigma_max=getattr(self, "recurrent_sigma_max", None),
            recurrent_supervise_all_steps=getattr(self, "recurrent_supervise_all_steps", True),
            recurrent_loss_discount=getattr(self, "recurrent_loss_discount", 1.0),
            node_field_sigma=self.node_field_sigma,
            normalize_node_inputs=getattr(self,"normalize_node_inputs",True),
            sparse_supervision_mask_ratio=self.sparse_supervision_mask_ratio,
            sampling_step_size=self.sampling_step_size,
            sampling_steps=self.sampling_steps,
            langevin_noise_scale=self.langevin_noise_scale,
            pool_condition_tokens=self.pool_condition_tokens,
            guidance_enabled=self.guidance_enabled_,
            target_condition_start_index=self.target_condition_start_,
            target_condition_feature_count=self.target_condition_dim_,
            node_count_condition_index=self.node_count_condition_index_,
            node_count_condition_scale=float(self.y_scaler.scale_[self.node_count_condition_index_]),
            node_count_condition_min=float(self.y_scaler.min_[self.node_count_condition_index_]),
            edge_count_condition_index=self.edge_count_condition_index_,
            edge_count_condition_scale=float(self.y_scaler.scale_[self.edge_count_condition_index_]),
            edge_count_condition_min=float(self.y_scaler.min_[self.edge_count_condition_index_]),
            cfg_condition_dropout_prob=self.cfg_condition_dropout_prob,
            cfg_null_target_strategy=self.cfg_null_target_strategy,
            early_stopping_ema_alpha=self.early_stopping_ema_alpha,
        )
        self.model.use_existence_head = self.use_existence_head
        self.model.constant_existence_value = self.constant_existence_value
        self.edge_pos_weight_ = float(edge_pos_weight)
        self.auxiliary_edge_pos_weight_ = float(auxiliary_edge_pos_weight)
        if int(self.verbose) >= 1:
            parameter_count = sum(param.numel() for param in self.model.parameters())
            trainable_parameter_count = sum(
                param.numel() for param in self.model.parameters() if param.requires_grad
            )
            parameter_size_mb = sum(
                param.numel() * param.element_size() for param in self.model.parameters()
            ) / 1_000_000
            trainable_parameter_size_mb = sum(
                param.numel() * param.element_size()
                for param in self.model.parameters()
                if param.requires_grad
            ) / 1_000_000
            verbose_log(
                self,
                "ANN size: "
                f"parameters={parameter_count:,}, "
                f"trainable={trainable_parameter_count:,}, "
                f"parameter_size={parameter_size_mb:.2f} MB, "
                f"trainable_size={trainable_parameter_size_mb:.2f} MB.",
                level=1,
            )
        self.is_setup_ = True

    def _build_processed_training_payload(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Transform one supervision batch using the already-fitted warmup schema."""
        if not self.is_setup_:
            raise RuntimeError("ConditionalNodeFieldGenerator must be setup() before processing streamed batches.")
        node_encodings_list = node_batch.node_embeddings_list
        edge_pairs = node_batch.edge_pairs
        edge_targets = node_batch.edge_targets
        edge_label_pairs = node_batch.edge_label_pairs
        edge_label_targets = node_batch.edge_label_targets
        auxiliary_edge_pairs = node_batch.auxiliary_edge_pairs
        auxiliary_edge_targets = node_batch.auxiliary_edge_targets
        node_label_targets = node_batch.node_label_targets

        X_array = self._build_padded_node_array(node_encodings_list, self.number_of_rows_per_example)
        base_condition_array = self._compose_condition_array(graph_conditioning)
        if self.guidance_enabled_:
            if targets is None:
                if int(self.verbose) >= 1:
                    verbose_log(
                        self,
                        "Guidance targets were not provided at fit time; using unconditional (null) targets.",
                        level=1,
                    )
                target_condition_array = np.zeros((len(base_condition_array), self.target_condition_dim_), dtype=float)
            else:
                if len(targets) != len(base_condition_array):
                    raise ValueError(
                        "targets length must match node batch size "
                        f"(got {len(targets)} targets for {len(base_condition_array)} graphs)."
                    )
                target_condition_array = self._encode_targets(targets)
            if base_condition_array.ndim == 3:
                target_condition_array = np.repeat(
                    target_condition_array[:, None, :],
                    base_condition_array.shape[1],
                    axis=1,
                )
                y_array = np.concatenate([base_condition_array, target_condition_array], axis=2)
            else:
                y_array = np.concatenate([base_condition_array, target_condition_array], axis=1)
        else:
            y_array = base_condition_array
        mask_array = np.asarray(node_batch.node_presence_mask, dtype=bool)
        degree_target_array = np.asarray(node_batch.node_degree_targets, dtype=np.int64)
        encoded_node_label_targets = None
        encoded_edge_label_targets = None
        if node_label_targets is not None and self.use_node_label_head and self.num_node_label_classes_ > 0:
            encoded_node_label_targets = self._encode_node_label_targets(
                node_label_targets,
                self.number_of_rows_per_example,
            )
        if edge_label_targets is not None and self.use_edge_label_head and self.edge_label_to_index_ is not None:
            encoded_edge_label_targets = self._encode_edge_label_targets(edge_label_targets)
        X_scaled, y_scaled = self._transform_data(X_array, y_array)

        effective_locality, effective_auxiliary_locality, effective_edge_labels = self._effective_supervision_flags(
            edge_pairs,
            edge_targets,
            edge_label_pairs,
            encoded_edge_label_targets,
            auxiliary_edge_pairs,
            auxiliary_edge_targets,
        )
        return {
            "X_scaled": X_scaled,
            "y_scaled": y_scaled,
            "mask_array": mask_array,
            "degree_target_array": degree_target_array,
            "edge_pairs": edge_pairs,
            "edge_targets": edge_targets,
            "edge_label_pairs": edge_label_pairs,
            "encoded_edge_label_targets": encoded_edge_label_targets,
            "auxiliary_edge_pairs": auxiliary_edge_pairs,
            "auxiliary_edge_targets": auxiliary_edge_targets,
            "encoded_node_label_targets": encoded_node_label_targets,
            "effective_locality": effective_locality,
            "effective_auxiliary_locality": effective_auxiliary_locality,
            "effective_edge_labels": effective_edge_labels,
        }

    def _build_dataset_from_processed_payload(self, payload: Dict[str, Any]):
        """Build the materialized dataset matching the processed batch payload."""
        X_scaled = payload["X_scaled"]
        y_scaled = payload["y_scaled"]
        mask_array = payload["mask_array"]
        degree_target_array = payload["degree_target_array"]
        encoded_node_label_targets = payload["encoded_node_label_targets"]
        if (
            payload["effective_locality"]
            or payload["effective_auxiliary_locality"]
            or payload["effective_edge_labels"]
        ):
            return ConditionalNodeFieldGraphWithEdgesDataset(
                X_scaled,
                y_scaled,
                payload["edge_pairs"],
                payload["edge_targets"],
                payload["edge_label_pairs"],
                payload["encoded_edge_label_targets"],
                payload["auxiliary_edge_pairs"],
                payload["auxiliary_edge_targets"],
                mask_array,
                degree_target_array,
                encoded_node_label_targets,
            )
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_scaled, dtype=torch.float32)
        mask_tensor = torch.tensor(mask_array, dtype=torch.bool)
        degree_tensor = torch.tensor(degree_target_array, dtype=torch.long)
        if encoded_node_label_targets is None:
            return TensorDataset(X_tensor, y_tensor, mask_tensor, degree_tensor)
        label_tensor = torch.tensor(encoded_node_label_targets, dtype=torch.long)
        return TensorDataset(X_tensor, y_tensor, mask_tensor, degree_tensor, label_tensor)

    def _collate_processed_payload(self, payload: Dict[str, Any]):
        """Convert one processed payload into a single batch tuple for streamed training."""
        dataset = self._build_dataset_from_processed_payload(payload)
        if isinstance(dataset, ConditionalNodeFieldGraphWithEdgesDataset):
            batch = [dataset[idx] for idx in range(len(dataset))]
            return collate_conditional_node_field_graph_with_edges(batch)
        return dataset.tensors

    def _build_validation_loader(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Optional[Sequence[Any]] = None,
    ):
        """Build the fixed warmup validation loader used by streamed training."""
        payload = self._build_processed_training_payload(
            node_batch=node_batch,
            graph_conditioning=graph_conditioning,
            targets=targets,
        )
        dataset = self._build_dataset_from_processed_payload(payload)
        if isinstance(dataset, ConditionalNodeFieldGraphWithEdgesDataset):
            return DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                collate_fn=collate_conditional_node_field_graph_with_edges,
            )
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

    def _run_training(
        self,
        train_loader,
        val_loader,
        *,
        ckpt_path: Optional[str],
        context: str,
        train_loader_length: int,
        suppress_non_batch_output: bool = True,
        snapshot_frequency: Optional[str] = "epoch",
    ) -> None:
        """Execute Lightning training and restore the best checkpoint when configured."""
        self._ensure_training_coordinator().run_training(
            train_loader,
            val_loader,
            ckpt_path=ckpt_path,
            context=context,
            train_loader_length=train_loader_length,
            training_policy=self._current_training_policy(
                suppress_non_batch_output=suppress_non_batch_output,
            ),
            checkpoint_policy=self._current_checkpoint_policy(),
            metrics_policy=self.metrics_policy_,
            snapshot_frequency=snapshot_frequency,
        )

    def fit_from_prebuilt_batches(
        self,
        validation_node_batch: NodeGenerationBatch,
        validation_graph_conditioning: GraphConditioningBatch,
        batch_iter_factory,
        ckpt_path: Optional[str] = None,
    ):
        """Train from a source-backed stream of already-schema-compatible batches."""
        if ckpt_path is not None:
            ckpt_path = os.path.expanduser(str(ckpt_path))
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")
        return self._ensure_training_coordinator().fit_from_prebuilt_batches(
            validation_node_batch,
            validation_graph_conditioning,
            batch_iter_factory,
            ckpt_path=ckpt_path,
        )

    def fit(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Optional[Sequence[Any]] = None,
        ckpt_path: Optional[str] = None,
    ):
        """Train the node-field model on a prepared batch and optional guidance targets."""
        if ckpt_path is not None:
            ckpt_path = os.path.expanduser(str(ckpt_path))
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")
        return self._ensure_training_coordinator().fit(
            node_batch,
            graph_conditioning,
            targets=targets,
            ckpt_path=ckpt_path,
        )

    def set_guidance_predictor(
        self,
        mode: str,
        output_dimension: Optional[int] = None,
        hidden_dimension: Optional[int] = None,
    ) -> None:
        self._require_fitted_for_prediction()
        self.device = next(self.model.parameters()).device
        predictor_mode = self._infer_guidance_predictor_mode([], mode=mode)
        predictor_output_dimension = int(output_dimension or 0)
        if predictor_mode == "classification":
            if predictor_output_dimension < 2:
                raise ValueError(
                    "classification guidance predictors require output_dimension >= 2 "
                    f"(got {predictor_output_dimension})."
                )
        else:
            if predictor_output_dimension == 0:
                predictor_output_dimension = 1
            if predictor_output_dimension != 1:
                raise ValueError(
                    "regression guidance predictors require output_dimension == 1 "
                    f"(got {predictor_output_dimension})."
                )
        predictor_hidden_dimension = (
            max(64, 2 * self.latent_embedding_dimension)
            if hidden_dimension is None
            else int(hidden_dimension)
        )
        if int(getattr(self, "condition_token_count", 1)) != 1:
            raise RuntimeError(
                "Separate post-hoc guidance predictors currently require vector conditioning; "
                "tokenized cross-attention conditioning is supported for node generation and CFG only."
            )
        self.guidance_predictor_ = GuidancePredictorMLP(
            number_of_rows_per_example=self.number_of_rows_per_example,
            input_feature_dimension=self.input_feature_dimension,
            condition_feature_dimension=self.base_condition_feature_dimension,
            output_dimension=predictor_output_dimension,
            hidden_dimension=predictor_hidden_dimension,
            dropout=self.transformer_dropout,
        ).to(self.device)
        self.guidance_predictor_mode_ = predictor_mode
        self.guidance_predictor_output_dimension_ = predictor_output_dimension
        self.guidance_predictor_label_to_index_ = None
        self.guidance_predictor_classes_ = None
        self.guidance_predictor_target_scaler_ = None

    def set_guidance_classifier(self, num_classes: int, hidden_dimension: Optional[int] = None) -> None:
        self.set_guidance_predictor(
            mode="classification",
            output_dimension=int(num_classes),
            hidden_dimension=hidden_dimension,
        )

    def train_guidance_predictor(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Sequence[Any],
        mode: Optional[str] = None,
        learning_rate: float = 1e-3,
        maximum_epochs: int = 30,
        batch_size: Optional[int] = None,
        noise_scale: Optional[float] = None,
    ) -> None:
        self.train_guidance_predictor_from_embeddings(
            node_embeddings_list=node_batch.node_embeddings_list,
            graph_conditioning=graph_conditioning,
            targets=targets,
            mode=mode,
            learning_rate=learning_rate,
            maximum_epochs=maximum_epochs,
            batch_size=batch_size,
            noise_scale=noise_scale,
        )

    def train_guidance_predictor_from_embeddings(
        self,
        node_embeddings_list: List[np.ndarray],
        graph_conditioning: GraphConditioningBatch,
        targets: Sequence[Any],
        mode: Optional[str] = None,
        learning_rate: float = 1e-3,
        maximum_epochs: int = 30,
        batch_size: Optional[int] = None,
        noise_scale: Optional[float] = None,
    ) -> None:
        self._require_fitted_for_prediction()
        self.device = next(self.model.parameters()).device
        targets_array = np.asarray(targets, dtype=object)
        if targets_array.shape[0] != len(node_embeddings_list):
            raise ValueError(
                "targets length must match node embedding batch size "
                f"(got {targets_array.shape[0]} targets for {len(node_embeddings_list)} graphs)."
            )
        predictor_mode = self._infer_guidance_predictor_mode(targets_array.tolist(), mode=mode)
        unique_targets = np.unique(targets_array)
        if predictor_mode == "classification":
            if unique_targets.size < 2:
                raise ValueError("Classification guidance requires at least two distinct target classes.")
            if self.guidance_predictor_ is None or self.guidance_predictor_mode_ != "classification":
                self.set_guidance_predictor(
                    mode="classification",
                    output_dimension=int(unique_targets.size),
                )
            if unique_targets.size > self.guidance_predictor_output_dimension_:
                raise ValueError(
                    "Configured guidance classifier does not have enough output classes "
                    f"({self.guidance_predictor_output_dimension_} for {unique_targets.size} targets)."
                )
            self.guidance_predictor_classes_ = unique_targets
            self.guidance_predictor_label_to_index_ = {
                label: int(index) for index, label in enumerate(unique_targets.tolist())
            }
            self.guidance_predictor_target_scaler_ = None
            transformed_targets = self._encode_guidance_class_targets(targets_array.tolist())
        else:
            if self.guidance_predictor_ is None or self.guidance_predictor_mode_ != "regression":
                self.set_guidance_predictor(mode="regression", output_dimension=1)
            self.guidance_predictor_classes_ = None
            self.guidance_predictor_label_to_index_ = None
            self.guidance_predictor_target_scaler_ = MinMaxScaler()
            numeric_targets = np.asarray(targets, dtype=float).reshape(-1, 1)
            self.guidance_predictor_target_scaler_.fit(numeric_targets)
            transformed_targets = self._scale_guidance_regression_targets(targets_array.tolist())
        padded_nodes = self._build_padded_node_array(
            node_embeddings_list,
            self.number_of_rows_per_example,
        )
        node_states = self.x_scaler.transform(
            padded_nodes.reshape(-1, padded_nodes.shape[-1])
        ).reshape(padded_nodes.shape)
        base_condition_array = self._compose_condition_array(graph_conditioning)
        if self.base_condition_scaler_ is None:
            self.base_condition_scaler_ = MinMaxScaler().fit(base_condition_array)
        base_condition_scaled = self.base_condition_scaler_.transform(base_condition_array)
        dataset = TensorDataset(
            torch.tensor(node_states, dtype=torch.float32),
            torch.tensor(base_condition_scaled, dtype=torch.float32),
            torch.tensor(
                transformed_targets,
                dtype=torch.long if predictor_mode == "classification" else torch.float32,
            ),
        )
        train_dataset, val_dataset = self._build_train_val_subsets(dataset)
        classifier_batch_size = int(batch_size if batch_size is not None else self.batch_size)
        train_loader = DataLoader(train_dataset, batch_size=classifier_batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=classifier_batch_size, shuffle=False)
        optimizer = torch.optim.Adam(self.guidance_predictor_.parameters(), lr=float(learning_rate))
        effective_noise_scale = self.guidance_predictor_noise_scale_ if noise_scale is None else float(noise_scale)
        best_state = None
        best_val_loss = None
        for _ in range(int(maximum_epochs)):
            self.guidance_predictor_.train()
            for batch_nodes, batch_condition, batch_targets in train_loader:
                batch_nodes = batch_nodes.to(self.device)
                batch_condition = batch_condition.to(self.device)
                batch_targets = batch_targets.to(self.device)
                noisy_nodes = batch_nodes
                if effective_noise_scale > 0.0:
                    noisy_nodes = batch_nodes + effective_noise_scale * torch.randn_like(batch_nodes)
                optimizer.zero_grad()
                prediction = self.guidance_predictor_(noisy_nodes, batch_condition)
                if predictor_mode == "classification":
                    loss = F.cross_entropy(prediction, batch_targets)
                else:
                    loss = F.mse_loss(prediction.squeeze(-1), batch_targets)
                loss.backward()
                optimizer.step()
            self.guidance_predictor_.eval()
            val_loss_total = 0.0
            val_count = 0
            with torch.no_grad():
                for batch_nodes, batch_condition, batch_targets in val_loader:
                    batch_nodes = batch_nodes.to(self.device)
                    batch_condition = batch_condition.to(self.device)
                    batch_targets = batch_targets.to(self.device)
                    prediction = self.guidance_predictor_(batch_nodes, batch_condition)
                    if predictor_mode == "classification":
                        batch_loss = F.cross_entropy(prediction, batch_targets, reduction="sum")
                    else:
                        squared_error = torch.square(prediction.squeeze(-1) - batch_targets)
                        batch_loss = squared_error.sum()
                    val_loss_total += float(batch_loss.item())
                    val_count += int(batch_targets.numel())
            mean_val_loss = val_loss_total / max(val_count, 1)
            if best_val_loss is None or mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.guidance_predictor_.state_dict().items()
                }
        if best_state is not None:
            self.guidance_predictor_.load_state_dict(best_state)
            self.guidance_predictor_.to(self.device)

    def train_guidance_classifier(
        self,
        node_batch: NodeGenerationBatch,
        graph_conditioning: GraphConditioningBatch,
        targets: Sequence[Any],
        learning_rate: float = 1e-3,
        maximum_epochs: int = 30,
        batch_size: Optional[int] = None,
        noise_scale: Optional[float] = None,
    ) -> None:
        self.train_guidance_predictor(
            node_batch=node_batch,
            graph_conditioning=graph_conditioning,
            targets=targets,
            mode="classification",
            learning_rate=learning_rate,
            maximum_epochs=maximum_epochs,
            batch_size=batch_size,
            noise_scale=noise_scale,
        )

    def _classification_guidance_gradient(
        self,
        x: torch.Tensor,
        base_condition: torch.Tensor,
        desired_class_indices: torch.Tensor,
    ) -> torch.Tensor:
        self._require_trained_guidance_predictor()
        if self.guidance_predictor_mode_ != "classification":
            raise RuntimeError(
                "Classification guidance was requested, but the trained guidance predictor is not a classifier."
            )
        logits = self.guidance_predictor_(x, base_condition)
        log_probs = F.log_softmax(logits, dim=1)
        selected = log_probs.gather(1, desired_class_indices.unsqueeze(1)).sum()
        grad = torch.autograd.grad(selected, x, retain_graph=True)[0]
        return grad

    def _regression_guidance_gradient(
        self,
        x: torch.Tensor,
        base_condition: torch.Tensor,
        desired_target_values: torch.Tensor,
    ) -> torch.Tensor:
        self._require_trained_guidance_predictor()
        if self.guidance_predictor_mode_ != "regression":
            raise RuntimeError(
                "Regression guidance was requested, but the trained guidance predictor is not a regressor."
            )
        prediction = self.guidance_predictor_(x, base_condition).squeeze(-1)
        objective = -torch.square(prediction - desired_target_values).sum()
        grad = torch.autograd.grad(objective, x, retain_graph=True)[0]
        return grad

    @staticmethod
    def _tensor_batch_to_numpy_list(
        batch_tensor: Optional[torch.Tensor],
    ) -> Optional[List[np.ndarray]]:
        if batch_tensor is None:
            return None
        batch_array = batch_tensor.cpu().numpy()
        return [batch_array[index] for index in range(batch_array.shape[0])]

    def _build_generated_node_batch(self, gen_orig: np.ndarray) -> GeneratedNodeBatch:
        node_presence_mask = getattr(self.model, "_last_node_presence_mask", None)
        node_existence_probabilities = getattr(self.model, "_last_node_existence_probabilities", None)
        if node_presence_mask is None:
            node_presence_mask = np.ones(
                (len(gen_orig), gen_orig.shape[1]),
                dtype=bool,
            )
        else:
            node_presence_mask = node_presence_mask.cpu().numpy()
        if node_existence_probabilities is None:
            node_existence_probabilities = node_presence_mask.astype(float, copy=True)
        else:
            node_existence_probabilities = node_existence_probabilities.cpu().numpy()

        deg_classes = getattr(self.model, "_last_deg_classes", None)
        node_degree_predictions = None if deg_classes is None else deg_classes.cpu().numpy()

        label_classes = getattr(self.model, "_last_node_label_classes", None)
        node_label_logits = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_node_label_logits", None)
        )
        node_label_probabilities = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_node_label_probabilities", None)
        )
        predicted_node_labels = None
        self.last_predicted_node_label_classes_ = None
        self.last_predicted_node_label_logits_ = node_label_logits
        self.last_predicted_node_label_probabilities_ = node_label_probabilities
        self.last_predicted_node_existence_probabilities_ = node_existence_probabilities
        if label_classes is not None and self.node_label_classes_ is not None:
            label_classes = label_classes.cpu().numpy()
            predicted_node_labels = [
                self.node_label_classes_[label_classes[index]]
                for index in range(label_classes.shape[0])
            ]
            self.last_predicted_node_label_classes_ = predicted_node_labels

        edge_probability_matrices = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_edge_probability_matrices", None)
        )
        edge_existence_probabilities = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_edge_existence_probabilities", None)
        )
        self.last_predicted_edge_probability_matrices_ = edge_probability_matrices
        self.last_predicted_edge_existence_probabilities_ = edge_existence_probabilities
        horizon_probability_matrices = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_horizon_probability_matrices", None)
        )
        self.last_predicted_horizon_probability_matrices_ = horizon_probability_matrices

        edge_label_class_indices = getattr(self.model, "_last_edge_label_matrices", None)
        edge_label_logits = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_edge_label_logits", None)
        )
        edge_label_probabilities = self._tensor_batch_to_numpy_list(
            getattr(self.model, "_last_edge_label_probabilities", None)
        )
        predicted_edge_label_matrices = None
        self.last_predicted_edge_label_matrices_ = None
        self.last_predicted_edge_label_logits_ = edge_label_logits
        self.last_predicted_edge_label_probabilities_ = edge_label_probabilities
        if edge_label_class_indices is not None and self.edge_label_classes_ is not None:
            edge_label_class_indices = edge_label_class_indices.cpu().numpy()
            predicted_edge_label_matrices = [
                self.edge_label_classes_[edge_label_class_indices[index]]
                for index in range(edge_label_class_indices.shape[0])
            ]
            self.last_predicted_edge_label_matrices_ = predicted_edge_label_matrices

        return GeneratedNodeBatch(
            node_embeddings_list=[
                np.asarray(gen_orig[index][node_presence_mask[index]], dtype=float)
                if np.any(node_presence_mask[index])
                else np.asarray(gen_orig[index][:1], dtype=float)
                for index in range(len(gen_orig))
            ],
            node_presence_mask=node_presence_mask,
            node_degree_predictions=node_degree_predictions,
            node_labels=predicted_node_labels,
            node_existence_probabilities=node_existence_probabilities,
            edge_probability_matrices=edge_probability_matrices,
            edge_label_matrices=predicted_edge_label_matrices,
            node_label_logits=node_label_logits,
            node_label_probabilities=node_label_probabilities,
            edge_existence_probabilities=edge_existence_probabilities,
            edge_label_logits=edge_label_logits,
            edge_label_probabilities=edge_label_probabilities,
            horizon_probability_matrices=horizon_probability_matrices,
            horizon=None if horizon_probability_matrices is None else int(self.locality_horizon_),
        )

    def predict(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_target: Optional[Union[int, float, Sequence[Any]]] = None,
        guidance_scale: float = 1.0,
        *,
        preserve_conditioned_population: bool = False,
    ) -> GeneratedNodeBatch:
        """Optionally generate only the slots specified by the conditioned count.

        This is appropriate when the caller has inferred a population from
        its condition (or the count is part of the desired condition). The
        learned field is then evaluated with the same attention masking as
        during training, rather than interpreting every padded slot as real.
        """
        if preserve_conditioned_population and getattr(self,"node_field_mode","baseline") != "baseline":
            raise ValueError("Conditioned population masking currently requires baseline node-field mode.")
        return self._predict_impl(graph_conditioning, desired_target, guidance_scale,
                                  preserve_conditioned_population=preserve_conditioned_population)

    def predict_recurrent(self, graph_conditioning, desired_target=None, guidance_scale=1.0,
                          *, total_steps=None, intervention=None, return_trajectory=False):
        """Generate with recurrent interventions; optionally return (batch, trajectory)."""
        if getattr(self, "node_field_mode", "baseline") != "recurrent_energy":
            raise ValueError("predict_recurrent requires recurrent_energy mode")
        return self._predict_impl(graph_conditioning, desired_target, guidance_scale,
                                  recurrent_options=dict(total_steps=total_steps,
                                      intervention=intervention, return_trajectory=return_trajectory))

    def _require_proposal_compatible(self):
        self._require_fitted_for_prediction()
        if getattr(self, "node_field_mode", "baseline") != "baseline":
            raise ValueError("Mixture proposals currently require baseline node-field mode.")
        if self.guidance_enabled_:
            raise ValueError("Mixture proposals currently require non-CFG vector conditioning.")

    def _proposal_scaler_signature(self):
        """Detect accidental reuse after refitting the coordinate scalers."""
        import hashlib

        digest = hashlib.sha256()
        digest.update(str((self.model.number_of_rows_per_example,
                           self.model.input_feature_dimension,
                           self.model.condition_feature_dimension)).encode())
        for scaler in (self.x_scaler, self.y_scaler):
            for value in (scaler.scale_, scaler.min_):
                array = np.asarray(value, dtype="<f8")
                digest.update(str(array.shape).encode())
                digest.update(array.tobytes())
        return torch.tensor(list(digest.digest()), dtype=torch.uint8)

    def fit_mixture_proposals(
        self, node_batch: NodeGenerationBatch, graph_conditioning: GraphConditioningBatch,
        *, components=32, hidden_dim=64, layers=2, heads=4, steps=1000,
        batch_size=64, learning_rate=2e-3, seed=0, min_scale=0.01, max_scale=1.0,
    ):
        """Train a separate proposal model on the fitted field's scaled inputs.

        Pass only training graphs. Returns (proposal, training NLL history).
        The model belongs to the current scaler/condition schema; refitting
        those requires training a new proposal model. The score model is not
        retrained or modified.
        """
        from .conditional_mixture_proposal import ConditionalMixtureProposal, fit_mixture_proposal

        self._require_proposal_compatible()
        device = next(self.model.parameters()).device
        cond = self._compose_condition_array(graph_conditioning)
        if cond.ndim != 2:
            raise ValueError("Mixture proposals currently require vector graph conditioning.")
        capacity = self.model.number_of_rows_per_example
        padded = self._build_padded_node_array(node_batch.node_embeddings_list, capacity)
        presence = np.asarray(node_batch.node_presence_mask, dtype=bool)
        if presence.ndim != 2 or presence.shape[0] != len(padded) or presence.shape[1] > capacity:
            raise ValueError("Node presence mask must align with the fitted field's capacity.")
        presence = np.pad(presence, ((0, 0), (0, capacity - presence.shape[1])))
        expected = np.arange(capacity)[None] < np.array([len(x) for x in node_batch.node_embeddings_list])[:, None]
        if not np.array_equal(presence, expected):
            raise ValueError("Proposal training expects compact node rows followed by padding.")
        if not np.array_equal(presence.sum(1), np.asarray(graph_conditioning.node_counts).reshape(-1)):
            raise ValueError("Graph node counts must agree with the node presence mask.")
        x_scaled, cond_scaled = self._transform_data(padded, cond)
        x = torch.as_tensor(x_scaled, dtype=torch.float32, device=device)
        c = torch.as_tensor(cond_scaled, dtype=torch.float32, device=device)
        p = torch.as_tensor(presence, dtype=torch.bool, device=device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            proposal = ConditionalMixtureProposal(x.shape[-1], c.shape[-1], components,
                                                  hidden_dim, layers, heads,
                                                  min_scale, max_scale).to(device)
        proposal.scaler_signature.copy_(self._proposal_scaler_signature())
        history = fit_mixture_proposal(proposal, x, c, p, steps=steps, batch_size=batch_size,
                                      learning_rate=learning_rate, seed=seed)
        return proposal, history

    def predict_with_mixture_proposals(
        self, graph_conditioning: GraphConditioningBatch, proposal_model, *,
        refinement_steps=0, proposal_noise=0.0, generator=None,
        refinement_step_size=None, refinement_noise_scale=None, reconstruction_head=None,
        degree_probability_weight=None, preserve_proposal_mask=False, joint_score_model=None,
        additive_feature_indices=None, additive_sum_target=None, joint_guidance=None,
    ) -> GeneratedNodeBatch:
        """Warm-start the existing stationary score field with sequential proposals.

        Node counts select the proposed active slots. Padding starts as
        Gaussian noise; the standard existence/degree/edge heads remain
        authoritative after refinement. Zero steps inspects proposals directly
        through those heads. An optional reconstruction head instead uses
        the explicit proposal mask and directly predicts topology; its full
        degree distributions can optionally replace point-degree penalties.
        If preserve_proposal_mask is True, the joint dynamics and semantic
        heads operate only on the inferred active proposal slots. This also
        permits the optional reconstruction head to decode the refined
        population, enabling a controlled zero-step versus joint comparison
        with the same topology head. The downstream graph decoder still
        controls final edge constraints.
        """
        self._require_proposal_compatible()
        if (additive_feature_indices is None)!=(additive_sum_target is None):
            raise ValueError("Additive feature indices and a sum target must be provided together.")
        if (additive_sum_target is not None or joint_guidance is not None) and not preserve_proposal_mask:
            raise ValueError("Additive sum constraints and joint guidance require preserve_proposal_mask=True.")
        if joint_score_model is not None:
            if not preserve_proposal_mask:
                raise ValueError("A proposal-aware joint score model requires preserve_proposal_mask=True.")
            signature=getattr(joint_score_model,"proposal_scaler_signature",None)
            if signature is None or not torch.equal(signature.cpu(),self._proposal_scaler_signature()):
                raise ValueError("Joint score model must match the fitted proposal scaler schema.")
        if degree_probability_weight is not None and (
            reconstruction_head is None or not math.isfinite(degree_probability_weight)
            or degree_probability_weight < 0
        ):
            raise ValueError("Degree likelihood requires a reconstruction head and nonnegative finite weight.")
        if reconstruction_head is not None and (refinement_steps != 0 or proposal_noise != 0.) and not preserve_proposal_mask:
            raise ValueError("A proposal reconstruction head requires direct, unperturbed proposals or preserve_proposal_mask=True.")
        if isinstance(refinement_steps, bool) or not isinstance(refinement_steps, int) or refinement_steps < 0:
            raise ValueError("refinement_steps must be a nonnegative integer.")
        if not math.isfinite(proposal_noise) or proposal_noise < 0:
            raise ValueError("proposal_noise must be finite and nonnegative.")
        return self._predict_impl(graph_conditioning, proposal_options={
            "model": proposal_model, "steps": refinement_steps,
            "noise": proposal_noise, "generator": generator,
            "step_size": refinement_step_size, "noise_scale": refinement_noise_scale,
            "reconstruction_head": reconstruction_head,
            "degree_probability_weight": degree_probability_weight,
            "preserve_proposal_mask": bool(preserve_proposal_mask),
            "joint_score_model": joint_score_model,
            "additive_feature_indices": additive_feature_indices,
            "additive_sum_target": additive_sum_target,
            "joint_guidance": joint_guidance,
        })

    def _predict_impl(self, graph_conditioning, desired_target=None, guidance_scale=1.0,
                      recurrent_options=None, proposal_options=None, preserve_conditioned_population=False):
        """Generate node-field predictions from graph conditioning, optionally with CFG guidance."""
        if guidance_scale < 0:
            raise ValueError(f"guidance_scale must be >= 0 (got {guidance_scale}).")
        self._require_fitted_for_prediction()

        self.device = next(self.model.parameters()).device
        base_condition_array = self._compose_condition_array(graph_conditioning)
        desired_targets = self._normalize_desired_target(desired_target, len(base_condition_array))
        use_cfg_guidance = self.guidance_enabled_ and (desired_targets is not None)
        if self.guidance_enabled_:
            if desired_targets is None:
                target_condition_array = np.zeros((len(base_condition_array), self.target_condition_dim_), dtype=float)
            else:
                target_condition_array = self._encode_targets(desired_targets)
            if base_condition_array.ndim == 3:
                target_condition_array = np.repeat(
                    target_condition_array[:, None, :],
                    base_condition_array.shape[1],
                    axis=1,
                )
                cond_array = np.concatenate([base_condition_array, target_condition_array], axis=2)
            else:
                cond_array = np.concatenate([base_condition_array, target_condition_array], axis=1)
        else:
            if desired_targets is not None and int(self.verbose) >= 1:
                logger.warning(
                    "desired_target was provided, but guidance conditioning is not available; falling back to unguided generation."
                )
            cond_array = base_condition_array
        cond_scaled = self._transform_condition_array(cond_array)
        cond_tensor = torch.tensor(cond_scaled, dtype=torch.float32, device=self.device)
        cond_uncond_tensor = None
        if use_cfg_guidance:
            cond_uncond_scaled = np.asarray(cond_scaled, dtype=float).copy()
            target_slice = slice(
                self.target_condition_start_,
                self.target_condition_start_ + self.target_condition_dim_,
            )
            if cond_uncond_scaled.ndim == 3:
                cond_uncond_scaled[:, :, target_slice] = 0.0
            else:
                cond_uncond_scaled[:, target_slice] = 0.0
            cond_uncond_tensor = torch.tensor(cond_uncond_scaled, dtype=torch.float32, device=self.device)

        options = dict(recurrent_options or {})
        steps = options.pop("total_steps", None)
        if preserve_conditioned_population:
            if proposal_options is not None or recurrent_options is not None:
                raise ValueError("Conditioned population masking requires the ordinary baseline sampler.")
            counts = np.asarray(graph_conditioning.node_counts).reshape(-1)
            cap = self.model.number_of_rows_per_example
            if (len(counts) != len(cond_tensor) or not np.isfinite(counts).all()
                    or not np.equal(counts, np.floor(counts)).all()
                    or np.any(counts < 1) or np.any(counts > cap)):
                raise ValueError("Conditioned population must contain integer counts within fitted capacity.")
            options["initial_node_mask"] = torch.arange(cap, device=self.device)[None, :] < torch.as_tensor(counts, device=self.device)[:, None]
        if proposal_options is not None:
            if cond_tensor.ndim != 2 or recurrent_options is not None:
                raise ValueError("Mixture proposals require baseline vector conditioning.")
            proposal = proposal_options["model"]
            if proposal.embedding_dim != self.model.input_feature_dimension or proposal.condition_dim != cond_tensor.shape[1]:
                raise ValueError("Proposal dimensions do not match the fitted score field.")
            signature = getattr(proposal, "scaler_signature", None)
            if signature is not None and signature.any() and not torch.equal(
                signature.cpu(), self._proposal_scaler_signature()
            ):
                raise ValueError("Proposal was trained with a different fitted scaler schema.")
            proposal = proposal.to(device=self.device, dtype=cond_tensor.dtype)
            rng = proposal_options["generator"]
            proposed = proposal.sample(
                cond_tensor, np.asarray(graph_conditioning.node_counts).reshape(-1),
                capacity=self.model.number_of_rows_per_example, generator=rng,
            )
            options["initial_embeddings"] = proposed.warm_start(proposal_options["noise"], generator=rng)
            if proposal_options.get("preserve_proposal_mask", False):
                options["initial_node_mask"] = proposed.presence_mask
            if proposal_options.get("joint_score_model") is not None:
                options["joint_score_model"] = proposal_options["joint_score_model"]
            if proposal_options.get("additive_sum_target") is not None:
                options["additive_feature_indices"]=proposal_options["additive_feature_indices"]
                options["additive_sum_target"]=proposal_options["additive_sum_target"]
            if proposal_options.get("joint_guidance") is not None:
                options["joint_guidance"]=proposal_options["joint_guidance"]
            steps = proposal_options["steps"]
            options["refinement_step_size"] = proposal_options["step_size"]
            options["refinement_noise_scale"] = proposal_options["noise_scale"]
        generate = self.model.generate if recurrent_options is None else self.model.generate_recurrent
        generated = generate(
            cond_tensor,
            total_steps=self.sampling_steps if steps is None else steps,
            desired_target=desired_target,
            guidance_scale=guidance_scale,
            global_condition_unconditional=cond_uncond_tensor,
            use_heads_projection=True,
            **options,
        )

        trajectory = None
        if isinstance(generated, tuple):
            generated, trajectory = generated
        gen_np = generated.detach().cpu().numpy()
        gen_orig = self._inverse_transform_input(gen_np)
        result = self._build_generated_node_batch(gen_orig)
        reconstruction = None if proposal_options is None else proposal_options.get("reconstruction_head")
        if reconstruction is not None:
            if reconstruction.embedding_dim != generated.shape[-1] or reconstruction.condition_dim != cond_tensor.shape[-1]:
                raise ValueError("Reconstruction head dimensions do not match this field.")
            signature = getattr(reconstruction, "scaler_signature", None)
            if signature is not None and signature.any() and not torch.equal(
                signature.cpu(), self._proposal_scaler_signature()
            ):
                raise ValueError("Reconstruction head was trained with a different fitted scaler schema.")
            reconstruction = reconstruction.to(device=generated.device, dtype=generated.dtype)
            # Proposals have an explicit count/mask. Refinement with this head
            # is permitted only when that same population is preserved.
            mask = proposed.presence_mask
            degrees, probabilities, degree_probabilities = reconstruction.predict(
                generated, cond_tensor, mask, return_degree_probabilities=True
            )
            result.node_degree_probabilities = degree_probabilities.detach().cpu().numpy()
            result.degree_probability_weight = proposal_options.get("degree_probability_weight")
            result.node_presence_mask = mask.detach().cpu().numpy()
            result.node_existence_probabilities = result.node_presence_mask.astype(float)
            result.node_embeddings_list = [
                np.asarray(z[m], dtype=float) for z, m in zip(gen_orig, result.node_presence_mask)
            ]
            result.node_degree_predictions = degrees.detach().cpu().numpy()
            matrices = list(probabilities.detach().cpu().numpy())
            result.edge_probability_matrices = matrices
            result.edge_existence_probabilities = matrices
            # Semantic labels still come from the original heads. Horizon
            # constraints belong to the original topology predictor and may
            # conflict with this separately fitted head.
            result.horizon_probability_matrices = None
            result.horizon = None
            self.last_predicted_node_existence_probabilities_ = result.node_existence_probabilities
            self.last_predicted_edge_probability_matrices_ = matrices
            self.last_predicted_edge_existence_probabilities_ = matrices
            self.last_predicted_horizon_probability_matrices_ = None
        return (result, trajectory) if trajectory is not None else result

    def predict_classifier_guided(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_class: Union[int, Sequence[Any]],
        classifier_scale: float = 1.0,
    ) -> GeneratedNodeBatch:
        """Generate node-field predictions using a separately trained classifier guidance head."""
        if classifier_scale < 0:
            raise ValueError(f"classifier_scale must be >= 0 (got {classifier_scale}).")
        return self._predict_with_guidance_predictor(
            graph_conditioning=graph_conditioning,
            desired_target=desired_class,
            predictor_scale=classifier_scale,
            expected_mode="classification",
        )

    def predict_regression_guided(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_target: Union[float, Sequence[Any]],
        predictor_scale: float = 1.0,
    ) -> GeneratedNodeBatch:
        """Generate node-field predictions using a separately trained regression guidance head."""
        if predictor_scale < 0:
            raise ValueError(f"predictor_scale must be >= 0 (got {predictor_scale}).")
        return self._predict_with_guidance_predictor(
            graph_conditioning=graph_conditioning,
            desired_target=desired_target,
            predictor_scale=predictor_scale,
            expected_mode="regression",
        )

    def _predict_with_guidance_predictor(
        self,
        graph_conditioning: GraphConditioningBatch,
        desired_target: Union[Any, Sequence[Any]],
        predictor_scale: float,
        expected_mode: str,
    ) -> GeneratedNodeBatch:
        if predictor_scale < 0:
            raise ValueError(f"predictor_scale must be >= 0 (got {predictor_scale}).")
        self._require_fitted_for_prediction()
        self._require_trained_guidance_predictor()
        if self.guidance_predictor_mode_ != expected_mode:
            raise RuntimeError(
                f"Requested {expected_mode} guidance, but the trained guidance predictor mode is "
                f"{self.guidance_predictor_mode_!r}."
            )

        self.device = next(self.model.parameters()).device
        base_condition_array = self._compose_condition_array(graph_conditioning)
        if base_condition_array.ndim == 3:
            raise RuntimeError(
                "Separate post-hoc guidance predictors currently require vector conditioning; "
                "tokenized cross-attention conditioning is supported for node generation and CFG only."
            )
        if self.guidance_enabled_:
            target_condition_array = np.zeros((len(base_condition_array), self.target_condition_dim_), dtype=float)
            cond_array = np.concatenate([base_condition_array, target_condition_array], axis=1)
        else:
            cond_array = base_condition_array
        cond_scaled = self._transform_condition_array(cond_array)
        cond_tensor = torch.tensor(cond_scaled, dtype=torch.float32, device=self.device)
        base_condition_scaled = self.base_condition_scaler_.transform(base_condition_array)
        base_condition_tensor = torch.tensor(base_condition_scaled, dtype=torch.float32, device=self.device)
        normalized_targets = self._normalize_guidance_target(desired_target, len(base_condition_array))
        if expected_mode == "classification":
            desired_class_indices = torch.tensor(
                self._encode_guidance_class_targets(normalized_targets),
                dtype=torch.long,
                device=self.device,
            )
            guidance_fn = lambda x: self._classification_guidance_gradient(
                x,
                base_condition_tensor,
                desired_class_indices,
            )
        else:
            desired_target_values = torch.tensor(
                self._scale_guidance_regression_targets(normalized_targets),
                dtype=torch.float32,
                device=self.device,
            )
            guidance_fn = lambda x: self._regression_guidance_gradient(
                x,
                base_condition_tensor,
                desired_target_values,
            )
        generated = self.model.generate(
            cond_tensor,
            total_steps=self.sampling_steps,
            classifier_guidance_fn=guidance_fn,
            classifier_scale=predictor_scale,
            use_heads_projection=True,
        )

        gen_np = generated.detach().cpu().numpy()
        gen_orig = self._inverse_transform_input(gen_np)
        return self._build_generated_node_batch(gen_orig)

    def plot_metrics(self, window: int = 10, alpha: float = 0.3):
        """Plot the recorded training and validation metric histories for the fitted model."""
        if self.model is None:
            logger.info("Model is not fitted yet.")
            return
        from .metrics_visualization import plot_metrics

        train_metrics, val_metrics = self._collect_metric_histories()
        plot_metrics(
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            window=window,
            alpha=alpha,
            best_checkpoint_epoch=getattr(self, "best_checkpoint_epoch_", None),
        )

    def _collect_metric_histories(self) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        if self.model is None:
            return {}, {}
        train_metrics = {
            "total": self.model.train_losses,
            "deg_ce": self.model.train_deg_ce,
            "node_field": self.model.train_node_field,
            **({"exist": self.model.train_exist} if self.model.use_existence_head else {}),
            **({"node_label_ce": self.model.train_node_label_ce} if self.model.use_node_label_head else {}),
            **({"edge_label_ce": self.model.train_edge_label_ce} if self.model.use_edge_label_head else {}),
            **({"edge_ce": self.model.train_edge_loss} if self.model.use_locality_supervision else {}),
            **({"aux_locality": self.model.train_aux_edge_loss} if self.model.use_auxiliary_locality_supervision else {}),
        }
        val_metrics = {
            "total": self.model.val_losses,
            "deg_ce": self.model.val_deg_ce,
            "node_field": self.model.val_node_field,
            **({"exist": self.model.val_exist} if self.model.use_existence_head else {}),
            **({"node_label_ce": self.model.val_node_label_ce} if self.model.use_node_label_head else {}),
            **({"edge_label_ce": self.model.val_edge_label_ce} if self.model.use_edge_label_head else {}),
            **({"edge_ce": self.model.val_edge_loss} if self.model.use_locality_supervision else {}),
            **({"aux_locality": self.model.val_aux_edge_loss} if self.model.use_auxiliary_locality_supervision else {}),
        }
        return train_metrics, val_metrics

    def export_metrics_pdf(self, output_path: str, window: int = 10, alpha: float = 0.3):
        """Write the recorded loss curves to a PDF file when metrics are available."""
        if self.model is None:
            logger.info("Model is not fitted yet.")
            return None
        from .metrics_visualization import save_metrics_pdf

        train_metrics, val_metrics = self._collect_metric_histories()
        return save_metrics_pdf(
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            output_path=output_path,
            window=window,
            alpha=alpha,
            best_checkpoint_epoch=getattr(self, "best_checkpoint_epoch_", None),
        )

def __getattr__(name: str):
    """Lazily expose the graph generator from the node-generator module."""
    if name == "ConditionalNodeFieldGraphGenerator":
        from .conditional_node_field_graph_generator import ConditionalNodeFieldGraphGenerator

        return ConditionalNodeFieldGraphGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ConditionalNodeGeneratorBase",
    "ConditionalNodeFieldGenerator",
    "ConditionalNodeFieldGraphGenerator",
    "GeneratedNodeBatch",
    "GraphConditioningBatch",
    "GuidancePredictorMLP",
    "MetricsLogger",
    "NodeGenerationBatch",
    "_StreamBatchTimeoutError",
]
