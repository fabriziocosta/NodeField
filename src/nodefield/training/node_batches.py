"""Typed batch records and data loading, independent of neural models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Sequence, Union
import numpy as np
import torch
import queue
import threading
from torch.utils.data import Dataset, IterableDataset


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
                    np.asarray(condition_node_embeddings[int(index)], dtype=float) for index in idx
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
            return (
                self.X[idx],
                self.Y[idx],
                self.node_presence_mask[idx],
                self.node_degree_targets[idx],
            )
        return (
            self.X[idx],
            self.Y[idx],
            self.node_presence_mask[idx],
            self.node_degree_targets[idx],
            self.node_label_targets[idx],
        )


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
        self.aux_edge_idx_by_graph: Dict[int, List[Tuple[int, int]]] = {
            b: [] for b in range(len(X))
        }
        self.aux_edge_lbl_by_graph: Dict[int, List[float]] = {b: [] for b in range(len(X))}
        if auxiliary_edge_pairs is not None and auxiliary_edge_targets is not None:
            for (b, i, j), lbl in zip(auxiliary_edge_pairs, auxiliary_edge_targets):
                self.aux_edge_idx_by_graph[b].append((i, j))
                self.aux_edge_lbl_by_graph[b].append(lbl)
        self.edge_label_idx_by_graph: Dict[int, List[Tuple[int, int]]] = {
            b: [] for b in range(len(X))
        }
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
            return (
                self.X[idx],
                self.Y[idx],
                edge_idxs,
                edge_lbls,
                edge_label_idxs,
                edge_label_tgts,
                aux_edge_idxs,
                aux_edge_lbls,
                self.node_presence_mask[idx],
                self.node_degree_targets[idx],
            )
        return (
            self.X[idx],
            self.Y[idx],
            edge_idxs,
            edge_lbls,
            edge_label_idxs,
            edge_label_tgts,
            aux_edge_idxs,
            aux_edge_lbls,
            self.node_presence_mask[idx],
            self.node_degree_targets[idx],
            self.node_label_targets[idx],
        )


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
            x, y, ei, el, edge_label_ei, edge_label_el, aux_ei, aux_el, mask, deg, node_labels = (
                sample
            )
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
        return (
            X,
            Y,
            edge_idx,
            edge_lbl,
            edge_label_idx,
            edge_label_tgt,
            aux_edge_idx,
            aux_edge_lbl,
            M,
            D,
            label_tensor,
        )
    return (
        X,
        Y,
        edge_idx,
        edge_lbl,
        edge_label_idx,
        edge_label_tgt,
        aux_edge_idx,
        aux_edge_lbl,
        M,
        D,
    )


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
        self.batch_timeout_seconds = (
            None if batch_timeout_seconds is None else float(batch_timeout_seconds)
        )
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
