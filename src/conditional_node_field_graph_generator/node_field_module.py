"""Neural score-field model and its losses, independent of fit orchestration."""

from __future__ import annotations
from typing import Any, Optional, Sequence, Tuple, Union

import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .embedding_mixture import DirectionalEmbeddingMixture, validate_embedding_mixture
from .runtime_utils import verbose_log
from .recurrent_node_field import RecurrentNodeFieldMixin, configure_recurrence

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

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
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
            raise ValueError(
                "max_degree must be provided when initializing the Conditional Node Field model."
            )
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
            lambda_embedding_mixture_importance,
            embedding_mixture_components,
            embedding_mixture_concentration,
            node_field_mode,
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
        self.lambda_degree_edge_consistency_importance = float(
            lambda_degree_edge_consistency_importance
        )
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
        self.register_buffer(
            "deg_range_val", torch.tensor(max(degree_range_val, 1e-8), dtype=torch.float32)
        )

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
        self.layernorm_in = (
            nn.LayerNorm(input_feature_dimension, elementwise_affine=True)
            if self.normalize_node_inputs
            else nn.Identity()
        )
        self.linear_encoder_input_to_latent = nn.Linear(
            input_feature_dimension, latent_embedding_dimension
        )
        self.linear_encoder_condition_to_latent = nn.Linear(
            condition_feature_dimension, latent_embedding_dimension
        )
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

        configure_recurrence(
            self,
            latent_embedding_dimension,
            node_field_sigma,
            **{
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
            },
        )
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
                    latent_embedding_dimension,
                    input_feature_dimension,
                    self.embedding_mixture_components,
                    self.embedding_mixture_concentration,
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
        diagonal_mask = torch.eye(
            node_count, dtype=torch.bool, device=latent_tokens.device
        ).unsqueeze(0)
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
            raise RuntimeError(
                "Edge-count loss requires edge_count_condition_index to be configured."
            )
        if global_condition.dim() == 3:
            scaled_edge_counts = global_condition[:, 0, self.edge_count_condition_index]
        else:
            scaled_edge_counts = global_condition[:, self.edge_count_condition_index]
        if abs(self.edge_count_condition_scale) < 1e-12:
            return torch.full_like(scaled_edge_counts, self.edge_count_condition_min)
        return (
            scaled_edge_counts - self.edge_count_condition_min
        ) / self.edge_count_condition_scale

    def _recover_node_count_targets(self, global_condition: torch.Tensor) -> torch.Tensor:
        """Recover unscaled node-count targets from the scaled conditioning tensor."""
        if self.node_count_condition_index is None:
            raise RuntimeError(
                "Node-count loss requires node_count_condition_index to be configured."
            )
        if global_condition.dim() == 3:
            scaled_node_counts = global_condition[:, 0, self.node_count_condition_index]
        else:
            scaled_node_counts = global_condition[:, self.node_count_condition_index]
        if abs(self.node_count_condition_scale) < 1e-12:
            return torch.full_like(scaled_node_counts, self.node_count_condition_min)
        return (
            scaled_node_counts - self.node_count_condition_min
        ) / self.node_count_condition_scale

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
                latent_tokens = latent_tokens * node_mask.unsqueeze(-1).to(
                    dtype=latent_tokens.dtype
                )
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
        sparse_mask = (torch.rand_like(input_examples) < keep_probability).to(
            dtype=input_examples.dtype
        )
        sparse_score_mask = score_mask * sparse_mask
        if sparse_score_mask.sum() > 0:
            return sparse_score_mask

        valid_indices = torch.nonzero(score_mask > 0, as_tuple=False)
        if valid_indices.numel() == 0:
            return sparse_score_mask
        selected = valid_indices[
            torch.randint(valid_indices.shape[0], (1,), device=valid_indices.device)[0]
        ]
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
        drop_mask = (
            torch.rand(batch_size, device=global_condition.device) < self.cfg_condition_dropout_prob
        )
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
        latent_tokens = self._encode_with_condition(
            noisy_input, global_condition_vector, node_mask=node_mask
        )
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
        latent_clean = self._encode_with_condition(
            denoised, global_condition, node_mask=node_presence_mask
        )
        losses = self._node_structural_losses(
            latent_clean,
            loss_node_field,
            input_examples,
            node_presence_mask,
            node_degree_targets,
            node_label_targets,
        )
        mixture = getattr(self, "embedding_mixture", None)
        if mixture is not None:
            mixture_loss = mixture(latent_noisy, input_examples, node_presence_mask)
            losses["embedding_mixture"] = mixture_loss
            losses["total"] = (
                losses["total"] + self.lambda_embedding_mixture_importance * mixture_loss
            )
        return losses, latent_clean if self.use_locality_supervision else latent_noisy

    def _node_structural_losses(
        self,
        latent_clean,
        loss_node_field,
        input_examples,
        node_presence_mask,
        node_degree_targets,
        node_label_targets,
    ):
        logits_deg = self.degree_head(latent_clean)
        logits_exist = (
            self.exist_head(latent_clean).squeeze(-1) if self.use_existence_head else None
        )
        logits_label = self.node_label_head(latent_clean) if self.use_node_label_head else None

        if self.use_existence_head:
            if node_presence_mask is None:
                raise RuntimeError(
                    "Existence supervision requires explicit node_presence_mask targets."
                )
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
            label_valid_mask = (
                node_presence_mask
                if node_presence_mask is not None
                else torch.ones_like(node_label_targets, dtype=torch.bool)
            )
            safe_targets = torch.where(
                label_valid_mask, node_label_targets, torch.zeros_like(node_label_targets)
            )
            label_loss_map = F.cross_entropy(
                logits_label.reshape(-1, self.num_node_label_classes),
                safe_targets.reshape(-1),
                reduction="none",
            ).reshape_as(safe_targets)
            label_mask = label_valid_mask.to(dtype=label_loss_map.dtype)
            loss_label_ce = (label_loss_map * label_mask).sum() / label_mask.sum().clamp_min(1.0)
        else:
            loss_label_ce = input_examples.new_zeros(())

        total_loss = loss_node_field + self.lambda_degree_importance * loss_deg_ce
        if self.use_existence_head:
            total_loss = total_loss + self.lambda_node_exist_importance * loss_exist
        if self.use_node_label_head:
            total_loss = total_loss + self.lambda_node_label_importance * loss_label_ce

        return {
            "total": total_loss,
            "node_field": loss_node_field,
            "exist": loss_exist,
            "deg_ce": loss_deg_ce,
            "label_ce": loss_label_ce,
        }

    def _additional_structural_losses(
        self,
        total_loss,
        latent_tokens,
        global_condition,
        node_presence_mask,
        edge_idx,
        edge_labels,
        edge_label_idx,
        edge_label_targets,
        aux_edge_idx,
        aux_edge_labels,
    ):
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
                (
                    input_examples,
                    global_condition,
                    edge_idx,
                    edge_labels,
                    edge_label_idx,
                    edge_label_targets,
                    aux_edge_idx,
                    aux_edge_labels,
                    node_presence_mask,
                    node_degree_targets,
                    node_label_targets,
                ) = batch
            else:
                (
                    input_examples,
                    global_condition,
                    edge_idx,
                    edge_labels,
                    edge_label_idx,
                    edge_label_targets,
                    aux_edge_idx,
                    aux_edge_labels,
                    node_presence_mask,
                    node_degree_targets,
                ) = batch
                node_label_targets = None
        else:
            if self.use_node_label_head:
                (
                    input_examples,
                    global_condition,
                    node_presence_mask,
                    node_degree_targets,
                    node_label_targets,
                ) = batch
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
            total_loss,
            latent_tokens,
            global_condition,
            node_presence_mask,
            edge_idx if uses_pairwise_supervision else None,
            edge_labels if uses_pairwise_supervision else None,
            edge_label_idx,
            edge_label_targets,
            aux_edge_idx,
            aux_edge_labels,
        )
        for key, value in extra_metrics.items():
            self.log("train_" + key, value, on_step=False, on_epoch=True, batch_size=batch_size)

        self.log(
            "train_total",
            total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "train_node_field",
            losses["node_field"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train_deg_ce", losses["deg_ce"], on_step=False, on_epoch=True, batch_size=batch_size
        )
        if "embedding_mixture" in losses:
            self.log(
                "train_embedding_mixture",
                losses["embedding_mixture"],
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        if self.use_existence_head:
            self.log(
                "train_exist", losses["exist"], on_step=False, on_epoch=True, batch_size=batch_size
            )
        if self.use_node_label_head:
            self.log(
                "train_node_label_ce",
                losses["label_ce"],
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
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
            current_epoch = (
                int(getattr(trainer, "current_epoch", -1)) + 1 if trainer is not None else None
            )
            max_epochs = getattr(trainer, "max_epochs", None) if trainer is not None else None
            epoch_index = int(getattr(trainer, "current_epoch", -1)) if trainer is not None else -1
            if getattr(self, "_batch_timing_epoch_index", None) != epoch_index:
                self._batch_timing_epoch_index = epoch_index
                self._batch_timing_total_seconds = 0.0
                self._batch_timing_count = 0
            batch_elapsed_seconds = max(0.0, time.perf_counter() - batch_started_at)
            self._batch_timing_total_seconds = (
                float(getattr(self, "_batch_timing_total_seconds", 0.0)) + batch_elapsed_seconds
            )
            self._batch_timing_count = int(getattr(self, "_batch_timing_count", 0)) + 1
            average_batch_seconds = self._batch_timing_total_seconds / max(
                1, self._batch_timing_count
            )
            eta_suffix = ""
            num_training_batches = (
                getattr(trainer, "num_training_batches", None) if trainer is not None else None
            )
            if isinstance(num_training_batches, int) and num_training_batches > 0:
                remaining_batches = max(0, num_training_batches - int(batch_idx) - 1)
                eta_suffix = (
                    f" ETA {self._format_duration(average_batch_seconds * remaining_batches)}"
                )
            epoch_prefix = ""
            if current_epoch is not None and current_epoch > 0:
                epoch_prefix = (
                    f"epoch {current_epoch}/{max_epochs} | "
                    if isinstance(max_epochs, int) and max_epochs > 0
                    else f"epoch {current_epoch} | "
                )
            verbose_log(
                self,
                epoch_prefix + "train batch "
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
                    (
                        input_examples,
                        global_condition,
                        edge_idx,
                        edge_labels,
                        edge_label_idx,
                        edge_label_targets,
                        aux_edge_idx,
                        aux_edge_labels,
                        node_presence_mask,
                        node_degree_targets,
                        node_label_targets,
                    ) = batch
                else:
                    (
                        input_examples,
                        global_condition,
                        edge_idx,
                        edge_labels,
                        edge_label_idx,
                        edge_label_targets,
                        aux_edge_idx,
                        aux_edge_labels,
                        node_presence_mask,
                        node_degree_targets,
                    ) = batch
                    node_label_targets = None
            else:
                if self.use_node_label_head:
                    (
                        input_examples,
                        global_condition,
                        node_presence_mask,
                        node_degree_targets,
                        node_label_targets,
                    ) = batch
                else:
                    input_examples, global_condition, node_presence_mask, node_degree_targets = (
                        batch
                    )
                    node_label_targets = None
                edge_label_idx = torch.empty((0, 3), dtype=torch.long, device=input_examples.device)
                edge_label_targets = torch.empty(
                    (0,), dtype=torch.long, device=input_examples.device
                )
                aux_edge_idx = torch.empty((0, 3), dtype=torch.long, device=input_examples.device)
                aux_edge_labels = torch.empty(
                    (0,), dtype=torch.float32, device=input_examples.device
                )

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
                total_loss,
                latent_tokens,
                global_condition,
                node_presence_mask,
                edge_idx if uses_pairwise_supervision else None,
                edge_labels if uses_pairwise_supervision else None,
                edge_label_idx,
                edge_label_targets,
                aux_edge_idx,
                aux_edge_labels,
            )
            for key, value in extra_metrics.items():
                self.log("val_" + key, value, on_step=False, on_epoch=True, batch_size=batch_size)

            self.log(
                "val_total",
                total_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )
            self.log(
                "val_node_field",
                losses["node_field"],
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
            self.log(
                "val_deg_ce", losses["deg_ce"], on_step=False, on_epoch=True, batch_size=batch_size
            )
            if "embedding_mixture" in losses:
                self.log(
                    "val_embedding_mixture",
                    losses["embedding_mixture"],
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )
            if self.use_existence_head:
                self.log(
                    "val_exist",
                    losses["exist"],
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )
            if self.use_node_label_head:
                self.log(
                    "val_node_label_ce",
                    losses["label_ce"],
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )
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
            if (
                initial_embeddings is not None
                or refinement_step_size is not None
                or refinement_noise_scale is not None
                or initial_node_mask is not None
                or joint_score_model is not None
                or additive_sum_target is not None
                or additive_feature_indices is not None
                or joint_guidance is not None
            ):
                raise ValueError(
                    "Explicit initial embeddings/refinement overrides require baseline node-field mode."
                )
            return self.generate_recurrent(
                global_condition,
                total_steps=total_steps,
                desired_target=desired_target,
                guidance_scale=guidance_scale,
                global_condition_unconditional=global_condition_unconditional,
                classifier_guidance_fn=classifier_guidance_fn,
                classifier_scale=classifier_scale,
                use_heads_projection=use_heads_projection,
                exist_threshold=exist_threshold,
            )
        del desired_target
        if guidance_scale < 0:
            raise ValueError(f"guidance_scale must be >= 0 (got {guidance_scale}).")
        if classifier_scale < 0:
            raise ValueError(f"classifier_scale must be >= 0 (got {classifier_scale}).")
        self.eval()
        score_model = self if joint_score_model is None else joint_score_model
        if joint_score_model is not None:
            if initial_node_mask is None:
                raise ValueError(
                    "A proposal-aware joint score model requires an explicit population mask."
                )
            if (
                score_model.input_feature_dimension != self.input_feature_dimension
                or score_model.condition_feature_dimension != self.condition_feature_dimension
                or score_model.number_of_rows_per_example != self.number_of_rows_per_example
            ):
                raise ValueError("Joint score model dimensions must match the fitted field.")
            score_model = score_model.to(
                device=global_condition.device, dtype=global_condition.dtype
            ).eval()
        steps = int(total_steps if total_steps is not None else self.sampling_steps)
        eta = (
            self.sampling_step_size if refinement_step_size is None else float(refinement_step_size)
        )
        noise_scale = (
            self.langevin_noise_scale
            if refinement_noise_scale is None
            else float(refinement_noise_scale)
        )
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
            if (
                not isinstance(initial_node_mask, torch.Tensor)
                or initial_node_mask.dtype != torch.bool
                or tuple(initial_node_mask.shape) != shape[:2]
                or not torch.all(initial_node_mask.any(dim=1))
            ):
                raise ValueError(
                    "initial_node_mask must be a Boolean (batch, slots) mask with a present node per graph."
                )
            # The mask can come from a learned size-conditioned proposal. It
            # is not an extra target supplied by the caller.
            node_mask = initial_node_mask.to(device=device).clone()
        if initial_embeddings is None:
            x = torch.randn(*shape, device=device)
        else:
            if (
                not isinstance(initial_embeddings, torch.Tensor)
                or tuple(initial_embeddings.shape) != shape
            ):
                raise ValueError(f"initial_embeddings must be a tensor with shape {shape}.")
            if (
                not initial_embeddings.is_floating_point()
                or not torch.isfinite(initial_embeddings).all()
            ):
                raise ValueError("initial_embeddings must contain finite floating-point values.")
            # The initializer and the score field use exactly the same scaled
            # coordinates. Clone to avoid mutating the caller's proposals.
            x = initial_embeddings.detach().to(device=device, dtype=global_condition.dtype).clone()

        if (additive_feature_indices is None) != (additive_sum_target is None):
            raise ValueError("Additive feature indices and a sum target must be provided together.")
        project_sum = None
        if additive_sum_target is not None:
            if node_mask is None:
                raise ValueError("An additive sum constraint requires an explicit population mask.")
            indices = torch.as_tensor(additive_feature_indices, device=device)
            if (
                indices.ndim != 1
                or not len(indices)
                or indices.dtype not in (torch.int32, torch.int64)
                or torch.any(indices < 0)
                or torch.any(indices >= shape[-1])
                or len(torch.unique(indices)) != len(indices)
            ):
                raise ValueError(
                    "Additive feature indices must be distinct valid coordinate indices."
                )
            indices = indices.long()
            target = torch.as_tensor(
                additive_sum_target, device=device, dtype=global_condition.dtype
            )
            if target.shape != (batch_size, len(indices)) or not torch.isfinite(target).all():
                raise ValueError(
                    "Additive sum target must be finite with shape (batch, additive coordinates)."
                )
            count = node_mask.sum(1, keepdim=True).to(dtype=global_condition.dtype)

            def project_sum(values):
                # Orthogonal affine projection on sum_i x_i = target in the
                # selected scaled coordinates. The remaining coordinates and
                # inactive rows are unchanged. Applying after every update
                # projects the field's score onto the constraint tangent.
                component = values.index_select(-1, indices)
                correction = (
                    target - component.masked_fill(~node_mask[..., None], 0.0).sum(1)
                ) / count
                values = values.clone()
                values[..., indices] = component + correction[:, None, :] * node_mask[..., None]
                return values

        if node_mask is not None:
            x = torch.where(node_mask[..., None], x, 0.0)
        if project_sum is not None:
            x = project_sum(x)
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
                    score = joint_guidance(x, global_condition, node_mask, score)
                    if score.shape != x.shape or not torch.isfinite(score).all():
                        raise ValueError(
                            "Joint guidance must return a finite score with the node embedding shape."
                        )
            x = (x + eta * score).detach()
            if noise_scale > 0:
                x = x + np.sqrt(2.0 * eta) * noise_scale * torch.randn_like(x)
            if node_mask is not None:
                x = torch.where(node_mask[..., None], x, 0.0)
            if project_sum is not None:
                x = project_sum(x)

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
            logits_exist = (
                self.exist_head(latent_tokens).squeeze(-1) if self.use_existence_head else None
            )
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
            self._last_edge_label_probabilities = (
                torch.softmax(edge_label_logits, dim=-1).detach().cpu()
            )
            edge_label_classes = torch.argmax(edge_label_logits, dim=-1)
            self._last_edge_label_matrices = edge_label_classes.detach().cpu()
