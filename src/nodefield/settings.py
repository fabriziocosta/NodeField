"""Validated configuration for the NodeField pipeline."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from nodefield.context.context_reconstruction import ContextReconstructionSettings
from nodefield.training.feasibility_learning import FeasibilityLearningSettings

@dataclass(frozen=True)
class TrainingSettings:
    head_steps: int = 200
    node_steps: int = 1000
    learning_rate: float = 1e-3
    graph_weight: float = 0.035
    reverse_weight: float = 0.0
    type_weight: float = 0.0
    gradient_clip: float = 2.0
    seed: int = 914
    patience: int | None = None
    validation_interval: int = 50
    min_delta: float = 1e-4
    restore_best: bool = True
    feasibility_learning: FeasibilityLearningSettings | None = None
    rollout_weight: float = 0.0
    rollout_steps: int = 2
    rollout_context_weight: float = 0.0
    endpoint_rematch: bool = False
    project_context: bool = True

    def __post_init__(self):
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be positive or None")
        if self.validation_interval < 1 or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Invalid validation interval or minimum improvement")
        if min(self.head_steps, self.node_steps) < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid training schedule")
        if (
            min(self.graph_weight, self.reverse_weight, self.type_weight) < 0
            or self.gradient_clip <= 0
        ):
            raise ValueError("Invalid training loss weight")
        if (not math.isfinite(self.rollout_weight) or self.rollout_weight < 0
                or not math.isfinite(self.rollout_context_weight) or self.rollout_context_weight < 0
                or isinstance(self.rollout_steps, bool) or not isinstance(self.rollout_steps, int)
                or self.rollout_steps < 1):
            raise ValueError("Invalid differentiable rollout supervision settings")
        for name in ("endpoint_rematch", "project_context"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if isinstance(self.feasibility_learning, dict):
            object.__setattr__(self, "feasibility_learning",
                               FeasibilityLearningSettings(**self.feasibility_learning))
        if self.feasibility_learning is not None and self.feasibility_learning.warmup_steps >= self.node_steps:
            raise ValueError("Feasibility warm-up must leave at least one node-training step")



@dataclass(frozen=True)
class GenerationSettings:
    draws: int = 1
    seed: int = 914
    latent_noise: float = 0.0
    draw_dropout: bool = True
    use_feasibility: bool = False
    deduplicate: bool = False
    feasibility_repair_budget: int = 0
    conditioning_refinement_budget: int = 0
    correct_context: bool = True
    rank_candidates: bool = True
    repair_guidance: str = "local"
    repair_moves: tuple[str, ...] | None = None
    refinement_moves: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.draws < 1 or self.latent_noise < 0:
            raise ValueError("Invalid generation budget")
        for name in ("correct_context", "rank_candidates"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.repair_guidance not in ("gate", "count", "local", "support"):
            raise ValueError("repair_guidance must be gate, count, local or support")
        from nodefield.reconstruction.neighborhood import validate_edge_moves
        for name in ("repair_moves", "refinement_moves"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, validate_edge_moves(getattr(self, name)))
        for name in ("feasibility_repair_budget", "conditioning_refinement_budget"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")



@dataclass(frozen=True)
class PipelineSettings:
    context: ContextReconstructionSettings | None = None
    training: TrainingSettings = field(default_factory=TrainingSettings)
    generation: GenerationSettings = field(default_factory=GenerationSettings)

