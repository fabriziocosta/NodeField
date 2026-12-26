"""Contracts for bounded experimentation with real-example imitation replay."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from numbers import Integral
import math
import numpy as np

from nodefield.contracts import GraphCandidate
from nodefield.training.feasibility_exploration import FeasibilityGuidance


@dataclass(frozen=True)
class ExperimentalLearningSettings:
    """Bounded experimentation schedule and conservative outcome acceptance.

    `teacher_draws` includes the baseline draw; `search_budget` caps additional
    local-search graph scores for each decoded baseline. The retained real
    examples occupy `replay_fraction` of every optimizer batch (rounded to
    the nearest feasible integer). Set the fraction to 1 for a matched
    continued-supervision control, with no self-generated examples.
    """

    rounds: int = 1
    teacher_draws: int = 2
    teacher_workers: int = 1
    search_budget: int = 12
    teacher_objective: str = "scorer"
    teacher_relabel_nodes: bool = False
    steps_per_round: int = 100
    learning_rate: float = 1e-4
    batch_size: int = 32
    replay_fraction: float = 0.5
    min_gain: float = 1e-6
    min_relative_gain: float = 0.0
    max_teacher_error: float | None = None
    preference_weight: float = 0.0
    preference_margin: float = 0.05
    teacher_alignment_steps: int = 0
    teacher_alignment_lr: float = 0.02
    teacher_alignment_anchor: float = 0.5
    teacher_alignment_radius: float = 0.1
    seed: int = 914
    validation_interval: int = 25
    patience: int | None = None
    validation_min_delta: float = 0.0
    restore_best: bool = True
    feasibility_guidance: FeasibilityGuidance | None = None
    local_preference_weight: float = 0.0
    achieved_fraction: float = 0.0

    def __post_init__(self):
        if isinstance(self.feasibility_guidance, Mapping):
            object.__setattr__(self, "feasibility_guidance", FeasibilityGuidance(**self.feasibility_guidance))
        if self.feasibility_guidance is not None and not isinstance(self.feasibility_guidance, FeasibilityGuidance):
            raise TypeError("feasibility_guidance must be FeasibilityGuidance or None")
        if not math.isfinite(self.local_preference_weight) or self.local_preference_weight < 0:
            raise ValueError("Local preference weight must be finite and nonnegative")
        if not math.isfinite(self.achieved_fraction) or not 0 <= self.achieved_fraction <= 1:
            raise ValueError("achieved_fraction must lie in [0, 1]")
        if self.achieved_fraction and (self.preference_weight or self.local_preference_weight):
            raise ValueError("Achieved-condition targets cannot use same-request preference losses")
        if self.local_preference_weight and self.feasibility_guidance is None:
            raise ValueError("Local preference requires feasibility guidance")
        if self.feasibility_guidance is not None and self.teacher_relabel_nodes:
            raise ValueError("Feasibility guidance preserves the requested type inventory")
        for name in ("rounds", "teacher_draws", "teacher_workers", "steps_per_round", "batch_size", "validation_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("search_budget", "teacher_alignment_steps", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("learning_rate", "teacher_alignment_lr", "teacher_alignment_radius"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.teacher_objective not in ("scorer", "verifier"):
            raise ValueError("teacher_objective must be scorer or verifier")
        if not math.isfinite(self.replay_fraction) or not 0 < self.replay_fraction <= 1:
            raise ValueError("Keep a positive real replay_fraction not exceeding one")
        if self.replay_fraction < 1 and self.batch_size < 2:
            raise ValueError("Mixed batches require batch_size >= 2")
        for name in ("min_gain", "min_relative_gain", "validation_min_delta", "preference_weight", "preference_margin", "teacher_alignment_anchor"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.max_teacher_error is not None and not math.isfinite(self.max_teacher_error):
            raise ValueError("max_teacher_error must be finite")
        if self.patience is not None and (
            isinstance(self.patience, bool) or not isinstance(self.patience, Integral) or self.patience < 1
        ):
            raise ValueError("patience must be a positive integer or None")
        for name in ("restore_best", "teacher_relabel_nodes"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be Boolean")


@dataclass(frozen=True)
class ExperimentalExample:
    """The actual initial and teacher graph; no hidden target graph is stored."""

    round: int
    query: int
    condition: np.ndarray
    initial: GraphCandidate | None
    final: GraphCandidate | None
    initial_error: float | None
    final_error: float | None
    initial_score: float | None
    final_score: float | None
    accepted: bool
    initial_feasible: bool = False
    final_feasible: bool = False
    teacher_attempts: int = 0
    teacher_graph_evaluations: int = 0
    verifier_evaluations: int = 0
    source_digest: str | None = None
    teacher_objective: str = "scorer"
    readout_evaluations: int = 0
    feasibility_mode: str | None = None
    initial_violations: float | None = None
    final_violations: float | None = None
    initial_fidelity: float | None = None
    final_fidelity: float | None = None
    training_condition: np.ndarray | None = None

    @property
    def gain(self):
        return None if self.initial_error is None else self.initial_error - self.final_error


@dataclass(frozen=True)
class ExperimentalRound:
    round: int
    requested: int
    decoded: int
    accepted: int
    mean_initial_error: float | None
    mean_final_error: float | None
    optimizer_steps: int
    losses: tuple[float, ...]
    validation_before: float | None
    validation_after: float | None
    best_step: int | None
    restored_best: bool
    teacher_attempts: int
    teacher_graph_evaluations: int
    verifier_evaluations: int
    cached_teacher: bool
    teacher_seconds: float
    training_seconds: float
    alignment_initial_graph_loss: float | None = None
    alignment_final_graph_loss: float | None = None
    alignment_rms_shift: float | None = None
    teacher_objective: str = "scorer"
    readout_evaluations: int = 0
    achieved_examples: int = 0


@dataclass(frozen=True)
class ExperimentalLearningResult:
    """Round diagnostics, measured teacher examples and optimizer history."""

    rounds: tuple[ExperimentalRound, ...]
    examples: tuple[ExperimentalExample, ...]
    history: tuple[dict, ...]

    @property
    def statistics(self):
        def total(name):
            return sum(getattr(row, name) for row in self.rounds)
        decoded, accepted = total("decoded"), total("accepted")
        return dict(
            rounds=len(self.rounds),
            requested=total("requested"),
            decoded=decoded,
            accepted=accepted,
            acceptance_rate=accepted / decoded if decoded else 0.0,
            optimizer_steps=total("optimizer_steps"),
            teacher_attempts=total("teacher_attempts"),
            teacher_graph_evaluations=total("teacher_graph_evaluations"),
            verifier_evaluations=total("verifier_evaluations"),
            readout_evaluations=total("readout_evaluations"),
            achieved_examples=sum(getattr(r, "achieved_examples", 0) for r in self.rounds),
            teacher_seconds=total("teacher_seconds"),
            training_seconds=total("training_seconds"),
        )
