"""Validation checkpoint selection, independent of model and graph domain."""
from dataclasses import dataclass, field
import copy
import math
from typing import Any


@dataclass
class EarlyStopping:
    """Patience counts validation checks, not optimizer steps.

    Significant improvements reset patience; the lowest observed loss is
    always retained, even when its improvement is smaller than min_delta.
    """
    patience: int | None
    min_delta: float = 0.0
    best_loss: float = field(init=False, default=math.inf)
    best_step: int | None = field(init=False, default=None)
    stale_checks: int = field(init=False, default=0)
    _anchor: float = field(init=False, default=math.inf)
    _state: dict[str, Any] | None = field(init=False, default=None, repr=False)

    def __post_init__(self):
        if self.patience is not None and self.patience < 1:
            raise ValueError("Patience must be positive or None")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")

    def observe(self, model, loss: float, step: int) -> bool:
        """Record an actual validation score; return whether to stop."""
        if not math.isfinite(loss):
            raise ValueError("Validation loss is not finite")
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_step = step
            self._state = {
                name: value.detach().cpu().clone() if hasattr(value, "detach") else copy.deepcopy(value)
                for name, value in model.state_dict().items()
            }
        if loss < self._anchor - self.min_delta:
            self._anchor = loss
            self.stale_checks = 0
        else:
            self.stale_checks += 1
        return self.patience is not None and self.stale_checks >= self.patience

    def restore(self, model):
        """Restore exactly the lowest-loss checkpoint, including buffers."""
        if self._state is None:
            raise ValueError("No validation checkpoint is available")
        model.load_state_dict(self._state)
