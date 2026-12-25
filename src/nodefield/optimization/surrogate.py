"""A bounded regression surrogate for arbitrary finite scalar observations."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class OracleSurrogate:
    """Regularized linear/polynomial kernel regression on observed graphs.

    No assumption about cosine distance, a hidden target descriptor, or
    objective direction. Unit vectors represent shape; an additional scaled
    norm coordinate preserves information about absolute counts. A centered
    score fit works equally for negative, large, or constant oracle values.
    """

    def __init__(self, max_rows=192, ridge=0.005, nonlinear_weight=0.2):
        self.max_rows = max_rows
        self.ridge = ridge
        self.nonlinear_weight = nonlinear_weight

    def _transform(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        unit = x / np.maximum(norms, 1e-12)
        magnitude = np.clip((np.log1p(norms) - self.norm_mean) / self.norm_scale, -5.0, 5.0)
        return np.column_stack((unit, 0.2 * magnitude))

    def _kernel(self, x, y):
        # Some Apple BLAS builds set stale floating-point status flags even
        # for bounded finite operands. Check the actual output explicitly.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            linear = x @ y.T
        if not np.isfinite(linear).all():
            raise FloatingPointError("Nonfinite surrogate kernel")
        nonlinear = (1.0 + linear) ** 2 / 4.0
        return (1.0 - self.nonlinear_weight) * linear + self.nonlinear_weight * nonlinear

    def fit(self, features, costs):
        x, y = np.asarray(features, float), np.asarray(costs, float)
        if x.ndim != 2 or y.shape != (len(x),) or not len(x):
            raise ValueError("One finite scalar cost is required per feature row")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Surrogate training requires finite observations")
        if len(x) > self.max_rows:
            # Retain the best third, and a deterministic time-spanning sample
            # of all other observations. Never fit on speculative scores.
            ordered = np.argsort(y, kind="stable")
            elite = ordered[: self.max_rows // 3]
            remaining = np.setdiff1d(np.arange(len(x)), elite)
            keep = remaining[
                np.linspace(0, len(remaining) - 1, self.max_rows - len(elite), dtype=int)
            ]
            indices = np.r_[elite, keep]
            x, y = x[indices], y[indices]
        norms = np.log1p(np.linalg.norm(x, axis=1))
        self.norm_mean = norms.mean()
        self.norm_scale = max(0.1, norms.std())
        self.x = self._transform(x)
        self.mean = float(y.mean())
        self.scale = max(float(y.std()), 1e-12)
        kernel = self._kernel(self.x, self.x)
        # Center the feature-space kernel for an unpenalized intercept.
        self.kernel_mean = kernel.mean(axis=0)
        self.kernel_grand = float(kernel.mean())
        kernel -= self.kernel_mean[None, :] + self.kernel_mean[:, None] - self.kernel_grand
        kernel.flat[:: len(kernel) + 1] += self.ridge
        self.alpha = cho_solve(
            cho_factor(kernel, check_finite=False), (y - self.mean) / self.scale, check_finite=False
        )
        return self

    def predict(self, features):
        kernel = self._kernel(self._transform(features), self.x)
        centered = (
            kernel - kernel.mean(axis=1, keepdims=True) - self.kernel_mean + self.kernel_grand
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            predicted = self.mean + self.scale * (centered @ self.alpha)
        if not np.isfinite(predicted).all():
            raise FloatingPointError("Nonfinite surrogate prediction")
        return predicted
