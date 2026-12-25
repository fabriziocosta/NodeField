"""A bounded regression surrogate for arbitrary finite scalar observations."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _bounded_indices(costs, max_rows):
    """Retain elite observations and a time-spanning sample of remaining rows."""
    if len(costs) <= max_rows:
        return np.arange(len(costs))
    ordered = np.argsort(costs, kind="stable")
    elite = ordered[: max_rows // 3]
    remaining = np.setdiff1d(np.arange(len(costs)), elite)
    keep = remaining[np.linspace(0, len(remaining) - 1, max_rows - len(elite), dtype=int)]
    return np.r_[elite, keep]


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
        # Never fit on speculative scores.
        indices = _bounded_indices(y, self.max_rows)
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


class CosineOracleSurrogate:
    """Optional known-metric prior, independent of the graph representation.

    Select it only when the oracle is cosine distance/similarity in exactly
    the feature coordinates provided by the search space. The hidden
    direction is estimated from observed scores, never supplied.
    """

    def __init__(self, prior, max_rows=192, ridge=0.005, *, distance=True):
        prior = np.asarray(prior, float)
        if prior.ndim != 1 or not np.isfinite(prior).all():
            raise ValueError("Cosine prior must be a finite feature vector")
        self.prior = prior / max(np.linalg.norm(prior), 1e-12)
        self.coef = self.prior.copy()
        self.max_rows, self.ridge = max_rows, ridge
        self.offset = 1.0 if distance else 0.0

    @staticmethod
    def normalize(x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def fit(self, features, costs):
        x, y = np.asarray(features, float), np.asarray(costs, float)
        if (
            x.ndim != 2
            or y.shape != (len(x),)
            or not len(x)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Expected finite cosine-feature and cost rows")
        similarity = self.offset - y
        if np.any(np.abs(similarity) > 1.0 + 1e-6):
            raise ValueError("The explicit cosine surrogate requires cosine-valued oracle scores")
        ids = _bounded_indices(y, self.max_rows)
        x, similarity = x[ids], similarity[ids]
        x = self.normalize(x)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            kernel = x @ x.T
            residual = similarity - x @ self.prior
        kernel.flat[:: len(kernel) + 1] += self.ridge
        if not np.isfinite(kernel).all() or not np.isfinite(residual).all():
            raise FloatingPointError("Nonfinite cosine surrogate training values")
        self._x = x
        self._factor = cho_factor(kernel, check_finite=False)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            self.coef = self.prior + x.T @ cho_solve(self._factor, residual, check_finite=False)
        if not np.isfinite(self.coef).all():
            raise FloatingPointError("Nonfinite cosine surrogate coefficients")
        return self

    def predict(self, features):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = self.offset - self.normalize(features) @ self.coef
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite cosine surrogate predictions")
        return values

    def uncertainty(self, features):
        x = self.normalize(features)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            k = self._x @ x.T
            variance = 1 - np.sum(k * cho_solve(self._factor, k, check_finite=False), axis=0)
        return np.sqrt(np.clip(variance, 0, 1))


def fit_oracle_surrogate(config, archive, space=None):
    """Fit the configured model using measured actual-graph observations."""
    costs = np.asarray([r.cost for r in archive])
    # Stack only the bounded selected feature rows, not the entire archive.
    ids = _bounded_indices(costs, config.surrogate_rows)
    features = np.stack([archive[i].candidate.features for i in ids])
    costs = costs[ids]
    if config.surrogate == "generic":
        estimator = OracleSurrogate(
            config.surrogate_rows, config.surrogate_ridge, config.nonlinear_weight
        )
    else:
        seeds = np.stack([r.candidate.features for r in archive if r.candidate.source == "seed"])
        prior = seeds.mean(axis=0)
        transform = getattr(space, "cosine_prior", None)
        if transform is not None:
            prior = transform(prior)
        estimator = CosineOracleSurrogate(
            prior,
            config.surrogate_rows,
            config.surrogate_ridge,
            distance=config.surrogate == "cosine_distance",
        )
    return estimator.fit(features, costs)
