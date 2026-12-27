"""Residual neural regression of realized conditions from graph features.

The transformer remains structural, fixed and outside this network. Sparse
feature matrices are densified only a mini-batch at a time; the fitted model
always returns to CPU so it can be serialized and copied into repair workers.
"""
from __future__ import annotations

from numbers import Integral
import math

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
import torch
from torch import nn


class ResidualConditionMLP(nn.Module):
    """Four hidden affine layers (projection plus three residual updates)."""

    def __init__(self, input_dim, output_dim, width=256, dropout=.1):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width),
                                   nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                          nn.GELU(), nn.Dropout(dropout))
            for _ in range(3)
        ])
        self.output = nn.Linear(width, output_dim)

    def forward(self, features):
        x = self.input(features)
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)


class ResidualMLPRegressor(RegressorMixin, BaseEstimator):
    """Multi-output regression with scale-balanced targets and early stopping.

    Validation is sampled only from the fit data, grouping identical conditions
    together. The external evaluation sets are never used. CPU inference is
    intentional: the graph scorer also runs inside parallel decoder workers.
    """

    def __init__(self, *, width=256, dropout=.1, epochs=200, batch_size=128,
                 learning_rate=1e-3, weight_decay=1e-4, patience=20,
                 validation_fraction=.1, min_delta=1e-4, seed=914,
                 device="auto", verbose=0):
        self.width = width
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.min_delta = min_delta
        self.seed = seed
        self.device = device
        self.verbose = verbose

    def _validate_settings(self):
        for name in ("width", "epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.patience is not None and (
            isinstance(self.patience, bool) or not isinstance(self.patience, Integral)
            or self.patience < 1
        ):
            raise ValueError("patience must be a positive integer or None")
        if not 0 <= self.dropout < 1 or not 0 <= self.validation_fraction < .5:
            raise ValueError("Invalid dropout or validation fraction")
        if (not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.weight_decay) or self.weight_decay < 0
                or not math.isfinite(self.min_delta) or self.min_delta < 0):
            raise ValueError("Invalid optimizer or early-stopping settings")

    def _device(self):
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _matrix(features):
        x = (sparse.csr_matrix(features, dtype=np.float32) if sparse.issparse(features)
             else np.asarray(features, dtype=np.float32))
        if x.ndim != 2 or not x.shape[1]:
            raise ValueError("Expected a two-dimensional graph feature matrix")
        values = x.data if sparse.issparse(x) else x
        if not np.isfinite(values).all():
            raise ValueError("Graph features must be finite")
        return x

    def _batch(self, features, indices, device):
        x = features[indices]
        if sparse.issparse(x):
            x = x.toarray()
        x = (x - self.feature_mean_) / self.feature_scale_
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def fit(self, X, y):
        from tqdm.auto import tqdm
        self._validate_settings()
        x = self._matrix(X)
        q = np.asarray(y, dtype=np.float32)
        self.single_output_ = q.ndim == 1
        if self.single_output_:
            q = q[:, None]
        if q.ndim != 2 or not q.shape[1] or len(q) != x.shape[0] or len(q) < 2 or not np.isfinite(q).all():
            raise ValueError("Expected aligned finite regression targets")
        rng = np.random.default_rng(self.seed)
        train = np.arange(len(q))
        validation = np.empty(0, dtype=int)
        # Avoid evaluating on another realization of an identical condition.
        _, groups = np.unique(q, axis=0, return_inverse=True)
        unique = np.unique(groups)
        if len(q) >= 32 and len(unique) >= 5 and self.validation_fraction:
            held = rng.permutation(unique)[:max(1, round(len(unique)*self.validation_fraction))]
            mask = np.isin(groups, held)
            train, validation = np.flatnonzero(~mask), np.flatnonzero(mask)
        self.validation_count_ = len(validation)
        self.n_features_in_ = x.shape[1]
        self.n_outputs_ = q.shape[1]
        xt = x[train]
        self.feature_mean_ = np.asarray(xt.mean(axis=0), dtype=np.float32).ravel()
        second = xt.power(2).mean(axis=0) if sparse.issparse(xt) else np.square(xt).mean(axis=0)
        std = np.sqrt(np.maximum(np.asarray(second).ravel() - self.feature_mean_**2, 0))
        # Never amplify tiny rare counts; retain unseen feature coordinates.
        self.feature_scale_ = np.maximum(std, 1.).astype(np.float32)
        self.target_mean_ = q[train].mean(axis=0)
        target_std = q[train].std(axis=0)
        self.constant_ = target_std < 1e-7
        self.target_scale_ = np.where(self.constant_, 1., target_std).astype(np.float32)
        targets = (q - self.target_mean_) / self.target_scale_
        device = self._device()
        cuda_devices = [device.index or torch.cuda.current_device()] if device.type == "cuda" else []
        self.history_ = []
        best = math.inf
        patience_best = math.inf
        best_state = None
        stagnant = 0
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.seed)
            model = ResidualConditionMLP(x.shape[1], q.shape[1], self.width, self.dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
            with tqdm(total=self.epochs, desc="Train graph-to-condition MLP", unit="epoch",
                      disable=not self.verbose) as progress:
                for epoch in range(self.epochs):
                    model.train()
                    order = rng.permutation(train)
                    train_sum = torch.zeros((), device=device)
                    for start in range(0, len(order), self.batch_size):
                        ids = order[start:start+self.batch_size]
                        yb = torch.as_tensor(targets[ids], device=device)
                        pred = model(self._batch(x, ids, device))
                        loss = (pred - yb).square().mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.)
                        opt.step()
                        train_sum += loss.detach()*len(ids)
                    train_loss = float(train_sum.cpu()) / len(train)
                    val_loss = None
                    if len(validation):
                        model.eval()
                        with torch.inference_mode():
                            val_sum = 0.
                            for start in range(0, len(validation), self.batch_size):
                                ids = validation[start:start+self.batch_size]
                                pred = model(self._batch(x, ids, device))
                                yb = torch.as_tensor(targets[ids], device=device)
                                val_sum += float((pred-yb).square().mean().cpu())*len(ids)
                        val_loss = val_sum/len(validation)
                    score = train_loss if val_loss is None else val_loss
                    if not math.isfinite(score):
                        raise ValueError("Non-finite graph observer training loss")
                    self.history_.append(dict(train_loss=train_loss, validation_loss=val_loss))
                    # Restore the actual lowest-loss checkpoint; min_delta only
                    # controls patience, not which epoch is retained.
                    if score < best:
                        best = score
                        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                        self.best_epoch_ = epoch+1
                    if score < patience_best-self.min_delta:
                        patience_best = score
                        stagnant = 0
                    else:
                        stagnant += 1
                    progress.update()
                    progress.set_postfix(loss=f"{train_loss:.4f}", val="-" if val_loss is None else f"{val_loss:.4f}")
                    if len(validation) and self.patience is not None and stagnant >= self.patience:
                        break
            model = model.cpu()
            model.load_state_dict(best_state)
            self.network_ = model.eval()
        self.n_epochs_ = len(self.history_)
        return self

    def predict(self, X):
        if not hasattr(self, "network_"):
            raise ValueError("Fit the MLP regressor first")
        x = self._matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected graph feature width")
        pred = np.empty((x.shape[0], self.n_outputs_), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, x.shape[0], self.batch_size):
                stop = min(start+self.batch_size, x.shape[0])
                z = self.network_(self._batch(x, slice(start, stop), "cpu")).numpy()
                pred[start:stop] = z*self.target_scale_ + self.target_mean_
        pred[:, self.constant_] = self.target_mean_[self.constant_]
        return pred[:, 0] if self.single_output_ else pred
