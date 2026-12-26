"""Interleaved, independently supervised feasibility regularization.

The exact, positive-support estimator is fixed after fitting real training
graphs. A small equivariant readout learns from freshly decoded node fields;
only the readout's frozen predictions are differentiated into the generator.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FeasibilityLearningSettings:
    """Opt-in budget for on-policy feasibility supervision during node training."""

    weight: float = .2
    warmup_steps: int = 500
    refresh_interval: int = 250
    conditions_per_refresh: int = 64
    draws: int = 2
    readout_steps: int = 80
    readout_batch_size: int = 96
    replay_capacity: int = 4096
    recent_fraction: float = .5
    learning_rate: float = .001
    width: int = 64
    validation_conditions: int = 64
    workers: int = 1

    def __post_init__(self):
        positive = (self.refresh_interval, self.conditions_per_refresh, self.draws,
                    self.readout_steps, self.readout_batch_size, self.replay_capacity,
                    self.width, self.validation_conditions, self.workers)
        if (any(not isinstance(x, int) or x < 1 for x in positive)
                or self.width % 4 or not isinstance(self.warmup_steps, int) or self.warmup_steps < 0
                or not math.isfinite(self.weight) or self.weight <= 0
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not 0 <= self.recent_fraction <= 1):
            raise ValueError("Invalid feasibility learning schedule")


class FeasibilityReadout(nn.Module):
    """Permutation-equivariant readout with graph or node-supervised targets."""

    def __init__(self, node_dim, mode="local", width=64):
        super().__init__()
        if mode not in ("count", "local"):
            raise ValueError("Choose count or local readout")
        self.mode = mode
        self.input = nn.Sequential(nn.Linear(node_dim, width), nn.LayerNorm(width), nn.GELU())
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, nodes, mask):
        h = self.input(nodes)
        update, _ = self.attention(h, h, h, key_padding_mask=~mask, need_weights=False)
        h = self.norm(h + update)
        if self.mode == "local":
            return F.softplus(self.output(h).squeeze(-1)) * mask
        pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return F.softplus(self.output(pooled).squeeze(-1))

    def loss(self, nodes, mask, risk):
        output = self(nodes, mask)
        if self.mode == "local":
            error = F.smooth_l1_loss(output, torch.log1p(risk), reduction="none") * mask
            return (error.sum(1) / mask.sum(1).clamp_min(1)).mean()
        target = torch.log1p((risk * mask).sum(1) / mask.sum(1).clamp_min(1))
        return F.smooth_l1_loss(output, target)

    def penalty(self, nodes, mask):
        output = self(nodes, mask)
        if self.mode == "local":
            return (output.sum(1) / mask.sum(1).clamp_min(1)).mean()
        return output.mean()


def measure_proposal(decoder, estimator, proposal):
    """Measure actual node-local counts, aligned to explicit proposal slot IDs."""
    from nodefield.pipeline import NodeField
    raw = getattr(decoder, "decode_raw", decoder)
    candidate = NodeField._validate_candidate(raw(proposal), proposal)
    if candidate is None:
        return None
    graph = candidate.graph
    ids = list(graph)
    if set(ids) != set(range(proposal.node_count)):
        raise ValueError("Feasibility learning requires decoded node IDs matching proposal slots")
    risk = np.asarray(estimator.node_violations([graph])[0], dtype=np.float32)
    if risk.ndim == 2:
        risk = risk.sum(axis=1)
    if risk.shape != (proposal.node_count,) or np.any(risk < 0) or not np.isfinite(risk).all():
        raise ValueError("Expected one nonnegative finite violation count per decoded node")
    return risk[np.argsort(ids)], candidate


_WORKER = None


def _initialize_worker(payload):
    import cloudpickle
    global _WORKER
    _WORKER = cloudpickle.loads(payload)
    torch.set_num_threads(1)


def _measure_worker(proposal):
    return measure_proposal(*_WORKER, proposal)


class InterleavedFeasibilityLearner:
    """Bounded replay, periodic on-policy labels and a frozen gradient readout."""

    def __init__(self, model, settings, validation_batches):
        self.model = model
        self.settings = settings
        self.estimator = model.ensure_feasibility()
        if not callable(getattr(self.estimator, "node_violations", None)):
            raise ValueError("Feasibility learning requires node_violations(graphs)")
        if validation_batches is None:
            raise ValueError("Feasibility learning requires independent validation batches")
        self.rng = np.random.default_rng(model.settings.training.seed + 231)
        self.readout = FeasibilityReadout(model.backbone.node_dim, width=settings.width).to(model.device)
        self.optimizer = torch.optim.AdamW(self.readout.parameters(), lr=settings.learning_rate)
        self.replay = deque(maxlen=settings.replay_capacity)
        self.ready = False
        self.refreshes = 0
        self.executor = None
        # Fixed, bounded validation panel, never added to readout replay.
        # Reservoir sample evenly across all validation batches.
        rows = []
        validation_rng = np.random.default_rng(model.settings.training.seed + 232)
        seen = 0
        for batch in validation_batches():
            for q in self.raw_conditions(batch):
                seen += 1
                if len(rows) < settings.validation_conditions:
                    rows.append(q.copy())
                else:
                    index = validation_rng.integers(seen)
                    if index < len(rows):
                        rows[index] = q.copy()
        if not rows:
            raise ValueError("Feasibility validation batch factory is empty")
        self.validation_q = np.stack(rows)

    def __enter__(self):
        if self.settings.workers > 1:
            import cloudpickle
            from joblib.externals.loky import ProcessPoolExecutor
            self.executor = ProcessPoolExecutor(
                max_workers=self.settings.workers, initializer=_initialize_worker,
                initargs=(cloudpickle.dumps((self.model.decoder, self.estimator)),),
                env={k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                      "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")})
        return self

    def __exit__(self, *exc):
        if self.executor is not None:
            self.executor.shutdown(wait=True, kill_workers=True)
        return False

    def raw_conditions(self, batch):
        raw = getattr(batch, "raw_condition", None)
        if raw is not None:
            return raw.detach().cpu().numpy().copy()
        q = batch.q.detach().cpu().numpy()
        scale = self.model.condition_scale
        if isinstance(scale, torch.Tensor):
            scale = scale.detach().cpu().numpy()
        return q.copy() if scale is None else q * np.asarray(scale, dtype=np.float32)

    def _measure(self, q, seed, progress=None):
        # Inference sets module modes and reseeds Torch. Preserve the training
        # state (including accelerator RNG) around these independently seeded draws.
        model = self.model
        flags = model.backbone.training, model.head.training
        device_type = model.device.type
        accelerator = getattr(torch, device_type, None)
        accelerator_state = None
        if device_type in ("mps", "cuda"):
            accelerator_state = accelerator.get_rng_state()
        try:
            with torch.random.fork_rng(devices=[]):
                proposals = model.propose(q, seed=int(seed))
        finally:
            if accelerator_state is not None:
                accelerator.set_rng_state(accelerator_state)
            model.backbone.train(flags[0])
            model.head.train(flags[1])
        if self.executor is None:
            measured = []
            for proposal in proposals:
                measured.append(measure_proposal(model.decoder, self.estimator, proposal))
                if progress is not None:
                    progress.update(1)
        else:
            from concurrent.futures import as_completed
            # Update as each worker finishes, not in input order. Keep the
            # results aligned with original requests for reproducible training.
            futures = {self.executor.submit(_measure_worker, p): i
                       for i, p in enumerate(proposals)}
            measured = [None] * len(proposals)
            for future in as_completed(futures):
                measured[futures[future]] = future.result()
                if progress is not None:
                    progress.update(1)
        return proposals, measured

    def due(self, step):
        return (step >= self.settings.warmup_steps
                and (step-self.settings.warmup_steps) % self.settings.refresh_interval == 0)

    def refresh(self, batch, *, verbose=0):
        q = self.raw_conditions(batch)
        cfg = self.settings
        ids = self.rng.choice(len(q), min(len(q), cfg.conditions_per_refresh), replace=False)
        attempts = decoded = feasible = 0
        from tqdm.auto import tqdm
        with tqdm(total=len(ids)*cfg.draws, desc="Explore: decode / measure", unit="graph",
                  position=1, leave=False, disable=not verbose) as progress:
            for _ in range(cfg.draws):
                proposals, results = self._measure(q[ids], self.rng.integers(2**31), progress)
                attempts += len(proposals)
                for proposal, result in zip(proposals, results):
                    if result is None:
                        continue
                    risk, _ = result
                    self.replay.append((proposal.nodes.copy(), risk.copy()))
                    decoded += 1
                    validator = getattr(self.model.decoder, "valid_graph", None)
                    feasible += int(not risk.any() and
                                    (validator is None or validator(result[1].graph)))
        self.refreshes += 1
        row = dict(feasibility_refresh=self.refreshes, feasibility_attempts=attempts,
                   feasibility_decoded=decoded, feasibility_feasible=feasible,
                   feasibility_replay=len(self.replay), feasibility_readout_loss=None)
        if not decoded:
            # No pseudo-labels for failed discrete decodes. Keep the ordinary
            # objective rather than trusting an uncalibrated/stale predictor.
            self.ready = False
            return row
        self.readout.train().requires_grad_(True)
        losses = []
        replay = list(self.replay)
        recent = min(decoded, len(replay))
        older = len(replay) - recent
        size = min(cfg.readout_batch_size, len(replay))
        # Prioritize fresh on-policy labels while replaying older outcomes.
        n_recent = min(recent, max(size-older, round(size*cfg.recent_fraction)))
        n_older = size - n_recent
        with tqdm(range(cfg.readout_steps), desc="Explore: train feasibility readout",
                  unit="step", position=1, leave=False, disable=not verbose) as progress:
            for step in progress:
                ids = np.concatenate((
                    self.rng.choice(recent, n_recent, replace=False) + older,
                    self.rng.choice(older, n_older, replace=False)))
                records = [replay[i] for i in ids]
                n = max(len(x) for x, _ in records)
                x = np.zeros((len(records), n, self.model.backbone.node_dim), np.float32)
                mask = np.zeros((len(records), n), bool)
                risk = np.zeros((len(records), n), np.float32)
                for i, (nodes, target) in enumerate(records):
                    k = len(nodes)
                    x[i, :k], mask[i, :k], risk[i, :k] = nodes, True, target
                x, mask, risk = (torch.as_tensor(v, device=self.model.device) for v in (x, mask, risk))
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.readout.loss(x, mask, risk)
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if verbose and (step == 0 or (step + 1) % 10 == 0 or step + 1 == cfg.readout_steps):
                    progress.set_postfix(loss=f"{losses[-1]:.4f}")
        self.optimizer.zero_grad(set_to_none=True)
        self.readout.eval().requires_grad_(False)
        self.ready = True
        row["feasibility_readout_loss"] = float(np.mean(losses))
        return row

    def penalty(self, nodes, mask):
        if not self.ready:
            return nodes.new_zeros(())
        return self.readout.penalty(nodes, mask)

    def validate(self, *, verbose=0):
        """Independent decoded-graph criterion; never select by a changing proxy."""
        from tqdm.auto import tqdm
        with tqdm(total=len(self.validation_q), desc="Validate: decode / measure", unit="graph",
                  position=1, leave=False, disable=not verbose) as progress:
            proposals, results = self._measure(
                self.validation_q, self.model.settings.training.seed + 8017, progress)
        severity, discrepancies = [], []
        decoded = feasible = 0
        with tqdm(zip(proposals, results), total=len(proposals), desc="Validate: condition fidelity",
                  unit="graph", position=1, leave=False, disable=not verbose) as progress:
            for proposal, result in progress:
                if result is None:
                    severity.append(1.)
                    discrepancies.append(1.)
                    continue
                risk, candidate = result
                decoded += 1
                validator = getattr(self.model.decoder, "valid_graph", None)
                hard_valid = validator is None or validator(candidate.graph)
                feasible += int(not risk.any() and hard_valid)
                if not hard_valid:
                    severity.append(1.)
                    discrepancies.append(1.)
                    continue
                # Bounded actual local risk; failed decodes incur maximal cost.
                severity.append(float(-np.expm1(-np.log1p(risk).mean())))
                verifier = getattr(self.model.domain_adapter, "feasibility_validation_score", None)
                measured = verifier(proposal.condition, candidate) if callable(verifier) else None
                score = float(self.model._score(proposal.condition, [candidate])[0] if measured is None else measured)
                if not math.isfinite(score):
                    raise ValueError("Feasibility validation discrepancy must be finite")
                score = max(0., score)
                discrepancies.append(score / (1. + score))
        return dict(validation_feasibility_penalty=float(np.mean(severity)),
                    validation_condition_penalty=float(np.mean(discrepancies)),
                    validation_decoded=decoded, validation_feasible=feasible,
                    validation_requests=len(proposals))
