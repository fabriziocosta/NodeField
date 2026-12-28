"""Conditional exploration and adaptive allocation of global search slots."""

from __future__ import annotations

import math

import numpy as np


class AdaptiveAllocation:
    """Primarily local search, with less frequent unproductive global excursions."""

    def __init__(self, config):
        self.config = config
        self.last_global_round = 0
        self.global_stale = 0

    def quota(self, round_no, slots, stale_rounds, supports_global):
        config = self.config
        if config.strategy == "global":
            return slots
        if config.strategy != "adaptive" or not supports_global or not config.global_fraction:
            return 0
        # Failed global excursions reduce their frequency. Local stagnation
        # shortens the cooldown without spending every round on the generator.
        interval = config.global_interval * (1 + min(self.global_stale, 3))
        since = round_no - self.last_global_round
        scheduled = since >= interval
        stagnating = stale_rounds >= config.stagnation_rounds and since >= max(1, interval // 2)
        if scheduled or stagnating:
            fraction = max(0.5, config.global_fraction) if stagnating else config.global_fraction
            return max(1, math.ceil(slots * fraction))
        return 0

    def record(self, round_no, attempted, improved):
        if attempted:
            self.last_global_round = round_no
            self.global_stale = 0 if improved else self.global_stale + 1


def _condition_proposals(space, archive, count, rng):
    """Explore around measured candidates; never optimize fictitious oracle values."""
    available = [r for r in archive if r.candidate.condition is not None]
    if not available:
        return []
    ranked = sorted(available, key=lambda r: r.cost)
    elite = ranked[: max(1, min(len(ranked), 8))]
    out = []
    for i in range(count):
        anchor = elite[i % len(elite)].candidate.condition
        group = elite if rng.random() < 0.75 else ranked
        other = group[int(rng.integers(len(group)))].candidate.condition
        # Both interpolation and modest extrapolation preserve the observed
        # descriptor subspace. Repeated conditions can draw new graph samples.
        alpha = 0.0 if i == 0 else rng.uniform(-0.15, 1.15)
        q = (1 - alpha) * anchor + alpha * other
        perturb = getattr(space, "perturb_condition", None)
        if perturb is not None and i:
            q = perturb(q, rng)
        elif i and len(available) == 1:
            q = q + rng.normal(0, 0.05, size=q.shape) * np.abs(q)
        repaired = space.repair_condition(q)
        if repaired is not None:
            out.append(repaired)
    return out


def _global_sample(model, space, pool, archive, count, cap, rng, batch_size):
    """One decoded draw per condition slot; the proposal cap is literal."""
    accepted = []
    attempts = 0
    while len(accepted) < count and attempts < cap:
        size = min(cap - attempts, count - len(accepted), batch_size)
        q = _condition_proposals(space, archive, size, rng)
        if not q:
            break
        result = model.generate_population_samples(
            q,
            max_attempts_per_condition=1,
            batch_size=batch_size,
            proposal_draws=1,
            seed=int(rng.integers(2**31 - 1)),
            use_feasibility=False,
            deduplicate=False,
            feasibility_repair_budget=0,
            conditioning_refinement_budget=0,
        )
        used = int(np.sum(result.attempts))
        if not 0 <= used <= len(q) or len(result.candidates) != len(q):
            raise RuntimeError("Generator violated one-draw proposal accounting")
        attempts += used
        candidates = []
        for item in result.candidates:
            prepared = None if item is None else space.prepare(item.graph)
            c = pool.register(prepared, "global")
            if c is not None:
                candidates.append(c)
        accepted.extend(pool.feasible(candidates))
        if used == 0:
            break
    return accepted, attempts
