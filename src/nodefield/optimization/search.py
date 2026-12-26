"""One bounded optimization loop for arbitrary actual-graph scalar oracles."""

from __future__ import annotations

import math
import time
from numbers import Integral

import networkx as nx
import numpy as np

from .candidates import CandidatePool, Scored, _choose, _describe, _score
from .global_search import AdaptiveAllocation, _global_sample
from .local import PersistentLocalSearch
from .screening import ScreeningController
from .spaces import LabelledGraphSpace
from .types import (
    GraphObservation,
    OptimizationResult,
    OptimizationSettings,
    OptimizationStep,
)


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def optimize_graphs(
    model,
    seeds,
    oracle,
    *,
    budget,
    maximize=True,
    seed=914,
    batch_size=12,
    max_attempts=None,
    seed_scores=None,
    batch_oracle=False,
    target_score=None,
    patience=None,
    min_delta=0.0,
    time_limit=None,
    settings=None,
    use_feasibility=None,
    candidate_filter=None,
    space=None,
    verbose=0,
):
    """Run a bounded optimization; see :meth:`NodeField.optimize` for the public API."""
    start = time.perf_counter()
    config = OptimizationSettings() if settings is None else settings
    if not isinstance(config, OptimizationSettings):
        raise TypeError("settings must be OptimizationSettings")
    budget = _integer("budget", budget, 0)
    batch_size = _integer("batch_size", batch_size, 1)
    max_attempts = _integer(
        "max_attempts",
        config.attempts_per_query * budget if max_attempts is None else max_attempts,
        0,
    )
    if patience is not None:
        patience = _integer("patience", patience, 1)
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be finite and positive")
    if target_score is not None and not math.isfinite(target_score):
        raise ValueError("target_score must be finite")
    for name, value in (("maximize", maximize), ("batch_oracle", batch_oracle)):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be Boolean")
    if (config.surrogate == "cosine_distance" and maximize) or (
        config.surrogate == "cosine_similarity" and not maximize
    ):
        raise ValueError("Choose minimize for cosine_distance or maximize for cosine_similarity")
    if not callable(oracle):
        raise TypeError("oracle must be callable")
    seed = _integer("seed", seed, 0)
    rng = np.random.default_rng(seed)
    from nodefield.contracts import GraphCandidate

    if isinstance(seeds, (nx.Graph, GraphCandidate)):
        seeds = [seeds]
    else:
        seeds = list(seeds)
    if not seeds:
        raise ValueError("Supply at least one seed graph")
    seeds = [s.graph if isinstance(s, GraphCandidate) else s for s in seeds]
    if not all(isinstance(g, nx.Graph) for g in seeds):
        raise TypeError(
            "Supply NetworkX graphs or successful GraphCandidate results; exclude failed generation slots"
        )
    supplied = None if seed_scores is None else np.asarray(seed_scores, dtype=float)
    if supplied is not None and (
        supplied.shape != (len(seeds),) or not np.isfinite(supplied).all()
    ):
        raise ValueError("seed_scores requires one finite already-measured value per seed")
    if space is None:
        factory = getattr(getattr(model, "domain_adapter", None), "optimization_space", None)
        space = (
            factory(model, seeds, config)
            if factory is not None
            else LabelledGraphSpace(model, seeds, config)
        )
    if config.strategy == "global" and not space.supports_global:
        raise ValueError("Global search requires a graph-to-condition representation")
    gate = model._resolve_candidate_filter(candidate_filter, use_feasibility, verbose=verbose)
    pool = CandidatePool(space, gate)
    candidates, index_by_key = [], {}
    for i, g in enumerate(seeds):
        prepared = space.prepare(g)
        if prepared is None:
            raise ValueError(f"Seed graph {i} violates the domain or size constraints")
        key, _ = prepared
        if (
            key in index_by_key
            and supplied is not None
            and supplied[i] != supplied[index_by_key[key]]
        ):
            raise ValueError("Duplicate seed has conflicting supplied oracle scores")
        c = pool.register(prepared, "seed")
        if c is not None:
            index_by_key[key] = i
            candidates.append(c)
    if config.filter_seeds:
        candidates = pool.feasible(candidates)
    if not candidates:
        raise ValueError("All seed graphs were rejected by the feasibility filter")
    seed_rejections = len(seeds) - len(candidates)
    # Exclude seeds from proposal rejection counts; separately report them.
    pool.stats.clear()
    if supplied is None and len(candidates) > budget:
        raise ValueError("Budget must cover each distinct feasible seed, or supply seed_scores")
    archive = []
    history = []
    calls = attempts = encoded = stale_rounds = stale_calls = 0
    local_attempts = global_attempts = 0
    oracle_seconds = proposal_seconds = descriptor_seconds = surrogate_seconds = 0.0
    allocation = AdaptiveAllocation(config)
    screening = ScreeningController(config)
    reserve = []
    cost_sign = -1.0 if maximize else 1.0
    best_cost = patience_cost = float("inf")
    reason = None

    def observe(selected, values, counted):
        nonlocal calls, best_cost, patience_cost, stale_calls
        for c, value in zip(selected, values):
            if counted:
                calls += 1
            score = float(value)
            cost = cost_sign * score
            if config.surrogate == "cosine_distance" and not -1e-6 <= score <= 2.0 + 1e-6:
                raise ValueError("cosine_distance oracle scores must lie in [0, 2]")
            if config.surrogate == "cosine_similarity" and not -1.0 - 1e-6 <= score <= 1.0 + 1e-6:
                raise ValueError("cosine_similarity oracle scores must lie in [-1, 1]")
            obs = GraphObservation(
                c.graph, score, c.source, calls if counted else None, time.perf_counter() - start
            )
            archive.append(Scored(c, cost, obs))
            if cost < patience_cost - min_delta:
                stale_calls = 0
                patience_cost = cost
            elif counted and c.source != "seed":
                stale_calls += 1
            best_cost = min(best_cost, cost)

    def describe(items):
        nonlocal encoded, descriptor_seconds
        # Pure unscreened local search never needs a representation. In
        # particular it remains usable with a graph-only custom domain.
        if config.screen_factor == 1 and (config.strategy == "local" or not space.supports_global):
            return
        tick = time.perf_counter()
        encoded += _describe(space, items)
        descriptor_seconds += time.perf_counter() - tick

    def score(items):
        nonlocal oracle_seconds
        tick = time.perf_counter()
        values = _score(oracle, items, batch_oracle)
        oracle_seconds += time.perf_counter() - tick
        return values

    if supplied is None:
        for at in range(0, len(candidates), batch_size):
            chunk = candidates[at : at + batch_size]
            observe(chunk, score(chunk), True)
    else:
        observe(candidates, [supplied[index_by_key[c.key]] for c in candidates], False)

    def step(i, selected, factor=1, correlation=None, quota=0):
        return OptimizationStep(
            i,
            calls,
            attempts,
            cost_sign * best_cost,
            len(selected),
            sum(c.source == "local" for c in selected),
            sum(c.source == "global" for c in selected),
            len(reserve),
            time.perf_counter() - start,
            factor,
            correlation,
            quota,
        )

    def stop():
        if target_score is not None and best_cost <= cost_sign * target_score:
            return "target_score"
        if calls >= budget:
            return "budget"
        if time_limit is not None and time.perf_counter() - start >= time_limit:
            return "time_limit"
        if patience is not None and stale_calls >= patience:
            return "patience"
        if attempts >= max_attempts and not reserve:
            return "attempt_budget"
        return None

    # A known optimum, a seed-only budget, or an expired time limit needs
    # no representation work. Otherwise encode the accepted seeds once.
    if stop() is None:
        describe(candidates)
    history.append(step(0, candidates))
    local = PersistentLocalSearch(space, pool, config, rng)
    from tqdm.auto import tqdm

    with tqdm(
        total=budget, initial=calls, desc="Optimize", unit="oracle query", disable=not verbose
    ) as bar:
        while (reason := stop()) is None:
            round_no = len(history)
            slots = min(batch_size, budget - calls)
            cap = min(max_attempts - attempts, config.attempts_per_query * slots)
            global_quota = allocation.quota(round_no, slots, stale_rounds, space.supports_global)
            factor = screening.factor(round_no, archive)
            need = max(0, factor * slots - len(reserve))
            global_need = (
                need
                if config.strategy == "global"
                else max(0, global_quota - sum(c.source == "global" for c in reserve))
            )
            new = []
            used = 0
            proposal_tick = time.perf_counter()
            attempted_global = False
            if global_need and cap:
                global_cap = cap if config.strategy == "global" else min(cap, 3 * global_need)
                produced, n = _global_sample(
                    model, space, pool, archive, global_need, global_cap, rng, batch_size
                )
                new.extend(produced)
                used += n
                global_attempts += n
                attempted_global = n > 0
            if config.strategy != "global" and used < cap:
                local_need = max(0, need - len(new))
                produced, n = local.sample(archive, local_need, cap - used)
                new.extend(produced)
                used += n
                local_attempts += n
                # A genuinely exhausted local region can still be escaped by
                # the conditional generator, even on an unscheduled round.
                if (
                    config.strategy == "adaptive"
                    and space.supports_global
                    and used < cap
                    and len(reserve) + len(new) < slots
                ):
                    produced, n = _global_sample(
                        model,
                        space,
                        pool,
                        archive,
                        slots - len(reserve) - len(new),
                        cap - used,
                        rng,
                        batch_size,
                    )
                    new.extend(produced)
                    used += n
                    global_attempts += n
                    attempted_global = attempted_global or n > 0
            attempts += used
            proposal_seconds += time.perf_counter() - proposal_tick
            describe(new)
            reserve.extend(new)
            tick = time.perf_counter()
            chosen, predictions = _choose(
                reserve, archive, slots, global_quota, config, rng, factor, space
            )
            surrogate_seconds += time.perf_counter() - tick
            selected = [reserve[i] for i in chosen]
            picked = set(chosen)
            reserve = [c for i, c in enumerate(reserve) if i not in picked]
            before = best_cost
            correlation = None
            if selected:
                values = score(selected)
                correlation = screening.observe(round_no, predictions, cost_sign * values)
                global_improved = any(
                    c.source == "global" and cost_sign * v < before - min_delta
                    for c, v in zip(selected, values)
                )
                observe(selected, values, True)
                bar.update(len(selected))
            else:
                global_improved = False
            allocation.record(round_no, attempted_global, global_improved)
            stale_rounds = 0 if best_cost < before - min_delta else stale_rounds + 1
            history.append(step(round_no, selected, factor, correlation, global_quota))
            if verbose:
                bar.set_postfix(best=f"{cost_sign * best_cost:.5g}", attempts=attempts)
            if not selected and used == 0:
                reason = stop() or "exhausted"
                break
    return OptimizationResult(
        observations=tuple(r.observation for r in archive),
        history=tuple(history),
        maximize=bool(maximize),
        budget=budget,
        max_attempts=max_attempts,
        oracle_calls=calls,
        attempts=attempts,
        stop_reason=reason,
        elapsed=time.perf_counter() - start,
        rejected_invalid=pool.stats["invalid"],
        rejected_infeasible=pool.stats["infeasible"],
        rejected_duplicates=pool.stats["duplicates"],
        descriptor_encodings=encoded,
        seed_rejections=seed_rejections,
        local_attempts=local_attempts,
        global_attempts=global_attempts,
        feasibility_checks=pool.gate_checks,
        oracle_seconds=oracle_seconds,
        proposal_seconds=proposal_seconds,
        descriptor_seconds=descriptor_seconds,
        surrogate_seconds=surrogate_seconds,
        feasibility_seconds=pool.gate_seconds,
    )
