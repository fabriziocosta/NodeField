"""Bounded conditional graph sampling and population sampling."""
from __future__ import annotations
import numpy as np
from nodefield.contracts import GraphCandidate, SampleResult, PopulationSampleResult

def generate(self, conditions, *, seed=None, candidate_filter=None,
             use_feasibility=None, feasibility_repair_budget=None, conditioning_refinement_budget=None) -> list[GraphCandidate | None]:
    """Decode, select and refine exactly one candidate per request."""
    candidate_filter = self._resolve_candidate_filter(candidate_filter, use_feasibility)
    q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
    settings = self.settings.generation
    if settings.draws > 1 and settings.rank_candidates and self.scorer is None:
        raise ValueError("Multiple draws require an explicit candidate scorer")
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    repair = FeasibilityRepair.resolve(self, feasibility_repair_budget, candidate_filter,
                                       settings.seed if seed is None else seed, workers=1, refinement_budget=conditioning_refinement_budget)
    candidates = [[] for _ in q]
    for draw in range(settings.draws):
        proposals = self.propose(
            q,
            seed=(settings.seed if seed is None else seed) + draw
            if seed is not None or settings.draws > 1 or settings.latent_noise
            else None,
        )
        for i, candidate in enumerate(repair.decode_many(proposals)):
            if candidate is not None:
                candidates[i].append(candidate)
    if candidate_filter is not None:
        flat = [candidate for pool in candidates for candidate in pool]
        keep = iter(repair.keep(flat))
        candidates = [repair.select(condition, pool, [next(keep) for _ in pool], limit=1)
                      for condition, pool in zip(q, candidates)]
    output = []
    for condition, pool in zip(q, candidates):
        if not pool:
            output.append(None)
            continue
        i = int(np.argmin(self._score(condition, pool))) if settings.rank_candidates else 0
        output.extend(repair.refine_selected(condition, [pool[i]]))
    return output



def generate_samples(self, condition, *, n_samples, max_attempts=None,
                     candidate_filter=None, deduplicator=None, use_feasibility=None,
                     deduplicate=None, seed=None, batch_size=64, proposal_draws=None,
                     feasibility_repair_budget=None, conditioning_refinement_budget=None, repair_workers=None, verbose=0) -> SampleResult:
    """Generate accepted samples for one condition, with a strict proposal cap.

    proposal_draws optionally overrides the oversampling multiplier per
    missing accepted sample; one avoids ranking surplus draws before an
    external oracle can score the returned graphs.
    Every valid decoded graph is tested by the optional Boolean filter.
    With feasibility_repair_budget > 0, rejected decoded graphs may be
    repaired using measured node-local violations before resampling.
    The budget caps additional scored edits per rejected proposal.
    conditioning_refinement_budget caps extra scored edits per selected
    sample. Only strictly better feasible structures replace selected samples.
    repair_workers controls concurrent independent repairs (1 is serial; None auto).
    Full parallel waves may score up to workers-1 surplus repairs in the final
    wave; all edit evaluations are counted and accepted samples keep serial order.
    If supplied, a request-local graph deduplicator rejects repeated final
    graphs within and across batches. Preserve feasible unique samples until
    the requested count is reached;
    when the final batch contains surplus, keep those scoring best against
    the condition. No threshold relaxation or infeasible fallback.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if max_attempts is None:
        max_attempts = 10 * n_samples
    if (not isinstance(max_attempts, (int, np.integer)) or max_attempts < 1
            or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError("max_attempts and batch_size must be positive integers")
    q = np.atleast_2d(np.asarray(condition, dtype=np.float32))
    if q.ndim != 2 or len(q) != 1:
        raise ValueError("generate_samples requires exactly one condition vector")
    settings = self.settings.generation
    draws = settings.draws if proposal_draws is None else proposal_draws
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("proposal_draws must be a positive integer")
    candidate_filter = self._resolve_candidate_filter(candidate_filter, use_feasibility, verbose=verbose)
    deduplicator = self._resolve_deduplicator(deduplicator, deduplicate)
    seed = settings.seed if seed is None else int(seed)
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    repair = FeasibilityRepair.resolve(self, feasibility_repair_budget, candidate_filter, seed, verbose=verbose,
                                       workers=repair_workers, refinement_budget=conditioning_refinement_budget)
    result = []
    attempts = decoded = feasible = duplicates = 0
    from tqdm.auto import tqdm
    with repair, tqdm(total=max_attempts, desc='Generate samples', unit='proposal', disable=not verbose) as progress:
        while len(result) < n_samples and attempts < max_attempts:
            missing = n_samples - len(result)
            count = min(batch_size, max_attempts-attempts, missing*draws)
            pool = []
            proposals = self.propose(np.repeat(q, count, axis=0), seed=seed+attempts)
            for candidate in repair.decode_many(proposals):
                if candidate is not None:
                    pool.append(candidate)
            attempts += count
            decoded += len(pool)
            accepted = repair.select(q[0], pool, repair.keep(pool), limit=missing)
            feasible += len(accepted)
            if deduplicator is not None:
                # Deduplicate the final refined graph, not its initial proposal.
                if accepted:
                    deduplicator.fit([c.graph for c in result])
                    kept = deduplicator.filter([c.graph for c in accepted])
                    by_id = {id(c.graph): c for c in accepted}
                    duplicates += len(accepted) - len(kept)
                    accepted = [by_id[id(g)] for g in kept]
            if len(accepted) > missing:
                if settings.rank_candidates:
                    order = np.argsort(self._score(q[0], accepted), kind="stable")[:missing]
                    accepted = [accepted[i] for i in order]
                else:
                    accepted = accepted[:missing]
            accepted = repair.refine_selected(q[0], accepted, deduplicator=deduplicator, previous=result)
            result.extend(accepted)
            progress.update(count)
            if verbose:
                progress.set_postfix(accepted=f'{len(result)}/{n_samples}', feasible=feasible,
                                     repaired=repair.repaired, duplicates=duplicates)
    return SampleResult(result, int(n_samples), int(max_attempts), attempts, decoded, feasible,
                        duplicates, deduplicator is not None, *repair.counts)



def generate_population_samples(self, conditions, *, max_attempts_per_condition=10,
                                batch_size=64, proposal_draws=None, seed=None,
                                candidate_filter=None, deduplicator=None,
                                use_feasibility=None, deduplicate=None, feasibility_repair_budget=None,
                                conditioning_refinement_budget=None):
    """Draw one accepted graph per proposed condition in parallel batches.

    Each slot has its own strict raw-proposal budget; failed slots are
    returned as None, never reassigned silently. Surplus accepted graphs
    are ranked by the model's condition scorer, without an external oracle.
    Deduplication, if enabled, is shared across the returned population.
    """
    q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
    settings = self.settings.generation
    draws = settings.draws if proposal_draws is None else proposal_draws
    for name, value in (("max_attempts_per_condition", max_attempts_per_condition),
                        ("batch_size", batch_size), ("proposal_draws", draws)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if q.ndim != 2 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Expected nonempty finite condition rows")
    candidate_filter = self._resolve_candidate_filter(candidate_filter, use_feasibility)
    deduper = self._resolve_deduplicator(deduplicator, deduplicate)
    seed = settings.seed if seed is None else int(seed)
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    repair = FeasibilityRepair.resolve(self, feasibility_repair_budget, candidate_filter, seed, workers=1, refinement_budget=conditioning_refinement_budget)
    attempts = np.zeros(len(q), dtype=int)
    result = [None] * len(q)
    decoded = feasible = duplicates = 0
    while True:
        pending = [i for i, c in enumerate(result)
                   if c is None and attempts[i] < max_attempts_per_condition]
        if not pending:
            break
        slots = np.repeat(pending, np.minimum(draws, max_attempts_per_condition-attempts[pending]))
        pools = {i: [] for i in pending}
        for start in range(0, len(slots), batch_size):
            ids = slots[start:start+batch_size]
            proposals = self.propose(q[ids], seed=seed+int(attempts.sum()))
            np.add.at(attempts, ids, 1)
            pairs = list(zip(ids, repair.decode_many(proposals)))
            pairs = [(i, c) for i, c in pairs if c is not None]
            decoded += len(pairs)
            keep = repair.keep([c for _, c in pairs])
            rejected = {i: [] for i in pending}
            for (i, c), accepted in zip(pairs, keep):
                if accepted:
                    feasible += 1
                    pools[i].append(c)
                elif repair.budget:
                    rejected[i].append(c)
            for i, pool in rejected.items():
                if pool and not pools[i]:
                    repaired = repair.select(q[i], pool, [False]*len(pool), limit=1)
                    feasible += len(repaired)
                    pools[i].extend(repaired)
        for i in pending:
            pool = pools[i]
            if not pool:
                continue
            if deduper is not None:
                deduper.fit([c.graph for c in result if c is not None])
                kept = deduper.filter([c.graph for c in pool])
                by_id = {id(c.graph): c for c in pool}
                duplicates += len(pool)-len(kept)
                pool = [by_id[id(g)] for g in kept]
            if pool:
                chosen = pool[int(np.argmin(self._score(q[i], pool)))] if len(pool)>1 and settings.rank_candidates else pool[0]
                result[i] = repair.refine_selected(q[i], [chosen], deduplicator=deduper,
                    previous=[c for c in result if c is not None])[0]
    return PopulationSampleResult(tuple(result), attempts, decoded, feasible, duplicates, *repair.counts)

