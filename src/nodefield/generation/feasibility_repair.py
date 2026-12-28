"""Optional inference-time feasibility repair and conditioning refinement.

Reuse the measured local search policy; never weaken the Boolean feasibility
gate or let a repair violate the decoder's hard typed inventory.
"""
from collections import Counter
from dataclasses import replace
from numbers import Integral
from copy import deepcopy

import numpy as np

from nodefield.training.feasibility_exploration import FeasibilityGuidance, guided_graph_search


class _RepairModel:
    """Process-local CPU view: exclude the neural field and graph head."""
    def __init__(self, model, use_support):
        self.decoder = model.decoder
        self.domain_adapter = None
        self.feasibility_estimator = model.ensure_feasibility() if use_support else None
        # Serialize only the actual scorer (including its fitted reverse map),
        # retaining its feedback terms exactly instead of recreating a closure.
        # map_location moves any accelerator tensors in the scorer to CPU.
        import io
        import cloudpickle
        import torch
        buffer = io.BytesIO()
        torch.save(model.scorer, buffer, pickle_module=cloudpickle)
        buffer.seek(0)
        self.scorer = torch.load(buffer, map_location="cpu", weights_only=False)
        from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder
        for callback in (self.scorer.descriptor, self.scorer.embeddings, getattr(self.scorer, "graph_prediction", None)):
            adapter = getattr(callback, "__self__", None)
            if adapter is not None:
                adapter.workers = 1
                observer = getattr(adapter, "graph_condition_regressor", None)
                if observer is not None:
                    observer.set_workers(1)
                if type(getattr(adapter, "kernel", None)) is AbstractStructureNodeEncoder:
                    adapter.kernel.workers = 1


    def ensure_feasibility(self):
        return self.feasibility_estimator

    def _score(self, q, candidates):
        from nodefield.pipeline import NodeField
        return NodeField._score(self, q, candidates)

    @staticmethod
    def _validate_candidate(candidate, proposal):
        from nodefield.pipeline import NodeField
        return NodeField._validate_candidate(candidate, proposal)

    @staticmethod
    def _accepted(candidates, candidate_filter):
        from nodefield.pipeline import NodeField
        return NodeField._accepted(candidates, candidate_filter)


_worker_repair = None


def _initialize_repair_worker(model, budget, refinement_budget, guidance, refinement_moves):
    global _worker_repair
    import torch
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    estimator = model.ensure_feasibility()
    _worker_repair = FeasibilityRepair(model, budget, estimator.predict if estimator is not None else None, 0,
        refinement_budget=refinement_budget, guidance=guidance, refinement_moves=refinement_moves)


def _recover_worker(condition, candidate, seed):
    if _worker_repair is None:
        raise RuntimeError("Repair worker was not initialized")
    return _worker_repair._recover(condition, candidate, seed)


def _refine_worker(condition, candidate, seed):
    if _worker_repair is None:
        raise RuntimeError("Repair worker was not initialized")
    return _worker_repair._refine(condition, candidate, seed)


class FeasibilityRepair:
    def __init__(self, model, budget, candidate_filter, seed, verbose=0, workers=1, refinement_budget=0, guidance=None, refinement_moves=None):
        self.model = model
        self.budget = budget
        self.refinement_budget = refinement_budget
        self.filter = candidate_filter
        self.guidance = guidance or FeasibilityGuidance()
        self.refinement_moves = refinement_moves
        estimator = getattr(model, "feasibility_estimator", None)
        self.use_support = estimator is not None and getattr(candidate_filter, "__self__", None) is estimator
        self.verbose = verbose
        self.workers = workers
        self._parallel = None
        self.rng = np.random.default_rng(seed)
        self.attempted = self.repaired = self.evaluations = self.edits = 0
        self.refinement_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.refinement_attempted = self.refined = self.refinement_evaluations = self.refinement_edits = 0
        if budget:
            if candidate_filter is None:
                raise ValueError("Feasibility repair requires use_feasibility=True")
            estimator = model.ensure_feasibility()
            if getattr(candidate_filter, "__self__", None) is not estimator:
                raise ValueError("Feasibility repair requires use_feasibility=True")
            if not callable(getattr(estimator, "node_violations", None)):
                raise ValueError("Feasibility repair requires node-local violation counts")
        if (budget or refinement_budget) and model.scorer is None:
            raise ValueError("Graph repair/refinement requires a condition scorer")

    @classmethod
    def resolve(cls, model, budget, candidate_filter, seed, verbose=0, workers=None, refinement_budget=None):
        if budget is None:
            budget = getattr(model.settings.generation, "feasibility_repair_budget", 0)
        if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
            raise ValueError("feasibility_repair_budget must be a nonnegative integer")
        if refinement_budget is None:
            refinement_budget = getattr(model.settings.generation, "conditioning_refinement_budget", 0)
        if isinstance(refinement_budget, bool) or not isinstance(refinement_budget, Integral) or refinement_budget < 0:
            raise ValueError("conditioning_refinement_budget must be a nonnegative integer")
        if workers is None:
            workers = min(4, getattr(getattr(model, "domain_adapter", None), "workers", 1))
        if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
            raise ValueError("repair_workers must be a positive integer")
        return cls(model, int(budget), candidate_filter, seed, verbose, int(workers), int(refinement_budget),
                   FeasibilityGuidance(mode=model.settings.generation.repair_guidance,
                                       edge_moves=model.settings.generation.repair_moves),
                   model.settings.generation.refinement_moves)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._parallel is not None:
            self._parallel.shutdown(wait=True)
            self._parallel = None

    def decode(self, proposal):
        """Let learned support diagnose raw structures before domain validation."""
        decoder = self.model.decoder
        raw = getattr(decoder, "decode_raw", None)
        candidate = raw(proposal) if self.budget and callable(raw) else decoder(proposal)
        return self.model._validate_candidate(candidate, proposal)

    def decode_many(self, proposals):
        """Decode large independent batches in ordered CPU worker processes.

        Neural proposals and validation stay in the caller. Small batches and
        user-supplied decoders remain serial; HiGHS is single-threaded inside
        each independent worker. No changes to request order or repair budget.
        """
        from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
        proposals = list(proposals)
        decoder = self.model.decoder
        workers = min(4, getattr(getattr(self.model, "domain_adapter", None), "workers", 1))
        if len(proposals) < 64 or workers < 2 or type(decoder) is not GenericTypedDecoder:
            return [self.decode(p) for p in proposals]
        from joblib import Parallel, delayed, parallel_config
        decode = decoder.decode_raw if self.budget else decoder
        with parallel_config(backend="loky", inner_max_num_threads=1):
            decoded = Parallel(n_jobs=workers)(delayed(decode)(p) for p in proposals)
        return [self.model._validate_candidate(c, p) for c,p in zip(decoded,proposals)]

    def keep(self, candidates):
        """Learned Boolean support is the only optional feasibility gate."""
        return self.model._accepted(candidates, self.filter)

    def _inventory_filter(self, candidate):
        model = self.model
        # Every local move preserves node identities, node labels and edge count.
        # A generic decoder can additionally require an exact edge-type histogram.
        preserve_edges = (getattr(model.decoder, "enforce_edge_inventory", False)
                          and getattr(candidate.proposal, "edge_inventory", None) is not None)
        edge_counts = Counter(d.get("label") for _, _, d in candidate.graph.edges(data=True))
        def inventory_filter(graphs):
            return np.asarray([
                not preserve_edges or Counter(d.get("label") for _, _, d in g.edges(data=True)) == edge_counts
                for g in graphs
            ], dtype=bool)

        return inventory_filter

    def _recover(self, condition, candidate, seed):
        """One independent bounded repair; return candidate and measured work."""
        model = self.model
        initial, final, accepted, _, scored, attempts = guided_graph_search(
            model, condition, [candidate], guidance=self.guidance,
            budget=self.budget, seed=seed,
            fidelity=lambda candidates: model._score(condition, candidates),
            candidate_filter=self._inventory_filter(candidate), stop_on_feasible=True,
        )
        if not accepted or not self.keep([final.candidate])[0]:
            return None, scored, attempts
        return replace(final.candidate, diagnostics={
            **final.candidate.diagnostics,
            "feasibility_repaired": True,
            "initial_violations": initial.violations,
            "repair_evaluations": scored,
            "repair_edit_attempts": attempts,
        }), scored, attempts

    def _refine(self, condition, candidate, seed):
        """Explore feasible edits and retain only a strict fidelity improvement."""
        model = self.model
        inventory = self._inventory_filter(candidate)
        def gate(graphs):
            passed = inventory(graphs)
            if self.filter is not None and not self.use_support:
                passed &= self.filter(graphs)
            return passed
        initial, final, accepted, _, scored, attempts = guided_graph_search(
            model, condition, [candidate],
            guidance=FeasibilityGuidance(mode="gate", max_fidelity_degradation=0., edge_moves=self.refinement_moves),
            budget=self.refinement_budget, seed=seed,
            fidelity=lambda candidates: model._score(condition, candidates),
            candidate_filter=gate, improve_only=True, use_feasibility=self.use_support,
        )
        fixed = None
        if accepted and final.fidelity < initial.fidelity and self.keep([final.candidate])[0]:
            fixed = final.candidate
        return fixed, scored, attempts

    def refine_selected(self, condition, candidates, *, deduplicator=None, previous=()):
        """Refine only selected outputs; retain originals on failure or collision."""
        candidates = list(candidates)
        if not self.refinement_budget or not candidates:
            return candidates
        from tqdm.auto import tqdm
        workers = self.workers if self._parallel_supported() else 1
        with tqdm(total=len(candidates), desc="Refine conditioning", unit="graph",
                  position=1, leave=False, disable=not self.verbose) as progress:
            for offset in range(0, len(candidates), workers):
                wave = candidates[offset:offset+workers]
                seeds = [int(self.refinement_rng.integers(2**31)) for _ in wave]
                if len(wave) > 1:
                    pool = self._worker_pool()
                    futures = [pool.submit(_refine_worker, condition, c, seed)
                               for c, seed in zip(wave, seeds)]
                    outcomes = [f.result() for f in futures]
                else:
                    outcomes = [self._refine(condition, c, seed) for c, seed in zip(wave, seeds)]
                for i, (fixed, scored, attempts) in enumerate(outcomes, offset):
                    self.refinement_attempted += 1
                    self.refinement_evaluations += scored
                    self.refinement_edits += attempts
                    original = candidates[i]
                    if fixed is not None and self.keep([fixed])[0]:
                        # Check strict improvement in the parent, including CPU-worker results.
                        before, after = self.model._score(condition, [original, fixed])
                        if after < before:
                            if deduplicator is not None:
                                others = [*previous, *candidates[:i], *candidates[i+1:]]
                                deduplicator.fit([c.graph for c in others])
                                if not deduplicator.filter([fixed.graph]):
                                    progress.update(1)
                                    continue
                            candidates[i] = replace(fixed, diagnostics={
                                **fixed.diagnostics, "conditioning_refined": True,
                                "conditioning_before": float(before), "conditioning_after": float(after),
                                "refinement_evaluations": scored, "refinement_edit_attempts": attempts,
                            })
                            self.refined += 1
                    progress.update(1)
        return candidates

    def _record(self, result, *, condition=None, original=None):
        fixed, scored, attempts = result
        self.attempted += 1
        self.evaluations += scored
        self.edits += attempts
        if fixed is None:
            return None
        if original is not None:
            # CPU reverse-map evaluation can differ slightly from the accelerator.
            # Recheck the same hard gate and fidelity ceiling in the parent.
            scores = self.model._score(condition, [original, fixed])
            if not self.keep([fixed])[0] or scores[1] > scores[0] + self.guidance.max_fidelity_degradation:
                return None
        self.repaired += 1
        return fixed

    def recover(self, condition, candidate):
        """Return a verified repair or None; each search has a separate edit cap."""
        return self._record(self._recover(condition, candidate, int(self.rng.integers(2**31))))

    def _parallel_supported(self):
        from nodefield.graph_adapter import GraphAdapter
        from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
        from nodefield.reconstruction.pipeline_feedback import ReembeddingScorer
        scorer = self.model.scorer
        return (self.workers > 1 and (self.filter is None or self.use_support)
                and type(self.model.decoder) is GenericTypedDecoder
                and type(self.model.domain_adapter) is GraphAdapter
                and type(scorer) is ReembeddingScorer
                and all(callback is None or getattr(callback, "__self__", None) is self.model.domain_adapter
                        for callback in (scorer.descriptor, scorer.embeddings, getattr(scorer, "graph_prediction", None))))

    def _worker_pool(self):
        from joblib.externals.loky import ProcessPoolExecutor
        if self._parallel is None:
            # Dedicated pool: decoder/feature joblib calls must not replace it.
            self._parallel = ProcessPoolExecutor(max_workers=self.workers,
                initializer=_initialize_repair_worker,
                initargs=(_RepairModel(self.model, self.use_support), self.budget, self.refinement_budget, self.guidance, self.refinement_moves))
        return self._parallel

    def _recover_wave(self, condition, candidates):
        """Ordered independent repairs; measure every launched search."""
        if len(candidates) < 2 or not self._parallel_supported():
            return [self.recover(condition, c) for c in candidates]
        pool = self._worker_pool()
        seeds = [int(self.rng.integers(2**31)) for _ in candidates]
        futures = [pool.submit(_recover_worker, condition, c, seed)
                   for c, seed in zip(candidates, seeds)]
        return [self._record(f.result(), condition=condition, original=c)
                for f,c in zip(futures,candidates)]

    def select(self, condition, pool, keep, *, limit):
        accepted = [c for c, passed in zip(pool, keep) if passed]
        if self.budget and len(accepted) < limit:
            from tqdm.auto import tqdm
            rejected = [c for c, passed in zip(pool, keep) if not passed]
            with tqdm(total=len(rejected), desc="Repair infeasible graphs", unit="graph",
                      position=1, leave=False, disable=not self.verbose) as progress:
                offset = 0
                workers = self.workers if self._parallel_supported() else 1
                while offset < len(rejected) and len(accepted) < limit:
                    # Full waves avoid serializing the difficult final sample.
                    # Stop on the same ordered prefix as serial sampling; all
                    # launched work is counted, including at most workers-1
                    # extra searches in the final wave.
                    width = min(workers, len(rejected)-offset)
                    wave = rejected[offset:offset+width]
                    state = deepcopy(self.rng.bit_generator.state)
                    repaired = self._recover_wave(condition, wave)
                    used = 0
                    for used, fixed in enumerate(repaired, 1):
                        if fixed is not None:
                            accepted.append(fixed)
                            if len(accepted) == limit:
                                break
                    if used < width:
                        # Speculative successes were not admitted. Retain the
                        # serial RNG stream for the next batch, but its actual
                        # measured repair work remains in the counters.
                        self.repaired -= sum(c is not None for c in repaired[used:])
                        self.rng.bit_generator.state = state
                        self.rng.integers(2**31, size=used)
                    offset += width
                    progress.update(width)
                    if self.verbose:
                        progress.set_postfix(repaired=self.repaired, scored=self.evaluations)
        return accepted

    @property
    def counts(self):
        return (self.attempted, self.repaired, self.evaluations, self.edits,
                self.refinement_attempted, self.refined, self.refinement_evaluations, self.refinement_edits)
