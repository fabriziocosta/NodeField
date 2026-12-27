"""Optional inference-time repair of rejected decoded graphs.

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
    def __init__(self, model):
        self.decoder = model.decoder
        self.domain_adapter = None
        self.feasibility_estimator = model.ensure_feasibility()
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


def _initialize_repair_worker(model, budget):
    global _worker_repair
    import torch
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    _worker_repair = FeasibilityRepair(model, budget, model.ensure_feasibility().predict, 0)


def _recover_worker(condition, candidate, seed):
    if _worker_repair is None:
        raise RuntimeError("Repair worker was not initialized")
    return _worker_repair._recover(condition, candidate, seed)


class FeasibilityRepair:
    def __init__(self, model, budget, candidate_filter, seed, verbose=0, workers=1):
        self.model = model
        self.budget = budget
        self.filter = candidate_filter
        self.verbose = verbose
        self.workers = workers
        self._parallel = None
        self.rng = np.random.default_rng(seed)
        self.attempted = self.repaired = self.evaluations = self.edits = 0
        if budget:
            if candidate_filter is None:
                raise ValueError("Feasibility repair requires use_feasibility=True")
            estimator = model.ensure_feasibility()
            if getattr(candidate_filter, "__self__", None) is not estimator:
                raise ValueError("Feasibility repair requires use_feasibility=True")
            if not callable(getattr(estimator, "node_violations", None)):
                raise ValueError("Feasibility repair requires node-local violation counts")
            if model.scorer is None:
                raise ValueError("Feasibility repair requires a condition scorer")

    @classmethod
    def resolve(cls, model, budget, candidate_filter, seed, verbose=0, workers=None):
        if budget is None:
            budget = getattr(model.settings.generation, "feasibility_repair_budget", 0)
        if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
            raise ValueError("feasibility_repair_budget must be a nonnegative integer")
        if workers is None:
            workers = min(4, getattr(getattr(model, "domain_adapter", None), "workers", 1))
        if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
            raise ValueError("repair_workers must be a positive integer")
        return cls(model, int(budget), candidate_filter, seed, verbose, int(workers))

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

    def _recover(self, condition, candidate, seed):
        """One independent bounded repair; return candidate and measured work."""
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

        initial, final, accepted, _, scored, attempts = guided_graph_search(
            model, condition, [candidate], guidance=FeasibilityGuidance(),
            budget=self.budget, seed=seed,
            fidelity=lambda candidates: model._score(condition, candidates),
            candidate_filter=inventory_filter, stop_on_feasible=True,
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
            if not self.keep([fixed])[0] or scores[1] > scores[0] + FeasibilityGuidance().max_fidelity_degradation:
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
        return (self.workers > 1 and type(self.model.decoder) is GenericTypedDecoder
                and type(self.model.domain_adapter) is GraphAdapter
                and type(scorer) is ReembeddingScorer
                and all(callback is None or getattr(callback, "__self__", None) is self.model.domain_adapter
                        for callback in (scorer.descriptor, scorer.embeddings, getattr(scorer, "graph_prediction", None))))

    def _recover_wave(self, condition, candidates):
        """Ordered independent repairs; measure every launched search."""
        if len(candidates) < 2 or not self._parallel_supported():
            return [self.recover(condition, c) for c in candidates]
        from joblib.externals.loky import ProcessPoolExecutor
        if self._parallel is None:
            # Dedicated pool: decoder/feature joblib calls must not replace it.
            self._parallel = ProcessPoolExecutor(max_workers=self.workers,
                initializer=_initialize_repair_worker, initargs=(_RepairModel(self.model), self.budget))
        seeds = [int(self.rng.integers(2**31)) for _ in candidates]
        futures = [self._parallel.submit(_recover_worker, condition, c, seed)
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
        return self.attempted, self.repaired, self.evaluations, self.edits
