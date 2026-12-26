"""Optional inference-time repair of rejected decoded graphs.

Reuse the measured local search policy; never weaken the Boolean feasibility
gate or let a repair violate the decoder's hard typed inventory.
"""
from collections import Counter
from dataclasses import replace
from numbers import Integral

import numpy as np

from nodefield.training.feasibility_exploration import FeasibilityGuidance, guided_graph_search


class FeasibilityRepair:
    def __init__(self, model, budget, candidate_filter, seed, verbose=0):
        self.model = model
        self.budget = budget
        self.filter = candidate_filter
        self.verbose = verbose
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
    def resolve(cls, model, budget, candidate_filter, seed, verbose=0):
        if budget is None:
            budget = getattr(model.settings.generation, "feasibility_repair_budget", 0)
        if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
            raise ValueError("feasibility_repair_budget must be a nonnegative integer")
        return cls(model, int(budget), candidate_filter, seed, verbose)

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

    def recover(self, condition, candidate):
        """Return a verified repair or None; each search has a separate edit cap."""
        self.attempted += 1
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
            budget=self.budget, seed=int(self.rng.integers(2**31)),
            fidelity=lambda candidates: model._score(condition, candidates),
            candidate_filter=inventory_filter, stop_on_feasible=True,
        )
        self.evaluations += scored
        self.edits += attempts
        if not accepted or not self.keep([final.candidate])[0]:
            return None
        self.repaired += 1
        return replace(final.candidate, diagnostics={
            **final.candidate.diagnostics,
            "feasibility_repaired": True,
            "initial_violations": initial.violations,
            "repair_evaluations": scored,
            "repair_edit_attempts": attempts,
        })

    def select(self, condition, pool, keep, *, limit):
        accepted = [c for c, passed in zip(pool, keep) if passed]
        if self.budget and len(accepted) < limit:
            from tqdm.auto import tqdm
            rejected = [c for c, passed in zip(pool, keep) if not passed]
            with tqdm(rejected, desc="Repair infeasible graphs", unit="graph",
                      position=1, leave=False, disable=not self.verbose) as progress:
                for candidate in progress:
                    fixed = self.recover(condition, candidate)
                    if self.verbose:
                        progress.set_postfix(repaired=self.repaired, scored=self.evaluations)
                    if fixed is not None:
                        accepted.append(fixed)
                        if len(accepted) >= limit:
                            break
        return accepted

    @property
    def counts(self):
        return self.attempted, self.repaired, self.evaluations, self.edits
