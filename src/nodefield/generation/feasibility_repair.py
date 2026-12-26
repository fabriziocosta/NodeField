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
        self.attempted = self.repaired = self.evaluations = self.edits = self.raw_domain_invalid = 0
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

    def keep(self, candidates, *, count_initial=True):
        """Independent Boolean support and final-domain validation are both mandatory."""
        accepted = self.model._accepted(candidates, self.filter)
        validator = getattr(self.model.decoder, "valid_graph", None)
        if self.budget and callable(validator):
            domain_valid = np.asarray([validator(c.graph) for c in candidates], dtype=bool)
            if count_initial:
                self.raw_domain_invalid += int((~domain_valid).sum())
            accepted &= domain_valid
        return accepted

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

        # For a generic decoder, retain invalid *intermediate* typed graphs.
        # The ordinary molecular optimization space checks chemistry at every move,
        # which would prevent repair of an invalid starting graph. The final
        # predicate below is independent of learned structural support.
        validator = getattr(model.decoder, "valid_graph", None)
        search_space = final_filter = None
        if callable(validator) and getattr(model.decoder, "graph_validator", None) is not None:
            from nodefield.optimization.spaces import LabelledGraphSpace
            from nodefield.optimization.types import OptimizationSettings
            n = candidate.proposal.node_count
            search_space = LabelledGraphSpace(model, [candidate.graph],
                OptimizationSettings(strategy="local", variable_nodes=False, variable_edges=False,
                                     min_nodes=n, max_nodes=n),
                node_labels=getattr(model.decoder, "node_labels", None),
                edge_labels=getattr(model.decoder, "edge_labels", None))
            final_filter = lambda graphs: np.asarray([validator(g) for g in graphs], dtype=bool)

        initial, final, accepted, _, scored, attempts = guided_graph_search(
            model, condition, [candidate], guidance=FeasibilityGuidance(),
            budget=self.budget, seed=int(self.rng.integers(2**31)),
            fidelity=lambda candidates: model._score(condition, candidates),
            candidate_filter=inventory_filter, stop_on_feasible=True,
            search_space=search_space, final_filter=final_filter,
        )
        self.evaluations += scored
        self.edits += attempts
        if not accepted or not self.keep([final.candidate], count_initial=False)[0]:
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
        return self.attempted, self.repaired, self.evaluations, self.edits, self.raw_domain_invalid
