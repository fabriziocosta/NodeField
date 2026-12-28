"""Train-only AbstractGraph component augmentation with measured conditions.

The external assembler supplies structurally compatible alternatives. It is
not a condition oracle: accepted graphs are measured anew, never assigned
the condition of their scaffold or any donor.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
import warnings

import networkx as nx
import numpy as np

from nodefield.optimization.spaces import IsomorphicGraphDeduplicator, connected_simple


@dataclass(frozen=True)
class GraphAugmentationSettings:
    """Factor counts *additional* novel accepted graphs per real example."""

    augmentation_factor: float = 0.
    max_attempts_per_candidate: int = 16
    max_total_attempts: int | None = None
    batch_size: int = 64
    max_backtracks: int = 200
    nbits: int = 14
    base_cut_radius: int = 1
    interpretation_cut_radius: int = 1
    min_nodes: int = 1
    max_nodes: int | None = None
    workers: int = 1
    seed: int = 914

    def __post_init__(self):
        f = self.augmentation_factor
        if isinstance(f, bool) or not isinstance(f, Real) or not isfinite(f) or f < 0:
            raise ValueError("augmentation_factor must be finite and nonnegative")
        for name in ("max_attempts_per_candidate", "batch_size", "max_backtracks",
                     "nbits", "min_nodes", "workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.nbits < 2:
            raise ValueError("nbits must be at least 2")
        for name in ("base_cut_radius", "interpretation_cut_radius"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("max_nodes", "max_total_attempts"):
            value = getattr(self, name)
            minimum = self.min_nodes if name == "max_nodes" else 1
            if value is not None and (isinstance(value, bool) or not isinstance(value, Integral)
                                      or value < minimum):
                raise ValueError(f"{name} must be at least {minimum}")


@dataclass
class GraphAugmentationResult:
    """Only additional graphs; the caller retains all real training examples."""

    graphs: list[nx.Graph]
    conditions: np.ndarray
    real_count: int
    requested: int
    attempt_budget: int
    attempts_reserved: int
    generated: int
    rejected_structure: int
    rejected_duplicate: int
    rejected_support: int
    rejected_partition: int

    @property
    def accepted(self):
        return len(self.graphs)

    @property
    def achieved_factor(self):
        return self.accepted / max(1, self.real_count)


def augment_graphs(
    real_graphs,
    *,
    decomposition_function,
    condition_provider,
    feasibility_estimator,
    settings: GraphAugmentationSettings,
    partition_accepts=None,
    generator_factory=None,
    verbose=0,
) -> GraphAugmentationResult:
    """Fit the assembler on real graphs and produce observed graph/condition pairs.

    `condition_provider` must already be fitted on training-only data and
    expose an observed transform (not a learned inverse prediction).
    `feasibility_estimator` must be fitted on real graphs only. The caller
    supplies any train-partition predicate; it must not use test examples.
    The budget is reserved against the generator's hard attempt cap, so the
    actual attempt count may be smaller. Original graphs are not mutated.
    """
    real = list(real_graphs)
    requested = int(len(real) * settings.augmentation_factor)
    budget = (settings.max_total_attempts if settings.max_total_attempts is not None
              else requested * settings.max_attempts_per_candidate)
    if not requested:
        return GraphAugmentationResult([], np.empty((0, 0), np.float32), len(real),
                                       requested, budget, 0, 0, 0, 0, 0, 0)
    if not getattr(condition_provider, "observed", False):
        raise ValueError("Augmentation requires a real graph-to-condition measurement")
    if feasibility_estimator is None:
        raise ValueError("Supply a feasibility estimator fitted on original real graphs")
    if generator_factory is None:
        from abstractgraph_generative.conditional import ConditionalAutoregressiveGenerator
        generator_factory = ConditionalAutoregressiveGenerator
    assembler = generator_factory(
        decomposition_function=decomposition_function, nbits=settings.nbits,
        base_cut_radius=settings.base_cut_radius,
        interpretation_cut_radius=settings.interpretation_cut_radius,
        n_jobs=settings.workers,
    )
    assembler.fit([g.copy() for g in real])
    unique = IsomorphicGraphDeduplicator().fit(real)
    accepted = []
    condition_rows = []
    reserved = generated = bad_structure = duplicate = unsupported = wrong_partition = 0
    max_nodes = settings.max_nodes if settings.max_nodes is not None else max(map(len, real))
    rng = np.random.default_rng(settings.seed)
    from tqdm.auto import tqdm

    with tqdm(total=requested, desc="Augment observed training graphs",
              unit="graph", disable=not verbose) as bar:
        while len(accepted) < requested and reserved < budget:
            count = min(settings.batch_size, requested - len(accepted))
            chunk_budget = min(budget-reserved, count*settings.max_attempts_per_candidate)
            if not chunk_budget:
                break
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"(?s).*generate requested n_samples=.*", category=RuntimeWarning)
                candidates = list(assembler.generate(
                    n_samples=count, random_state=int(rng.integers(0, 2**31)),
                    max_backtracks=settings.max_backtracks,
                    max_attempts_per_sample=settings.max_attempts_per_candidate,
                    max_total_attempts=chunk_budget,
                ))
            reserved += chunk_budget
            generated += len(candidates)
            valid = [g for g in candidates if connected_simple(g, settings.min_nodes, max_nodes)]
            bad_structure += len(candidates) - len(valid)
            novel = unique.filter(valid)
            duplicate += len(valid) - len(novel)
            if novel:
                mask = np.asarray(feasibility_estimator.predict(novel), dtype=bool)
                if mask.shape != (len(novel),):
                    raise ValueError("Feasibility estimator must return one Boolean per graph")
                supported = [g for g, ok in zip(novel, mask) if ok]
                unsupported += len(novel) - len(supported)
            else:
                supported = []
            within = supported if partition_accepts is None else [
                g for g in supported if partition_accepts(g)]
            wrong_partition += len(supported) - len(within)
            within = within[:requested-len(accepted)]
            if within:
                q = np.asarray(condition_provider.transform(within), dtype=np.float32)
                if q.ndim != 2 or q.shape[0] != len(within) or not np.isfinite(q).all():
                    raise ValueError("Observed conditions must be finite vectors, one per accepted graph")
                condition_rows.append(q)
                accepted.extend(within)
                bar.update(len(within))
            bar.set_postfix(generated=generated, reserved=reserved, budget=budget)
    return GraphAugmentationResult(
        accepted, np.concatenate(condition_rows) if condition_rows else np.empty((0, 0), np.float32),
        len(real), requested, budget, reserved, generated, bad_structure, duplicate, unsupported,
        wrong_partition,
    )
