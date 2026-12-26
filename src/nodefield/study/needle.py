"""Held-out molecular needle benchmark; optimization itself lives in NodeField."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from nodefield.domains.molecular.features import typed_graph


@dataclass(frozen=True)
class NeedleSettings:
    k: int = 20
    m: int = 5
    distance: str = "cosine"
    seed: int = 914

    def __post_init__(self):
        if not 0 < self.m < self.k:
            raise ValueError("Require 0 < m < k")
        if self.distance not in ("cosine", "relative_l2"):
            raise ValueError("Choose cosine or relative_l2 oracle distance")


class DescriptorOracle:
    """A simulated scalar-distance oracle; callers cannot request the target vector."""

    def __init__(self, target, distance="cosine"):
        self._target = np.asarray(target, dtype=np.float64).copy()
        self._norm = float(np.linalg.norm(self._target))
        if self._target.ndim != 1 or not self._norm or not np.isfinite(self._target).all():
            raise ValueError("Expected a finite nonzero target descriptor")
        if distance not in ("cosine", "relative_l2"):
            raise ValueError("Unknown oracle distance")
        self.distance = distance

    def __call__(self, descriptors):
        x = np.atleast_2d(np.asarray(descriptors, dtype=np.float64))
        if x.shape[1] != len(self._target) or not np.isfinite(x).all():
            raise ValueError("Oracle descriptors must match the target")
        if self.distance == "relative_l2":
            return np.linalg.norm(x-self._target, axis=1)/self._norm
        norms = np.linalg.norm(x, axis=1)
        if np.any(norms == 0):
            raise ValueError("Cosine distance requires nonzero descriptors")
        return np.clip(1 - np.einsum("ij,j->i",x,self._target)/(norms*self._norm), 0., 2.)


@dataclass(frozen=True)
class ScoredMolecule:
    smiles: str
    descriptor: np.ndarray
    distance: float
    graph: object
    round: int = 0


@dataclass(frozen=True)
class NeedleProblem:
    target_smiles: str
    removed: tuple[ScoredMolecule, ...]
    available: tuple[ScoredMolecule, ...]
    oracle: DescriptorOracle
    pool_count: int
    target_index: int


def prepare_needle(study, pool, settings: NeedleSettings, *, target_index=None, descriptors=None):
    """Pick a held-out needle; hide its closest m distinct non-self neighbors.

    The pool must contain only eligible held-out molecules. The oracle ranks
    this pool once to construct the benchmark; those costs are not counted as
    adaptive search queries. Removed molecules and their scores are held back.
    """
    # Cases from heldout_molecules already carry canonical non-isomeric SMILES.
    # Deduplicate the input anyway, preserving its original order.
    all_cases = list(pool)
    seen = set()
    original = []
    for i, case in enumerate(all_cases):
        if case.smiles not in seen:
            seen.add(case.smiles)
            original.append(i)
    cases = [all_cases[i] for i in original]
    if len(cases) < settings.k + 1:
        raise ValueError(f"Need at least {settings.k+1} distinct held-out molecules")
    if descriptors is None:
        q = study.conditions(cases)
    else:
        descriptors = np.asarray(descriptors)
        if descriptors.ndim != 2 or len(descriptors) != len(all_cases):
            raise ValueError("Precomputed descriptors must align with the held-out pool")
        q = descriptors[original]
    if target_index is None:
        target_index = int(np.random.default_rng(settings.seed).integers(len(cases)))
    if not 0 <= target_index < len(cases):
        raise ValueError("Target index outside distinct held-out pool")
    oracle = DescriptorOracle(q[target_index], settings.distance)
    d = oracle(q)
    order = sorted((i for i in range(len(cases)) if i != target_index), key=lambda i: (d[i], i))
    neighbors = tuple(ScoredMolecule(cases[i].smiles, q[i].copy(), float(d[i]),
                    typed_graph(cases[i].atoms, cases[i].adjacency)) for i in order[:settings.k])
    return NeedleProblem(cases[target_index].smiles, neighbors[:settings.m],
                         neighbors[settings.m:], oracle, len(cases), int(target_index))
