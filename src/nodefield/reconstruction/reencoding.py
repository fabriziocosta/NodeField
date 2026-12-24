"""Bounded discrete graph reconstruction by re-encoding candidate graphs.

The search, score, move generator, and constraints are independent.  A state is
a symmetric integer matrix: zero is absent; positive integers are edge types.
There is no assumption about the encoder except that its output rows follow
matrix node order. Optional node reassignment additionally requires an
equivariant node encoder and invariant graph encoder within the allowed groups.

This module has no dependency on a learned decoder, chemistry toolkit or
PyTorch; the caller supplies any domain-specific encoding and validity check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import islice
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

if TYPE_CHECKING:
    from nodefield.reconstruction.reencoding_cache import EncoderCacheInfo


Matrix = np.ndarray
Encoder = Callable[[np.ndarray], np.ndarray]
Validity = Callable[[Matrix], bool]


@dataclass(frozen=True)
class ScoredState:
    """One scored matrix, with optional per-node errors for proposal prioritization."""

    adjacency: Matrix
    loss: float
    node_errors: np.ndarray
    components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectiveEvaluation:
    """A matrix's score and optional symmetry-aligned alternative from the same encoding."""

    original: ScoredState
    aligned: ScoredState | None = None


class SearchObjective(Protocol):
    """Implement this protocol for alternative or domain-specific search objectives."""

    def evaluate(self, matrices: np.ndarray) -> Sequence[ObjectiveEvaluation]: ...


def _finite_weight(name, value):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return float(value)


def _dimension_weights(weights, dim, name):
    if weights is None:
        return np.full(dim, 1.0 / dim)
    weights = np.array(weights, dtype=float, copy=True)
    if (
        weights.shape != (dim,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not weights.any()
    ):
        raise ValueError(f"{name} must be nonnegative, finite and nonzero, with {dim} values.")
    # Divide by maximum first to avoid overflow in normalization.
    weights /= weights.max()
    return weights / weights.sum()


def _matrix(adjacency, *, name="Adjacency"):
    a = np.asarray(adjacency)
    if (
        a.ndim != 2
        or a.shape[0] < 1
        or a.shape[0] != a.shape[1]
        or a.dtype.kind not in "biuf"
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a >= np.iinfo(np.int64).max).any()
        or not np.array_equal(a, a.T)
        or np.diag(a).any()
        or not np.equal(a, np.floor(a)).all()
    ):
        raise ValueError(f"{name} must be a simple symmetric matrix of integer edge types.")
    return a.astype(np.int64, copy=True)


def _readonly(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _group_indices(groups, size):
    if groups is None:
        return (np.arange(size),)
    if len(groups) != size:
        raise ValueError("reassignment_groups must contain one group ID per node.")
    result = {}
    for index, group in enumerate(groups):
        try:
            result.setdefault(group, []).append(index)
        except TypeError as exc:
            raise ValueError("Reassignment group IDs must be hashable.") from exc
    return tuple(np.asarray(indices) for indices in result.values())


class EmbeddingObjective:
    """Feature consistency plus independently normalized optional condition and prior losses.

    Each feature term is a weighted mean of squared differences in the caller's
    numerical coordinate system, with feature weights normalized to sum to one.
    Pair priors are Bernoulli negative log likelihoods on all unordered pairs;
    degree priors are categorical negative log likelihoods over nodes.
    Missing priors contribute zero, even if a nonzero weight was supplied.

    If condition_target is supplied, encode_conditions must return (B,C), or
    encode_adjacencies may itself return (node_embeddings, graph_conditions)
    when encode_conditions is None. The latter avoids duplicate graph building.
    The node encoder must always return (B,N,D). The caller owns any fitted
    scalers and must use the same representation for target and candidate graphs.

    Optional Hungarian assignment is independently solved within permitted node
    groups. It minimizes node-embedding mismatch, not the full prior objective.
    The search compares assigned and unassigned states under the complete loss,
    then checks constraints on the reassigned matrix before it may be accepted.
    """

    def __init__(
        self,
        target_embeddings,
        encode_adjacencies: Encoder,
        *,
        condition_target=None,
        encode_conditions: Encoder | None = None,
        condition_weight=1.0,
        embedding_feature_weights=None,
        condition_feature_weights=None,
        edge_probabilities=None,
        edge_weight=0.0,
        degree_probabilities=None,
        degree_weight=0.0,
        allow_node_reassignment=False,
        reassignment_groups=None,
    ):
        target = np.array(target_embeddings, dtype=float, copy=True)
        if (
            target.ndim != 2
            or min(target.shape) < 1
            or not np.isfinite(target).all()
        ):
            raise ValueError("Target embeddings must be a nonempty finite N-by-D matrix.")
        self.target = _readonly(target)
        self.n, self.dim = target.shape
        self.encode_adjacencies = encode_adjacencies
        self.encode_conditions = encode_conditions
        self.condition_weight = _finite_weight("condition_weight", condition_weight)
        self.edge_weight = _finite_weight("edge_weight", edge_weight)
        self.degree_weight = _finite_weight("degree_weight", degree_weight)
        self.embedding_weights = _dimension_weights(
            embedding_feature_weights, self.dim, "embedding_feature_weights"
        )
        self.condition_target = None
        self.condition_weights = None
        if condition_target is not None:
            c = np.array(condition_target, dtype=float, copy=True)
            if c.ndim != 1 or not len(c) or not np.isfinite(c).all():
                raise ValueError("condition_target must be a nonempty finite vector.")
            self.condition_target = _readonly(c)
            self.condition_weights = _dimension_weights(
                condition_feature_weights, len(c), "condition_feature_weights"
            )
        elif encode_conditions is not None or condition_feature_weights is not None:
            raise ValueError("A condition encoder/weights require condition_target.")
        self.groups = _group_indices(reassignment_groups, self.n)
        self.allow_node_reassignment = bool(allow_node_reassignment)
        self.ii, self.jj = np.triu_indices(self.n, 1)
        self.edge_probability = None
        self._log_edge = self._log_nonedge = None
        if edge_probabilities is not None:
            p = np.asarray(edge_probabilities, dtype=float)
            if (
                p.shape != (self.n, self.n)
                or not np.isfinite(p).all()
                or ((p < 0) | (p > 1)).any()
            ):
                raise ValueError("Edge probabilities must be finite in [0, 1] and N-by-N.")
            p = np.clip((p + p.T) / 2, 1e-6, 1 - 1e-6)
            self.edge_probability = _readonly(p)
            self._log_edge = -np.log(p[self.ii, self.jj])
            self._log_nonedge = -np.log1p(-p[self.ii, self.jj])
        self._log_degree = None
        if degree_probabilities is not None:
            p = np.asarray(degree_probabilities, dtype=float)
            if (
                p.ndim != 2
                or p.shape[0] != self.n
                or p.shape[1] < 1
                or not np.isfinite(p).all()
                or (p < 0).any()
                or (p > 1).any()
                or (p.sum(axis=1) <= 0).any()
            ):
                raise ValueError(
                    "Degree probabilities must have N rows, nonempty degree classes, "
                    "and finite nonnegative mass in each row."
                )
            # A decoder may only predict the degree classes seen in training.
            # Missing higher degrees receive zero mass, not an indexing error.
            p = p / p.sum(axis=1, keepdims=True)
            if p.shape[1] < self.n:
                p = np.pad(p, ((0, 0), (0, self.n - p.shape[1])))
            self._log_degree = -np.log(np.clip(p, 1e-6, 1))

    def evaluate(self, matrices):
        b = np.asarray(matrices)
        if b.ndim != 3 or b.shape[1:] != (self.n, self.n):
            raise ValueError("Candidate matrices must be B-by-N-by-N.")
        out = self.encode_adjacencies(b)
        c = None
        if isinstance(out, tuple) and len(out) == 2:
            out, c = out
        x = np.asarray(out, dtype=float)
        if x.shape != (len(b), self.n, self.dim) or not np.isfinite(x).all():
            raise ValueError("Node encoder output must be finite and B-by-N-by-D.")
        conditional = np.zeros(len(b))
        if self.condition_target is not None:
            if self.encode_conditions is not None:
                c = self.encode_conditions(b)
            c = np.asarray(c, dtype=float)
            if (
                c.shape != (len(b), len(self.condition_target))
                or not np.isfinite(c).all()
            ):
                raise ValueError("Condition encoder output must be finite and B-by-C.")
            conditional = ((c - self.condition_target) ** 2) @ self.condition_weights

        def score(states, features, condition_losses):
            errors = ((features - self.target[None]) ** 2) @ self.embedding_weights
            embedding = errors.mean(axis=1)
            edge = np.zeros(len(states))
            degree = np.zeros(len(states))
            if self._log_edge is not None and len(self.ii):
                edge = np.where(
                    states[:, self.ii, self.jj] != 0,
                    self._log_edge,
                    self._log_nonedge,
                ).mean(axis=1)
            if self._log_degree is not None:
                degree = self._log_degree[
                    np.arange(self.n)[None, :], np.count_nonzero(states, axis=-1)
                ].mean(axis=1)
            total = (
                embedding
                + self.condition_weight * condition_losses
                + self.edge_weight * edge
                + self.degree_weight * degree
            )
            if not np.isfinite(total).all() or not np.isfinite(errors).all():
                raise ValueError("Embedding objective overflowed to a nonfinite value.")
            states = states.view()
            states.setflags(write=False)
            errors.setflags(write=False)
            return [
                ScoredState(
                    a,
                    float(total[i]),
                    errors[i],
                    {
                        "embedding_mse": float(embedding[i]),
                        "condition_mse": float(condition_losses[i]),
                        "edge_nll": float(edge[i]),
                        "degree_nll": float(degree[i]),
                    },
                )
                for i, a in enumerate(states)
            ]

        raw = score(b, x, conditional)
        if not self.allow_node_reassignment or all(len(g) == 1 for g in self.groups):
            return [ObjectiveEvaluation(s) for s in raw]
        from scipy.optimize import linear_sum_assignment

        permutations, indices = [], []
        # Pairwise distances via BLAS, with O(N^2) not O(N^2*D) memory.
        weighted_target = self.target * self.embedding_weights
        identity = np.arange(self.n)
        group_costs = [
            (
                group, (self.target[group] ** 2 @ self.embedding_weights)[None, :],
                weighted_target[group].T,
            )
            for group in self.groups if len(group) > 1
        ]
        for i, features in enumerate(x):
            perm = identity.copy()
            for group, target_norm, weighted in group_costs:
                f = features if len(group) == self.n else features[group]
                cost = (
                    (f**2 @ self.embedding_weights)[:, None]
                    + target_norm
                    - 2 * (f @ weighted)
                )
                row, col = linear_sum_assignment(cost)
                perm[group[col]] = group[row]
            if not np.array_equal(perm, identity):
                permutations.append(perm)
                indices.append(i)
        if not indices:
            return [ObjectiveEvaluation(s) for s in raw]
        assigned_b = np.stack([b[i, p[:, None], p] for i, p in zip(indices, permutations)])
        assigned_x = np.stack([x[i, p] for i, p in zip(indices, permutations)])
        aligned = dict(zip(indices, score(assigned_b, assigned_x, conditional[indices])))
        return [ObjectiveEvaluation(s, aligned.get(i)) for i, s in enumerate(raw)]


class FunctionalObjective:
    """Wrap a vectorized scalar loss, with optional vectorized node priorities.

    Both functions receive B-by-N-by-N matrices. loss returns length B;
    priorities returns (B,N), defaults to zero (uniform proposals).
    """

    def __init__(self, loss: Callable, priorities: Callable | None = None):
        self.loss = loss
        self.priorities = priorities

    def evaluate(self, matrices):
        b = np.asarray(matrices)
        loss = np.asarray(self.loss(b), dtype=float)
        priorities = (
            np.asarray(self.priorities(b), dtype=float)
            if self.priorities is not None
            else np.zeros(b.shape[:2])
        )
        if loss.shape != (len(b),) or priorities.shape != b.shape[:2]:
            raise ValueError("Custom objective must return B losses and B-by-N priorities.")
        return [
            ObjectiveEvaluation(ScoredState(a, float(l), q))
            for a, l, q in zip(b, loss, priorities)
        ]


def _connected(a, powers=None):
    n = len(a)
    if n <= 1:
        return True
    if n <= 64:
        if powers is None:
            powers = np.left_shift(np.uint64(1), np.arange(n, dtype=np.uint64))
        masks = (np.asarray(a != 0, dtype=np.uint64) @ powers).tolist()
        all_nodes = (1 << n) - 1
        seen = todo = 1
        while todo:
            bit = todo & -todo
            todo ^= bit
            new = int(masks[bit.bit_length() - 1]) & ~seen
            seen |= new
            if seen == all_nodes:
                return True
            todo |= new
        return False
    if n > 96:
        # Pack each dense adjacency row once in C, then traverse with
        # arbitrary-precision Python bitsets. Avoid N separate dense row
        # scans and temporary arrays on every large candidate.
        packed = np.packbits(a != 0, axis=1, bitorder="little")
        width = packed.shape[1]
        raw = packed.tobytes()
        masks = [int.from_bytes(raw[i:i + width], "little")
                 for i in range(0, len(raw), width)]
        all_nodes = (1 << n) - 1
        seen = todo = 1
        while todo:
            bit = todo & -todo
            todo ^= bit
            new = masks[bit.bit_length() - 1] & ~seen
            seen |= new
            if seen == all_nodes:
                return True
            todo |= new
        return False
    seen = np.zeros(n, dtype=bool)
    seen[0] = True
    todo = [0]
    while todo:
        new = np.flatnonzero((a[todo.pop()] != 0) & ~seen)
        seen[new] = True
        todo.extend(new.tolist())
    return bool(seen.all())


class GraphConstraints:
    """Hard constraints bound to an initial matrix.

    Edge count is preserved by default, along with the multiset of positive
    edge labels. To permit insertion/deletion, explicitly disable both
    preservation options and optionally set edge_count_bounds. Connectivity is optional. fixed_pairs fixes indicated
    matrix entries (e.g. atom bonds in a supplied scaffold); validity screens
    additional domain constraints. An invalid initial matrix is an error, not
    silently repaired. The callback receives a read-only matrix view and must
    be deterministic with respect to the matrix for duplicate caching to hold.
    """

    def __init__(
        self,
        adjacency,
        *,
        preserve_edge_labels=True,
        enforce_connectivity=True,
        validity: Validity | None = None,
        fixed_pairs=None,
        preserve_edge_count=True,
        edge_count_bounds=None,
    ):
        self.initial = _readonly(_matrix(adjacency))
        self.n = len(self.initial)
        self.ii, self.jj = np.triu_indices(self.n, 1)
        upper = self.initial[self.ii, self.jj]
        self.edge_count = int(np.count_nonzero(upper))
        self.label_values, self.label_counts = np.unique(upper, return_counts=True)
        self.positive_labels = self.label_values[self.label_values > 0]
        self._powers = (
            np.left_shift(np.uint64(1), np.arange(self.n, dtype=np.uint64))
            if self.n <= 64 else None
        )
        self.preserve_edge_labels = bool(preserve_edge_labels)
        self.preserve_edge_count = bool(preserve_edge_count)
        if not self.preserve_edge_count and self.preserve_edge_labels:
            raise ValueError("Variable edge count requires preserve_edge_labels=False.")
        if edge_count_bounds is None:
            self.edge_count_bounds = (0, len(self.ii))
        else:
            if (len(edge_count_bounds)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in edge_count_bounds)
                    or not 0<=edge_count_bounds[0]<=edge_count_bounds[1]<=len(self.ii)):
                raise ValueError("edge_count_bounds must be ordered integer limits within matrix capacity.")
            self.edge_count_bounds = tuple(edge_count_bounds)
        self.enforce_connectivity = bool(enforce_connectivity)
        self.validity = validity
        self.fixed_pairs = None
        if fixed_pairs is not None:
            fixed = np.asarray(fixed_pairs)
            if (
                fixed.shape != self.initial.shape
                or fixed.dtype != bool
                or not np.array_equal(fixed, fixed.T)
            ):
                raise ValueError("fixed_pairs must be a symmetric boolean N-by-N mask.")
            self.fixed_pairs = _readonly(fixed)
        reason = self.rejection_reason(self.initial)
        if reason:
            raise ValueError(f"Initial graph violates {reason} constraint.")

    def rejection_reason(self, matrix):
        """Return the violated constraint's name, or None for a valid matrix."""
        a = np.asarray(matrix)
        if (
            a.shape != self.initial.shape
            or a.dtype.kind not in "biuf"
            or not np.isfinite(a).all()
            or (a < 0).any()
            or (a >= np.iinfo(np.int64).max).any()
            or not np.array_equal(a, a.T)
            or np.diag(a).any()
            or (
                a.dtype.kind == "f"
                and not np.equal(a, np.floor(a)).all()
            )
        ):
            return "simple symmetric integer topology"
        return self._valid_topology_reason(a)

    def _valid_topology_reason(self, a):
        # Internal fast path: caller already verified matrix structure.
        upper = a[self.ii, self.jj]
        count = np.count_nonzero(upper)
        if (self.preserve_edge_count and count != self.edge_count) or not self.edge_count_bounds[0]<=count<=self.edge_count_bounds[1]:
            return "edge count"
        if self.preserve_edge_labels:
            # With one type, count preservation and a simple category check
            # suffice. The common binary graph need not sort every edge list.
            if len(self.positive_labels) == 1:
                if ((upper != 0) & (upper != self.positive_labels[0])).any():
                    return "edge label inventory"
            elif len(self.positive_labels) > 1:
                labels, counts = np.unique(upper, return_counts=True)
                if (
                    not np.array_equal(labels, self.label_values)
                    or not np.array_equal(counts, self.label_counts)
                ):
                    return "edge label inventory"
        return self._check_known_move(a)

    def _check_known_move(self, a):
        if self.enforce_connectivity and not _connected(a, self._powers):
            return "connected"
        return self._check_slots_and_domain(a)

    def _check_slots_and_domain(self, a):
        if self.fixed_pairs is not None and not np.array_equal(
            a[self.fixed_pairs], self.initial[self.fixed_pairs]
        ):
            return "fixed pairs"
        if self.validity is not None:
            view = a.view()
            view.setflags(write=False)
            if not bool(self.validity(view)):
                return "domain validity"
        return None


@dataclass(frozen=True)
class EdgeMove:
    """Remove undirected edges then insert (u,v,label) edges, in one atomic edit."""

    remove: tuple[tuple[int, int], ...] = ()
    insert: tuple[tuple[int, int, int], ...] = ()

    def apply(self, adjacency):
        a = np.array(adjacency, copy=True)
        for u, v in self.remove:
            if not (0 <= u < len(a) and 0 <= v < len(a) and u != v and a[u, v]):
                raise ValueError("Move removes a missing or invalid edge.")
            a[u, v] = a[v, u] = 0
        for u, v, label in self.insert:
            if not (
                0 <= u < len(a) and 0 <= v < len(a) and u != v
                and a[u, v] == 0
                and isinstance(label, (int, np.integer)) and 0 < label < np.iinfo(np.int64).max
            ):
                raise ValueError("Move inserts an existing or invalid edge.")
            a[u, v] = a[v, u] = label
        return a

    def _apply_known(self, adjacency):
        a = adjacency.copy()
        for u, v in self.remove:
            a[u, v] = a[v, u] = 0
        for u, v, label in self.insert:
            a[u, v] = a[v, u] = label
        return a


@dataclass(frozen=True)
class MoveContext:
    node_errors: np.ndarray
    rng: np.random.Generator
    limit: int
    edge_probability: np.ndarray | None = None


class MoveGenerator(Protocol):
    def __call__(
        self, adjacency: Matrix, context: MoveContext
    ) -> Iterable[EdgeMove | Matrix]: ...


def _sample_indices(rng, count, size):
    return (
        np.arange(count, dtype=np.int64)
        if count <= size
        else rng.choice(count, size=size, replace=False)
    )


def _upper_pairs(size, indices):
    rows = np.arange(size, dtype=np.int64)
    offsets = rows * (2 * size - rows - 1) // 2
    left = np.searchsorted(offsets, indices, side="right") - 1
    right = left + 1 + indices - offsets[left]
    return left, right


class _SparseMissingPairs:
    """Rank/select on the complement of sorted upper-triangle edge ranks.

    For sparse graphs, store O(N+E) rank metadata rather than two arrays of
    every absent pair. The dense adjacency is still the caller's state. The
    weighted sampler below has the same distribution as explicit nonedge
    weights (0.1 + error[u] + error[v]); it does not consume the same RNG draws.
    """

    def __init__(self, size, edge_i, edge_j):
        self.size = int(size)
        rows = np.arange(self.size, dtype=np.int64)
        self.offsets = rows * (2 * self.size - rows - 1) // 2
        self.edge_ranks = self.offsets[edge_i] + edge_j - edge_i - 1
        self.skip = self.edge_ranks - np.arange(len(self.edge_ranks), dtype=np.int64)
        self.count = self.size * (self.size - 1) // 2 - len(self.edge_ranks)

    def pairs(self, missing_indices):
        k = np.asarray(missing_indices, dtype=np.int64)
        ranks = k + np.searchsorted(self.skip, k, side="right")
        u = np.searchsorted(self.offsets, ranks, side="right") - 1
        v = u + 1 + ranks - self.offsets[u]
        return u, v

    def weighted_indices(self, adjacency, errors, rng, size):
        # Pick one endpoint with weight 0.05 + error, the other uniformly.
        # The resulting unordered pair has weight 0.1+error[u]+error[v].
        # Reject existing edges. This is exactly the desired conditional law.
        w = .05 + np.asarray(errors, dtype=float)
        p = w / w.sum()
        accepted = []
        remaining = int(size)
        for _ in range(8):
            if remaining == 0:
                break
            count = max(remaining * 2, 8)
            a = rng.choice(self.size, size=count, p=p)
            b = rng.integers(self.size - 1, size=count)
            b += b >= a
            take = adjacency[a, b] == 0
            u, v = np.minimum(a[take], b[take]), np.maximum(a[take], b[take])
            ranks = self.offsets[u] + v - u - 1
            indices = ranks - np.searchsorted(self.edge_ranks, ranks, side="left")
            accepted.extend(indices[:remaining].tolist())
            remaining = int(size) - len(accepted)
        if remaining:
            # Bounded rejection sampling keeps even hub-heavy dense cases safe.
            # The fallback is the same conditional distribution, not an approximation.
            u, v = self.pairs(np.arange(self.count, dtype=np.int64))
            weights = .1 + errors[u] + errors[v]
            accepted.extend(rng.choice(self.count, remaining, p=weights / weights.sum()).tolist())
        return np.asarray(accepted, dtype=np.int64)


class RewireMoves:
    """Mixed targeted/uniform edge relocation, two-edge swaps and label swaps.

    Only a bounded sample of move indices is considered on large graphs; no
    O(E*(N^2-E)) matrix collection is formed. A configurable fraction of moves
    is ordered uniformly, rather than just around high-error node embeddings.
    Relocations change degrees, two-edge swaps keep them, and type swaps retain
    topology. Optional relabeling is requested explicitly.

    On sparse graphs with at least 512 nodes, absent pairs are sampled using
    rank/select without explicit complement arrays. `sparse_missing_pairs`
    can force this above 96 nodes (True) or preserve the explicit path (False).
    Weighted sampling preserves the distribution, not the precise seeded trace.
    """

    def __init__(
        self,
        *,
        targeting=True,
        exploration_fraction=0.25,
        pool_multiplier=3,
        include_relocations=True,
        include_swaps=True,
        include_label_swaps=True,
        relabel_values=(),
        include_additions=False,
        include_deletions=False,
        sparse_missing_pairs=None,
    ):
        if not 0 <= exploration_fraction <= 1 or not math.isfinite(exploration_fraction):
            raise ValueError("exploration_fraction must be in [0,1].")
        if not isinstance(pool_multiplier, int) or pool_multiplier < 1:
            raise ValueError("pool_multiplier must be a positive integer.")
        if any(
            not isinstance(v, (int, np.integer)) or not 0 < v < np.iinfo(np.int64).max
            for v in relabel_values
        ):
            raise ValueError("Relabel values must be positive integer edge categories.")
        self.targeting = bool(targeting)
        self.exploration_fraction = float(exploration_fraction)
        self.pool_multiplier = pool_multiplier
        self.include_relocations = bool(include_relocations)
        self.include_swaps = bool(include_swaps)
        self.include_label_swaps = bool(include_label_swaps)
        self.relabel_values = tuple(dict.fromkeys(relabel_values))
        self.include_additions = bool(include_additions)
        self.include_deletions = bool(include_deletions)
        self.sparse_missing_pairs = None if sparse_missing_pairs is None else bool(sparse_missing_pairs)

    def __call__(self, adjacency, context):
        a = adjacency
        rng, limit = context.rng, context.limit
        sparse = None
        n = len(a)
        # The rank/select route saves memory at all large sizes, but the
        # measured latency crossover is about 512 nodes on the Mac. None
        # selects that conservative threshold; True enables it above 96.
        sparse_threshold = 512 if self.sparse_missing_pairs is None else 97
        if self.sparse_missing_pairs is not False and n >= sparse_threshold:
            # np.nonzero scans the existing dense state but allocates O(E)
            # coordinates, avoiding O(N²) temporary index arrays on sparse graphs.
            ei, ej = np.nonzero(a)
            upper = ei < ej
            ei, ej = ei[upper], ej[upper]
            if len(ei) <= n * (n - 1) // 8:
                sparse = _SparseMissingPairs(n, ei, ej)
                edges = list(zip(ei, ej))
                q = sparse.count
        if sparse is None:
            ii, jj = np.triu_indices(n, 1)
            present = a[ii, jj] != 0
            edges = list(zip(ii[present], jj[present]))
            # Keep the original explicit complement for small or dense graphs.
            if n > 96:
                missing_i, missing_j = ii[~present], jj[~present]
                missing = None
                q = len(missing_i)
            else:
                missing = list(zip(ii[~present], jj[~present]))
                q = len(missing)
        def missing_pair(pos):
            if sparse is not None:
                u, v = sparse.pairs(pos)
                return int(u), int(v)
            return (missing_i[pos], missing_j[pos]) if missing is None else missing[pos]
        m = len(edges)
        if not limit or (not m and not self.include_additions):
            return
        pool = max(16, limit * self.pool_multiplier)
        errors = np.asarray(context.node_errors, dtype=float)
        errors = errors / max(float(errors.max()), 1e-15)
        odds = None
        if context.edge_probability is not None:
            p = np.clip(context.edge_probability, 1e-6, 1 - 1e-6)
            odds = np.log(p / (1 - p))
            odds /= max(float(np.abs(odds).max()), 1e-15)

        error_list = errors.tolist()
        odds_list = None if odds is None else odds.tolist()

        def rank(moves):
            if not moves:
                return []
            order = rng.permutation(len(moves))
            if not self.targeting:
                return [moves[i] for i in order]
            # Random tie-breaking and interleaved uniform exploration.
            scores = []
            for move in moves:
                touched = {u for u, v in move.remove} | {v for u, v in move.remove}
                touched.update(u for u, v, _ in move.insert)
                touched.update(v for u, v, _ in move.insert)
                score = sum(error_list[u] for u in touched)
                if odds_list is not None:
                    score += 0.25 * (
                        sum(odds_list[u][v] for u, v, _ in move.insert)
                        - sum(odds_list[u][v] for u, v in move.remove)
                    )
                scores.append(score)
            targeted = order[np.argsort(-np.asarray(scores)[order], kind="stable")]
            def merged():
                used = set()
                priority = iter(targeted.tolist())
                uniform = iter(order.tolist())
                for k in range(len(moves)):
                    # Alternate streams according to requested exploration rate.
                    random_turn = math.floor((k + 1) * self.exploration_fraction) > math.floor(
                        k * self.exploration_fraction
                    )
                    stream = uniform if random_turn else priority
                    choice = next((i for i in stream if i not in used), None)
                    if choice is None:
                        stream = priority if random_turn else uniform
                        choice = next((i for i in stream if i not in used), None)
                    if choice is None:
                        break
                    used.add(choice)
                    yield moves[choice]
            return merged()

        families = []
        if self.include_relocations and m and q:
            ids = _sample_indices(rng, m * q, pool)
            # In large neighborhoods, add error-targeted samples before ranking.
            if self.targeting and m * q > pool and errors.any():
                ep = np.asarray([0.1 + errors[u] + errors[v] for u, v in edges])
                k = min(pool // 2, max(1, limit))
                edge_samples = rng.choice(m, k, p=ep / ep.sum())
                if sparse is not None:
                    absent_samples = sparse.weighted_indices(a, errors, rng, k)
                else:
                    qp = (
                        (0.1 + errors[missing_i]) + errors[missing_j]
                        if missing is None
                        else np.asarray([0.1 + errors[u] + errors[v] for u, v in missing])
                    )
                    absent_samples = rng.choice(q, k, p=qp / qp.sum())
                extra = edge_samples * q + absent_samples
                ids = np.unique(np.concatenate([ids, extra]))
            relocations = []
            for idx in ids:
                e = edges[int(idx) // q]
                pos = int(idx) % q
                u, v = missing_pair(pos)
                relocations.append(EdgeMove((e,), ((u, v, int(a[e])),)))
            families.append(rank(relocations))
        if m > 1 and (self.include_swaps or self.include_label_swaps):
            indices = _sample_indices(rng, m * (m - 1) // 2, pool)
            left, right = _upper_pairs(m, indices)
            swaps, label_swaps = [], []
            for i, j in zip(left, right):
                u, v = edges[i]
                w, z = edges[j]
                p, r = int(a[u, v]), int(a[w, z])
                removed = ((u, v), (w, z))
                if self.include_swaps and len({u, v, w, z}) == 4:
                    for (f, g) in (((u, w), (v, z)), ((u, z), (v, w))):
                        if a[f] == a[g] == 0:
                            swaps.append(EdgeMove(removed, ((*f, p), (*g, r))))
                            if p != r:
                                swaps.append(EdgeMove(removed, ((*f, r), (*g, p))))
                if self.include_label_swaps and p != r:
                    label_swaps.append(EdgeMove(removed, ((u, v, r), (w, z, p))))
            families.extend([rank(swaps), rank(label_swaps)])
        if self.relabel_values:
            relabel = []
            for idx in _sample_indices(rng, m * len(self.relabel_values), pool):
                u, v = edges[int(idx) // len(self.relabel_values)]
                label = self.relabel_values[int(idx) % len(self.relabel_values)]
                if a[u, v] != label:
                    relabel.append(EdgeMove(((u, v),), ((u, v, label),)))
            families.append(rank(relabel))
        if self.include_additions and q:
            labels=self.relabel_values or tuple(np.unique(a[a>0])) or (1,)
            additions=[]
            for idx in _sample_indices(rng,q*len(labels),pool):
                pos=int(idx)//len(labels);label=int(labels[int(idx)%len(labels)])
                u,v=missing_pair(pos)
                additions.append(EdgeMove((),((u,v,label),)))
            families.append(rank(additions))
        if self.include_deletions and m:
            families.append(rank([EdgeMove((edges[int(i)],),()) for i in _sample_indices(rng,m,pool)]))
        # Round-robin move categories; a large relocation family cannot starve
        # all degree-preserving or bond-type moves at a small budget.
        streams = [iter(family) for family in families if family]
        count = 0
        while streams and count < limit:
            active = []
            for stream in streams:
                move = next(stream, None)
                if move is not None:
                    yield move
                    count += 1
                    active.append(stream)
                    if count >= limit:
                        return
            streams = active


@dataclass(frozen=True)
class SearchConfig:
    max_evaluations: int = 1500
    max_iterations: int = 30
    beam_width: int = 2
    batch_size: int = 64
    neighbors_per_state: int = 64
    proposal_attempt_factor: int = 5
    seed: int = 0
    tolerance: float = 1e-12
    target_loss: float | None = None

    def __post_init__(self):
        for name in (
            "max_evaluations",
            "max_iterations",
            "beam_width",
            "batch_size",
            "neighbors_per_state",
            "proposal_attempt_factor",
            "seed",
        ):
            v = getattr(self, name)
            minimum = 0 if name in ("max_iterations", "seed") else 1
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        _finite_weight("tolerance", self.tolerance)
        if self.target_loss is not None and not math.isfinite(self.target_loss):
            raise ValueError("target_loss must be finite or None.")


@dataclass(frozen=True)
class ReencodingTrace:
    iteration: int
    evaluated: int
    best_loss: float
    beam_loss: float
    proposed: int
    duplicates: int
    rejected: int
    aligned: int


@dataclass(frozen=True)
class ReencodingStats:
    proposed: int
    duplicates: int
    rejected: int
    rejected_by_reason: Mapping[str, int]
    alignment_alternatives: int
    alignment_rejected: int
    encoder_batches: int
    iterations: int
    elapsed_seconds: float
    objective_seconds: float
    proposal_seconds: float
    stop_reason: str


@dataclass(frozen=True)
class ReencodingResult:
    adjacency: Matrix
    initial_loss: float
    final_loss: float
    evaluated: int
    accepted_moves: int
    initial_components: Mapping[str, float]
    final_components: Mapping[str, float]
    trace: tuple[ReencodingTrace, ...]
    stats: ReencodingStats
    encoder_cache_info: EncoderCacheInfo | None = None


class GraphReencoder:
    """Cache-aware beam search with separate candidate, constraint and score policies.

    The evaluation budget counts unique matrices passed to the objective; an
    optional equivariant assignment alternative is scored from the same encoding,
    not charged as a second encoder evaluation. It is separately reported and
    screened by the constraints. The immutable input score is recorded before
    alignment. The best visited valid state is returned, including the input
    as a candidate. Thus temporary uphill exploration cannot worsen the result.
    """

    def __init__(
        self,
        objective: SearchObjective,
        *,
        moves: MoveGenerator | None = None,
        config: SearchConfig | None = None,
    ):
        self.objective = objective
        self.moves = moves if moves is not None else RewireMoves()
        self.config = config if config is not None else SearchConfig()

    def search(
        self,
        adjacency,
        *,
        constraints: GraphConstraints | None = None,
    ) -> ReencodingResult:
        started = perf_counter()
        cfg = self.config
        a = _matrix(adjacency)
        constraints = constraints if constraints is not None else GraphConstraints(a)
        if not np.array_equal(a, constraints.initial):
            raise ValueError("Constraints must be bound to this initial matrix.")
        n = len(a)
        ii, jj = np.triu_indices(n, 1)
        known_constraints = type(constraints) is GraphConstraints
        known_objective = type(self.objective) is EmbeddingObjective
        known_moves = (type(self.moves) is RewireMoves
                       and not getattr(self.moves,"include_additions",False)
                       and not getattr(self.moves,"include_deletions",False))
        preserves_inventory = (
            known_moves
            and (not constraints.preserve_edge_labels or not self.moves.relabel_values)
        )

        def key(m):
            # Exact sparse key (count is fixed), no hash-collision equivalence.
            # Dense small graphs benefit from compact packed binary storage.
            upper = np.asarray(m[ii, jj], dtype=np.int64)
            # Before constraint screening, a custom move might violate the
            # binary inventory, so include the observed category in its key.
            if not len(upper) or upper.max() <= 1:
                return b"B" + np.packbits(upper).tobytes()
            pos = np.flatnonzero(upper)
            return b"T" + np.column_stack((pos, upper[pos])).astype(np.int64).tobytes()

        rng = np.random.default_rng(cfg.seed)
        visited = {key(a)}
        counts = dict(proposed=0, duplicates=0, rejected=0, aligned=0, aligned_rejected=0)
        rejection_reasons = {}
        evaluations = batches = accepted = 0
        objective_seconds = proposal_seconds = 0.0
        trace = []

        def validate_score(state, original=None):
            if not isinstance(state, ScoredState):
                raise ValueError("Objective must return ObjectiveEvaluation of ScoredState values.")
            errors = np.asarray(state.node_errors, dtype=float)
            if (
                not math.isfinite(state.loss)
                or errors.shape != (n,)
                or not np.isfinite(errors).all()
                or (errors < 0).any()
                or any(not math.isfinite(float(v)) for v in state.components.values())
            ):
                raise ValueError("Objective scores/components and node errors must be finite.")
            if original is not None and not np.array_equal(state.adjacency, original):
                raise ValueError("Objective's original score must refer to the given matrix.")
            return ScoredState(
                _readonly(state.adjacency),
                float(state.loss),
                _readonly(errors),
                dict(state.components),
            )

        def evaluate(matrices):
            nonlocal evaluations, batches, objective_seconds
            scored = []
            for offset in range(0, len(matrices), cfg.batch_size):
                stack = np.stack(matrices[offset : offset + cfg.batch_size])
                stack.setflags(write=False)
                start = perf_counter()
                result = self.objective.evaluate(stack)
                objective_seconds += perf_counter() - start
                if len(result) != len(stack):
                    raise ValueError("Objective must score every supplied matrix exactly once.")
                evaluations += len(stack)
                batches += 1
                for matrix, item in zip(stack, result):
                    if not isinstance(item, ObjectiveEvaluation):
                        raise ValueError("Objective must return ObjectiveEvaluation values.")
                    original = (
                        item.original if known_objective else validate_score(item.original, matrix)
                    )
                    alternative = None
                    if item.aligned is not None:
                        counts["aligned"] += 1
                        reason = (
                            constraints._check_slots_and_domain(item.aligned.adjacency)
                            if known_objective and known_constraints
                            else constraints.rejection_reason(item.aligned.adjacency)
                        )
                        if reason:
                            counts["aligned_rejected"] += 1
                        else:
                            alternative = (
                                item.aligned if known_objective else validate_score(item.aligned)
                            )
                            visited.add(key(alternative.adjacency))
                    scored.append((original, alternative))
                # The convenience objective is nonnegative. When its requested
                # target is reached there is no reason to encode later batches.
                if cfg.target_loss is not None and any(
                    s.loss <= cfg.target_loss + cfg.tolerance
                    for pair in scored for s in pair if s is not None
                ):
                    break
            return scored

        initial, aligned = evaluate([a])[0]
        best = initial
        if aligned is not None and aligned.loss < best.loss - cfg.tolerance:
            best = aligned
            accepted += 1

        def record(iteration, beam):
            trace.append(
                ReencodingTrace(
                    iteration, evaluations, best.loss, min(s.loss for s in beam),
                    counts["proposed"], counts["duplicates"], counts["rejected"], counts["aligned"]
                )
            )

        beam = [best]
        record(0, beam)
        stop_reason = "iteration_budget"
        iterations = 0
        if cfg.target_loss is not None and best.loss <= cfg.target_loss + cfg.tolerance:
            stop_reason = "target_reached"
        else:
            for iteration in range(1, cfg.max_iterations + 1):
                remaining = cfg.max_evaluations - evaluations
                if remaining <= 0:
                    stop_reason = "evaluation_budget"
                    break
                iterations = iteration
                candidates = []
                started_proposals = perf_counter()
                # Dedicate one beam member to the incumbent on alternate rounds;
                # it can explore a different part of a sampled neighborhood.
                if cfg.beam_width > 1 and iteration % 2 == 0:
                    incumbent_key = key(best.adjacency)
                    if all(key(s.adjacency) != incumbent_key for s in beam):
                        beam = [best, *beam[: cfg.beam_width - 1]]
                # A small remaining budget is split fairly among available parents.
                for index, state in enumerate(beam):
                    unfilled = remaining - len(candidates)
                    if unfilled <= 0:
                        break
                    quota = min(
                        cfg.neighbors_per_state,
                        max(1, (unfilled + len(beam) - index - 1) // (len(beam) - index)),
                    )
                    ctx = MoveContext(
                        state.node_errors, rng, quota * cfg.proposal_attempt_factor,
                        self.objective.edge_probability
                        if (
                            isinstance(self.objective, EmbeddingObjective)
                            and self.objective.edge_weight
                        )
                        else None,
                    )
                    found = 0
                    for move in islice(self.moves(state.adjacency, ctx), ctx.limit):
                        counts["proposed"] += 1
                        candidate = (
                            move._apply_known(state.adjacency)
                            if known_moves
                            else move.apply(state.adjacency) if isinstance(move, EdgeMove)
                            else np.asarray(move)
                        )
                        if known_moves and known_constraints:
                            k = key(candidate)
                            if k in visited:
                                counts["duplicates"] += 1
                                continue
                            visited.add(k)
                            reason = (
                                constraints._check_known_move(candidate)
                                if preserves_inventory
                                else constraints._valid_topology_reason(candidate)
                            )
                        # Invalid matrix shapes cannot be keyed.
                        elif candidate.shape != a.shape:
                            reason = "simple symmetric integer topology"
                        elif (
                            candidate.dtype.kind not in "biuf"
                            or not np.isfinite(candidate).all()
                            or (candidate < 0).any()
                            or (candidate >= np.iinfo(np.int64).max).any()
                            or (
                                candidate.dtype.kind == "f"
                                and not np.equal(candidate, np.floor(candidate)).all()
                            )
                            or not np.array_equal(candidate, candidate.T)
                            or np.diag(candidate).any()
                        ):
                            reason = "simple symmetric integer topology"
                        else:
                            k = key(candidate)
                            if k in visited:
                                counts["duplicates"] += 1
                                continue
                            visited.add(k)
                            reason = (
                                constraints._valid_topology_reason(candidate)
                                if known_constraints else constraints.rejection_reason(candidate)
                            )
                        if reason is not None:
                            counts["rejected"] += 1
                            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                            continue
                        candidates.append(
                            candidate if known_moves
                            else np.array(candidate, dtype=np.int64, copy=True)
                        )
                        found += 1
                        if found >= quota:
                            break
                proposal_seconds += perf_counter() - started_proposals
                if not candidates:
                    stop_reason = "no_new_valid_candidates"
                    break
                results = evaluate(candidates)
                options = [s for pair in results for s in pair if s is not None]
                options.sort(key=lambda s: s.loss)
                if options[0].loss < best.loss - cfg.tolerance:
                    best = options[0]
                    accepted += 1
                # New beam may be worse than the incumbent: this is intentional,
                # and can cross local minima while the global best is retained.
                beam = []
                selected = set()
                for option in options:
                    k = key(option.adjacency)
                    if k not in selected:
                        selected.add(k)
                        beam.append(option)
                        if len(beam) == cfg.beam_width:
                            break
                record(iteration, beam)
                if cfg.target_loss is not None and best.loss <= cfg.target_loss + cfg.tolerance:
                    stop_reason = "target_reached"
                    break
                if evaluations >= cfg.max_evaluations:
                    stop_reason = "evaluation_budget"
                    break
        return ReencodingResult(
            np.array(best.adjacency, copy=True), initial.loss, best.loss, evaluations, accepted,
            dict(initial.components), dict(best.components), tuple(trace),
            ReencodingStats(
                counts["proposed"], counts["duplicates"], counts["rejected"], rejection_reasons,
                counts["aligned"], counts["aligned_rejected"], batches, iterations,
                perf_counter() - started, objective_seconds, proposal_seconds, stop_reason,
            )
        )


def reencode_adjacency(
    adjacency,
    target_embeddings,
    encode_adjacencies,
    *,
    edge_probabilities=None,
    edge_weight=0.0,
    degree_probabilities=None,
    degree_weight=0.0,
    condition_target=None,
    encode_conditions=None,
    condition_weight=1.0,
    embedding_feature_weights=None,
    condition_feature_weights=None,
    validity=None,
    reassignment_groups=None,
    allow_node_reassignment=False,
    preserve_edge_labels=True,
    edge_label_values=None,
    enforce_connectivity=True,
    fixed_pairs=None,
    max_evaluations=1500,
    max_iterations=30,
    beam_width=2,
    batch_size=64,
    neighbors_per_state=64,
    proposal_attempt_factor=5,
    targeting=True,
    exploration_fraction=0.25,
    target_loss=0.0,
    seed=0,
    moves=None,
    preserve_edge_count=True,
    edge_count_bounds=None,
):
    """Convenience API for bounded embedding/condition consistency reconstruction.

    See EmbeddingObjective, GraphConstraints, RewireMoves and GraphReencoder for
    independently reusable components. Matrices may carry integer edge-type
    categories. By default edge count, edge-label inventory, and connectivity
    are hard constraints; graph conditions are a soft objective unless enforced
    through a validity callback. Set preserve_edge_count=False and
    preserve_edge_labels=False to admit edge insertion and deletion.
    Node attributes are immutable and external to
    the matrix. Explicit grouped reassignment is safe only for interchangeable
    nodes and the appropriate encoder symmetry. No global optimality is claimed.
    """
    a = _matrix(adjacency)
    target = np.asarray(target_embeddings)
    if target.ndim != 2 or target.shape[0] != len(a):
        raise ValueError("Target embeddings must align with adjacency nodes.")
    if preserve_edge_labels and edge_label_values is not None:
        raise ValueError("Relabeling requires preserve_edge_labels=False.")
    if edge_label_values is None:
        edge_label_values = () if preserve_edge_labels else tuple(np.unique(a[a > 0]))
    constraints = GraphConstraints(
        a,
        preserve_edge_labels=preserve_edge_labels,
        enforce_connectivity=enforce_connectivity,
        validity=validity,
        fixed_pairs=fixed_pairs,
        preserve_edge_count=preserve_edge_count,
        edge_count_bounds=edge_count_bounds,
    )
    objective = EmbeddingObjective(
        target, encode_adjacencies,
        condition_target=condition_target, encode_conditions=encode_conditions,
        condition_weight=condition_weight, embedding_feature_weights=embedding_feature_weights,
        condition_feature_weights=condition_feature_weights, edge_probabilities=edge_probabilities,
        edge_weight=edge_weight, degree_probabilities=degree_probabilities,
        degree_weight=degree_weight, allow_node_reassignment=allow_node_reassignment,
        reassignment_groups=reassignment_groups,
    )
    config = SearchConfig(
        max_evaluations, max_iterations, beam_width, batch_size, neighbors_per_state,
        proposal_attempt_factor, seed, target_loss=target_loss,
    )
    generator = moves if moves is not None else RewireMoves(
        targeting=targeting, exploration_fraction=exploration_fraction,
        relabel_values=edge_label_values,
        include_additions=not preserve_edge_count,
        include_deletions=not preserve_edge_count,
    )
    return GraphReencoder(objective, moves=generator, config=config).search(
        a, constraints=constraints
    )
