"""Optional exact-isomorphism memoization for expensive graph encoders.

The cache changes neither the search neighbourhood nor the objective. It
reuses a representative's node vectors following an *exact*, typed graph
isomorphism. A WL hash is only a lookup bucket, never proof of equivalence.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Hashable, Sequence

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class EncoderCacheInfo:
    requested: int
    encoded: int
    exact_hits: int
    isomorphic_hits: int
    encoder_batches: int
    entries: int
    evicted: int
    encoder_seconds: float
    lookup_seconds: float
    budget_fallbacks: int


@dataclass
class _Entry:
    key: bytes
    bucket: str | None
    graph: nx.Graph | None
    node_features: np.ndarray | None = None
    condition: np.ndarray | None = None
    identifier: int | None = None


class _MatchBudgetExceeded(Exception):
    pass


class _BoundedMatcher(nx.algorithms.isomorphism.GraphMatcher):
    """Stop pathological VF2 searches; a timeout is a cache miss, never a match."""

    def __init__(self, *args, max_checks, **kwargs):
        super().__init__(*args, **kwargs)
        self._checks = 0
        self._max_checks = max_checks

    def syntactic_feasibility(self, node_1, node_2):
        self._checks += 1
        if self._checks > self._max_checks:
            raise _MatchBudgetExceeded
        return super().syntactic_feasibility(node_1, node_2)


class IsomorphicEncoderCache:
    """Bounded LRU memoization for a fixed, equivariant graph encoder.

    Args:
        encoder: Callable accepting an integer (B,N,N) array and returning
            (B,N,D), or a tuple of node features and (B,C) graph conditions.
            Must be deterministic, with node features equivariant and graph
            conditions invariant under group-preserving node permutations.
        node_groups: Hashable group IDs for the fixed matrix slots. Vertices
            with different immutable attributes must have different groups.
            None declares all slots interchangeable for encoding. Bond types
            are always matched exactly, regardless of groups. Never enable
            this cache for a position/identity-dependent encoder unless those
            distinctions are encoded in the groups.
        max_entries: Maximum retained representative graphs. Memory also
            depends on graph size, feature width and the current batch.
        max_isomorphism_nodes: Only attempt exact isomorphism for graphs up
            to this size; larger matrices still receive exact-key caching.
        max_match_checks: Maximum VF2 syntactic feasibility checks per pair.
        max_bucket_checks: Maximum representative isomorphism tests per
            request. Exhausted checks trigger normal encoding, not an
            approximate reuse or a failed graph reconstruction.

    One cache may be shared across different targets/conditions if the
    underlying fitted encoder, graph size, static attributes and numerical
    transforms are the same. It must be discarded after refitting. It is not
    thread-safe. Cache statistics count successful requests and actual
    representative encodings, independently of the search evaluation budget.
    """

    def __init__(
        self,
        encoder: Callable,
        *,
        node_groups: Sequence[Hashable] | None = None,
        max_entries: int = 256,
        max_isomorphism_nodes: int = 64,
        max_match_checks: int = 10_000,
        max_bucket_checks: int = 16,
    ):
        for name, value in (
            ("max_entries", max_entries), ("max_isomorphism_nodes", max_isomorphism_nodes),
            ("max_match_checks", max_match_checks), ("max_bucket_checks", max_bucket_checks),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self.encoder = encoder
        self.max_entries = int(max_entries)
        self.max_isomorphism_nodes = int(max_isomorphism_nodes)
        self.max_match_checks = int(max_match_checks)
        self.max_bucket_checks = int(max_bucket_checks)
        self._n = None
        self._groups = None
        if node_groups is not None:
            vocabulary = {}
            try:
                self._groups = tuple(vocabulary.setdefault(x, len(vocabulary)) for x in node_groups)
            except TypeError as e:
                raise ValueError("node_groups must be hashable.") from e
            if not self._groups:
                raise ValueError("node_groups must be nonempty.")
            self._n = len(self._groups)
        self.clear()

    def clear(self):
        """Remove all cached graphs and reset counters, retaining slot groups."""
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._exact: dict[bytes, int] = {}
        self._buckets: dict[str, set[int]] = defaultdict(set)
        self._next_id = 0
        self._requested = self._encoded = self._exact_hits = self._iso_hits = 0
        self._batches = self._evicted = 0
        self._encoder_seconds = self._lookup_seconds = 0.
        self._budget_fallbacks = 0
        self._schema = None

    def cache_info(self) -> EncoderCacheInfo:
        """Return a snapshot of cache accounting."""
        return EncoderCacheInfo(
            self._requested, self._encoded, self._exact_hits, self._iso_hits,
            self._batches, len(self._entries), self._evicted,
            self._encoder_seconds, self._lookup_seconds, self._budget_fallbacks,
        )

    def _graph(self, a):
        g = nx.Graph()
        groups = self._groups or (0,) * len(a)
        g.add_nodes_from((i, {"group": group}) for i, group in enumerate(groups))
        i, j = np.nonzero(np.triu(a, 1))
        g.add_edges_from((int(u), int(v), {"kind": int(a[u, v])}) for u, v in zip(i, j))
        return g

    @staticmethod
    def _bucket(g):
        # Hash collisions are resolved by exact isomorphism below.
        return nx.weisfeiler_lehman_graph_hash(g, node_attr="group", edge_attr="kind", iterations=2)

    def _permutation(self, rep, candidate):
        matcher = _BoundedMatcher(
            rep, candidate, max_checks=self.max_match_checks,
            node_match=lambda a, b: a["group"] == b["group"],
            edge_match=lambda a, b: a["kind"] == b["kind"],
        )
        if not matcher.is_isomorphic():
            return None
        # Mapping representative -> candidate; reorder representative rows
        # into candidate slot order. Conditions need no mapping.
        perm = np.empty(len(candidate), dtype=np.intp)
        for old, new in matcher.mapping.items():
            perm[new] = old
        return perm

    def __call__(self, matrices):
        b = np.asarray(matrices)
        if (
            b.ndim != 3 or not len(b) or b.shape[1] < 1 or b.shape[1] != b.shape[2]
            or b.dtype.kind not in "biuf" or not np.isfinite(b).all()
            or (b < 0).any() or (b >= np.iinfo(np.int64).max).any()
            or not np.array_equal(b, b.transpose(0, 2, 1))
            or np.diagonal(b, axis1=1, axis2=2).any()
            or (b.dtype.kind == "f" and not np.equal(b, np.floor(b)).all())
        ):
            raise ValueError("Cache expects a nonempty batch of symmetric integer edge matrices.")
        n = b.shape[1]
        if self._n is not None and n != self._n:
            raise ValueError("A cache is bound to a fixed number of matrix slots.")
        b = np.asarray(b, dtype=np.int64)
        identity = np.arange(n)
        upper = np.triu_indices(n, 1) if n > 64 else None

        def exact_key(a):
            if upper is None:
                return a.tobytes()
            values = a[upper]
            if not len(values) or values.max() <= 1:
                return b"B" + np.packbits(values).tobytes()
            positions = np.flatnonzero(values)
            # For large sparse typed graphs use a lossless sparse key.
            # Dense typed matrices use the smaller dense upper triangle.
            if 2 * len(positions) < len(values):
                return b"S" + np.column_stack((positions, values[positions])).astype(np.int64).tobytes()
            return b"T" + values.tobytes()

        pending_exact = {}
        pending_buckets = defaultdict(list)
        misses = []
        references = []
        exact_hits = iso_hits = budget_fallbacks = 0
        lookup_started = perf_counter()

        for a in b:
            key = exact_key(a)
            entry_idx = self._exact.get(key)
            if entry_idx is not None:
                entry = self._entries[entry_idx]
                references.append((entry, identity))
                exact_hits += 1
                continue
            if key in pending_exact:
                references.append((pending_exact[key], identity))
                exact_hits += 1
                continue
            graph = self._graph(a) if n <= self.max_isomorphism_nodes else None
            bucket = self._bucket(graph) if graph is not None else None
            # Deterministic sorted traversal of the bucket, including new
            # representatives from this same batch.
            candidates = []
            if bucket is not None:
                candidates = [self._entries[i] for i in sorted(self._buckets.get(bucket, ()))]
                candidates.extend(pending_buckets.get(bucket, ()))
            if len(candidates) > self.max_bucket_checks:
                budget_fallbacks += 1
            for entry in candidates[:self.max_bucket_checks]:
                try:
                    perm = self._permutation(entry.graph, graph)
                except _MatchBudgetExceeded:
                    budget_fallbacks += 1
                    continue
                if perm is not None:
                    references.append((entry, perm))
                    iso_hits += 1
                    break
            else:
                entry = _Entry(key, bucket, graph)
                pending_exact[key] = entry
                if bucket is not None:
                    pending_buckets[bucket].append(entry)
                misses.append((entry, a))
                references.append((entry, identity))

        lookup_seconds = perf_counter() - lookup_started
        encoder_seconds = 0.
        if misses:
            representative_matrices = np.stack([a for _, a in misses])
            representative_matrices.setflags(write=False)
            started = perf_counter()
            value = self.encoder(representative_matrices)
            encoder_seconds = perf_counter() - started
            conditions = None
            if isinstance(value, tuple):
                if len(value) != 2:
                    raise ValueError("An encoder tuple must contain node features and conditions.")
                value, conditions = value
            x = np.asarray(value)
            if (
                x.ndim != 3 or x.shape[:2] != (len(misses), n) or not x.shape[2]
                or x.dtype.kind not in "bfiu" or not np.isfinite(x).all()
            ):
                raise ValueError("Encoder output must be finite (B,N,D) node features.")
            if conditions is not None:
                conditions = np.asarray(conditions)
                if (
                    conditions.ndim != 2 or conditions.shape[0] != len(misses)
                    or not conditions.shape[1] or conditions.dtype.kind not in "bfiu"
                    or not np.isfinite(conditions).all()
                ):
                    raise ValueError("Encoder conditions must be finite (B,C) values.")
            schema = (x.shape[2], x.dtype.str, None if conditions is None else
                      (conditions.shape[1], conditions.dtype.str))
            if self._schema is not None and self._schema != schema:
                raise ValueError("Encoder changed its output schema; use a fresh cache after refitting.")
            # Validate the entire call before adding representatives.
            for i, (entry, _) in enumerate(misses):
                entry.node_features = x[i].copy()
                entry.node_features.setflags(write=False)
                if conditions is not None:
                    entry.condition = conditions[i].copy()
                    entry.condition.setflags(write=False)
            self._schema = schema

        # Materialize outputs before changing cache capacity so references to
        # entries evicted in this batch always remain valid.
        result = np.stack([entry.node_features[perm] for entry, perm in references])
        if references[0][0].condition is not None:
            result = (result, np.stack([entry.condition for entry, _ in references]))
        self._n = n
        for entry, _ in references:
            if entry.identifier is None:
                identifier = self._next_id
                self._next_id += 1
                entry.identifier = identifier
                self._entries[identifier] = entry
                self._exact[entry.key] = identifier
                if entry.bucket is not None:
                    self._buckets[entry.bucket].add(identifier)
            else:
                self._entries.move_to_end(entry.identifier)
        while len(self._entries) > self.max_entries:
            identifier, entry = self._entries.popitem(last=False)
            del self._exact[entry.key]
            if entry.bucket is not None:
                self._buckets[entry.bucket].remove(identifier)
                if not self._buckets[entry.bucket]:
                    del self._buckets[entry.bucket]
            self._evicted += 1
        self._requested += len(b)
        self._encoded += len(misses)
        self._exact_hits += exact_hits
        self._iso_hits += iso_hits
        self._batches += bool(misses)
        self._encoder_seconds += encoder_seconds
        self._lookup_seconds += lookup_seconds
        self._budget_fallbacks += budget_fallbacks
        return result
