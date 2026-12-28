"""Lazy exhaustive typed-edge neighborhoods with persistent iterator state."""

from __future__ import annotations

from itertools import combinations
from math import gcd
import numpy as np
from dataclasses import dataclass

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


_DENSE_PERMUTATION_LIMIT = 100_000


def _random_indices(count, rng, *, dense_limit=_DENSE_PERMUTATION_LIMIT):
    """Exact no-replacement index stream with bounded memory for huge families.

    Preserve the historical NumPy permutation for ordinary small graphs.
    Larger families use a randomized coprime modular walk: every index is
    visited exactly once, without allocating an array proportional to the
    number of possible edits. It is a randomized traversal, not a uniform
    shuffle over all permutations.
    """
    if count <= dense_limit:
        yield from rng.permutation(count)
        return
    start = int(rng.integers(count))
    stride = int(rng.integers(1, count))
    while gcd(stride, count) != 1:
        stride = int(rng.integers(1, count))
    index = start
    for _ in range(count):
        yield index
        index = (index + stride) % count


def _pair_at(index, count):
    """Unrank an unordered pair in itertools.combinations lexicographic order."""
    lo, hi = 0, count - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        prefix = mid * (2 * count - mid - 1) // 2
        if prefix <= index:
            lo = mid
        else:
            hi = mid
    prefix = lo * (2 * count - lo - 1) // 2
    return lo, lo + 1 + index - prefix


EDGE_MOVE_FAMILIES = ("relocate", "swap", "swap_labels", "relabel")
VARIABLE_EDGE_MOVE_FAMILIES = (*EDGE_MOVE_FAMILIES, "add", "remove")


def validate_edge_moves(families, *, variable_edges=False):
    available = VARIABLE_EDGE_MOVE_FAMILIES if variable_edges else EDGE_MOVE_FAMILIES
    if families is None:
        return available
    if isinstance(families, str):
        raise ValueError("edge moves must be a sequence of family names")
    families = tuple(families)
    if len(set(families)) != len(families) or not set(families).issubset(available):
        raise ValueError(f"Select distinct edge move families from {available}")
    return families


def exhaustive_edge_moves(adjacency, rng, *, labels=(1, 2, 3), variable_edges=False, families=None):
    """Enumerate every original mixed edge move once per family.

    Randomize index streams, not adjacency matrices. Interleave families so
    rare topology/bond-type moves are not starved by many relocations.
    A caller can retain the iterator across search rounds.
    """
    a = np.asarray(adjacency)
    i, j = np.triu_indices(len(a), 1)
    positive = a[i, j] > 0
    edges = list(zip(i[positive].tolist(), j[positive].tolist()))
    missing = list(zip(i[~positive].tolist(), j[~positive].tolist()))
    m, q = len(edges), len(missing)
    labels = tuple(dict.fromkeys(map(int, labels)))

    def relocate():
        for index in _random_indices(m * q, rng):
            e = edges[int(index) // q]
            u, v = missing[int(index) % q]
            yield EdgeMove((e,), ((u, v, int(a[e])),))

    pair_count = m * (m - 1) // 2
    pairs = list(combinations(range(m), 2)) if pair_count <= _DENSE_PERMUTATION_LIMIT else None

    def pair(index):
        return pairs[int(index)] if pairs is not None else _pair_at(int(index), m)

    def swap():
        for index in _random_indices(pair_count, rng):
            e, f = (edges[k] for k in pair(index))
            u, v = e
            w, z = f
            p, r = int(a[e]), int(a[f])
            if len({u, v, w, z}) != 4:
                continue
            for g, h in (((u, w), (v, z)), ((u, z), (v, w))):
                if a[g] == a[h] == 0:
                    yield EdgeMove((e, f), ((*g, p), (*h, r)))
                    if p != r:
                        yield EdgeMove((e, f), ((*g, r), (*h, p)))

    def swap_labels():
        for index in _random_indices(pair_count, rng):
            e, f = (edges[k] for k in pair(index))
            p, r = int(a[e]), int(a[f])
            if p != r:
                yield EdgeMove((e, f), ((*e, r), (*f, p)))

    def relabel():
        for index in _random_indices(m * len(labels), rng):
            e = edges[int(index) // len(labels)]
            label = labels[int(index) % len(labels)]
            if a[e] != label:
                yield EdgeMove((e,), ((*e, label),))

    def add():
        for index in _random_indices(q * len(labels), rng):
            e = missing[int(index) // len(labels)]
            label = labels[int(index) % len(labels)]
            yield EdgeMove((), ((*e, label),))

    def remove():
        for index in _random_indices(m, rng):
            yield EdgeMove((edges[int(index)],), ())

    factories = dict(relocate=relocate, swap=swap, swap_labels=swap_labels, relabel=relabel, add=add, remove=remove)
    streams = [iter(factories[name]()) for name in validate_edge_moves(families, variable_edges=variable_edges)]
    while streams:
        active = []
        for stream in streams:
            move = next(stream, None)
            if move is not None:
                yield move
                active.append(stream)
        streams = active


def node_edit_states(
    labels, adjacency, allowed_labels, rng, *, min_nodes, max_nodes, edge_labels=(1, 2, 3)
):
    """Generic typed-node mutations: relabel, leaf add/delete, subdivision/contraction."""
    labels = np.asarray(labels)
    a = np.asarray(adjacency)
    n = len(labels)
    allowed_labels = tuple(map(int, allowed_labels))
    edge_labels = tuple(map(int, edge_labels))
    edges = list(zip(*np.where(np.triu(a, 1) > 0)))
    degree = np.count_nonzero(a, axis=1)

    def relabel():
        for idx in _random_indices(n * len(allowed_labels), rng):
            i = int(idx) // len(allowed_labels)
            value = allowed_labels[int(idx) % len(allowed_labels)]
            if labels[i] == value:
                continue
            b = labels.copy()
            b[i] = value
            yield b, a

    def add_leaf():
        if n >= max_nodes:
            return
        for idx in _random_indices(n * len(allowed_labels) * len(edge_labels), rng):
            i = int(idx) // (len(allowed_labels) * len(edge_labels))
            t = allowed_labels[(int(idx) // len(edge_labels)) % len(allowed_labels)]
            e = edge_labels[int(idx) % len(edge_labels)]
            b = np.zeros((n + 1, n + 1), dtype=a.dtype)
            b[:n, :n] = a
            b[i, n] = b[n, i] = e
            yield np.r_[labels, t], b

    def delete_leaf():
        if n <= min_nodes:
            return
        for i in rng.permutation(np.flatnonzero(degree == 1)):
            keep = np.arange(n) != i
            yield labels[keep], a[np.ix_(keep, keep)]

    def subdivide():
        if n >= max_nodes:
            return
        # All two-bond type combinations, not a domain-specific motif rule.
        count = len(edges) * len(allowed_labels) * len(edge_labels) ** 2
        for idx in _random_indices(count, rng):
            idx = int(idx)
            j = idx // (len(allowed_labels) * len(edge_labels) ** 2)
            u, v = edges[j]
            t = allowed_labels[(idx // len(edge_labels) ** 2) % len(allowed_labels)]
            p = edge_labels[(idx // len(edge_labels)) % len(edge_labels)]
            r = edge_labels[idx % len(edge_labels)]
            b = np.zeros((n + 1, n + 1), dtype=a.dtype)
            b[:n, :n] = a
            b[u, v] = b[v, u] = 0
            b[u, n] = b[n, u] = p
            b[v, n] = b[n, v] = r
            yield np.r_[labels, t], b

    def contract():
        if n <= min_nodes:
            return
        for i in rng.permutation(np.flatnonzero(degree == 2)):
            u, v = np.flatnonzero(a[i])
            if a[u, v]:
                continue
            keep = np.arange(n) != i
            for e in rng.permutation(edge_labels):
                b = a.copy()
                b[u, v] = b[v, u] = e
                yield labels[keep], b[np.ix_(keep, keep)]

    streams = [iter(x) for x in (relabel(), add_leaf(), delete_leaf(), subdivide(), contract())]
    while streams:
        active = []
        for stream in streams:
            value = next(stream, None)
            if value is not None:
                yield value
                active.append(stream)
        streams = active


class TypedNeighborhood:
    """Generic persistent typed-node and typed-edge edits, no motif rules."""

    def __init__(
        self, labels, adjacency, settings, rng, *, min_nodes, max_nodes, node_labels, edge_labels
    ):
        self.labels, self.adjacency = np.asarray(labels), np.asarray(adjacency)
        self.settings = settings
        self.edge_stream = iter(
            exhaustive_edge_moves(
                self.adjacency, rng, labels=edge_labels, variable_edges=settings.variable_edges,
                families=getattr(settings, "edge_moves", None)
            )
        )
        self.node_stream = (
            iter(
                node_edit_states(
                    self.labels,
                    self.adjacency,
                    node_labels,
                    rng,
                    min_nodes=min_nodes,
                    max_nodes=max_nodes,
                    edge_labels=edge_labels,
                )
            )
            if settings.variable_nodes
            else iter(())
        )
        self.attempts = 0
        self.exhausted = False
        self._done = [False, False]

    def next_state(self):
        if self.exhausted:
            return None
        fraction = self.settings.node_move_fraction
        node_turn = int((self.attempts + 1) * fraction) > int(self.attempts * fraction)
        order = (1, 0) if node_turn else (0, 1)
        for family in order:
            if self._done[family]:
                continue
            value = next(self.edge_stream if family == 0 else self.node_stream, None)
            if value is None:
                self._done[family] = True
                continue
            self.attempts += 1
            return (self.labels, value._apply_known(self.adjacency)) if family == 0 else value
        self.exhausted = True
        return None
