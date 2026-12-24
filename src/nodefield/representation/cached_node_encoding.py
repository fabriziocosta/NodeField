"""Exact cached node re-embedding for the supported local NSPPK schema.

The cache key is the complete input to the node feature computation: rooted
hashes, nearby edge hashes and distances (including iteration order). Unchanged
local neighborhoods therefore reuse *projected* node vectors, not just raw
hashes. No condition, grammar or node identity is part of the key. Unsupported
kernels/labels fall back to the original transform.
"""

from __future__ import annotations
from collections import Counter, defaultdict, OrderedDict
import numpy as np
from scipy.sparse import csr_matrix
from conditional_node_field_graph_generator.nsppk_features import (
    _prepare,
    _edge_signature,
    _pair_signature,
    _local_sigma_mode,
    supports_local_kernel,
    _LOCAL_DIM,
)


class CachedLocalNodeEncoder:
    def __init__(self, representation, max_rows=32768):
        self.rep = representation
        self.max_rows = int(max_rows)
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.fallback_graphs = 0
        self.supported = supports_local_kernel(representation["kernel"])
        _, sigma = _local_sigma_mode()
        self.sigma = sigma
        self.weights = [np.exp(-(d**2) / (sigma**2)) for d in range(3)] if sigma else [1] * 3

    def _fallback(self, g):
        self.fallback_graphs += 1
        return (
            self.rep["scaler"]
            .transform(self.rep["svd"].transform(self.rep["kernel"].transform([g])[0]))
            .astype(np.float32)
        )

    def _raw(self, key):
        degree, ir, nearby = key
        c = defaultdict(float) if self.sigma else Counter()
        mask = _LOCAL_DIM - 3
        for d, triplets, jr in nearby:
            for t in triplets:
                c[(_edge_signature(d, t) & mask) + 2] += self.weights[d]
        for a in ir:
            for d, triplets, jr in nearby:
                for b in jr:
                    c[(_pair_signature(a, d, b) & mask) + 2] += self.weights[d]
        c[0] = 1.0
        c[1] = float(degree)
        return c

    def _keys(self, g):
        if (
            not self.supported
            or g.is_directed()
            or g.is_multigraph()
            or any(u == v for u, v in g.edges())
            or any(
                not isinstance(d.get("label"), (str, int, np.integer))
                for _, d in g.nodes(data=True)
            )
            or any(
                not isinstance(d.get("label"), (str, int, np.integer))
                for _, _, d in g.edges(data=True)
            )
        ):
            return None
        if any(not isinstance(d["label"], str) for _, d in g.nodes(data=True)) or any(
            not isinstance(d["label"], str) for _, _, d in g.edges(data=True)
        ):
            g = g.copy()
            for _, d in g.nodes(data=True):
                d["label"] = str(d["label"])
            for _, _, d in g.edges(data=True):
                d["label"] = str(d["label"])
        neighbors, triplets, rooted, reach = _prepare(g, 2, paths=False)
        return [
            (
                len(neighbors[i]),
                rooted[i][:2],
                tuple((d, tuple(triplets[j]), rooted[j][:2]) for j, d in depth.items() if d <= 2),
            )
            for i, (depth, _) in enumerate(reach)
        ]

    def encode_graph(self, g):
        return self([g])[0]

    def __call__(self, graphs):
        graphs = list(graphs)
        all_keys = [self._keys(g) for g in graphs]
        found = {}
        missing = {}
        # Keep references to hits in a temporary map so normal LRU eviction
        # cannot invalidate the pending batch. Compute all unique misses in a
        # single sparse SVD/scaler call.
        for keys in all_keys:
            if keys is None:
                continue
            for key in keys:
                if key in found or key in missing:
                    self.hits += 1
                elif key in self.cache:
                    self.hits += 1
                    found[key] = self.cache[key]
                    self.cache.move_to_end(key)
                else:
                    self.misses += 1
                    missing[key] = len(missing)
        if missing:
            rows = []
            cols = []
            values = []
            for key, i in missing.items():
                c = self._raw(key)
                rows.extend([i] * len(c))
                cols.extend(c)
                values.extend(c.values())
            raw = csr_matrix(
                (values, (rows, cols)),
                shape=(len(missing), _LOCAL_DIM),
                dtype=float if self.sigma else int,
            )
            enc = self.rep["scaler"].transform(self.rep["svd"].transform(raw)).astype(np.float32)
            for key, i in missing.items():
                found[key] = enc[i].copy()
                if self.max_rows:
                    self.cache[key] = found[key]
                    if len(self.cache) > self.max_rows:
                        self.cache.popitem(last=False)
        return [
            np.stack([found[key] for key in keys]) if keys is not None else self._fallback(g)
            for g, keys in zip(graphs, all_keys)
        ]

    def stats(self):
        return dict(
            cache_hits=self.hits,
            cache_misses=self.misses,
            cached_rows=len(self.cache),
            fallback_graphs=self.fallback_graphs,
        )
