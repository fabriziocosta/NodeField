"""Distance-indexed pair participation features for any AbstractGraph node encoder.

An interpretation is an unordered pair of endpoints at a specified geodesic
distance. Each endpoint receives the same feature. Distance has its own block
because the induced graph of two nonadjacent vertices cannot distinguish
distance two from distance six. No node identifiers enter the feature key.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from hashlib import blake2b
from numbers import Integral

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack


@lru_cache(maxsize=65536)
def _pair_bucket(a: tuple, b: tuple, nbits: int) -> int:
    # Sorting by repr handles heterogeneous label types without comparing them.
    pair = tuple(sorted((a, b), key=repr))
    key = repr(pair).encode("utf8")
    return int.from_bytes(blake2b(key, digest_size=8, person=b"nodefield-pair").digest(),
                          "little") & ((1 << nbits) - 1)


def _label(attrs):
    return repr(attrs.get("label"))


def _endpoint_signature(graph, node, endpoint_context, use_labels):
    label = _label(graph.nodes[node]) if use_labels else "_"
    if endpoint_context == "label":
        return (label,)
    degree = int(graph.degree(node))
    if endpoint_context == "degree":
        return (label, degree)
    # Root label, degree and a multiset of locally typed neighbor environments.
    # Degree of the neighbor makes an unlabeled version informative too.
    neighbors = tuple(sorted(
        (_label(graph.edges[node, neighbor]) if use_labels else "_",
         _label(graph.nodes[neighbor]) if use_labels else "_",
         int(graph.degree(neighbor)))
        for neighbor in graph.neighbors(node)))
    return (label, degree, neighbors)


def distance_pair_features(graph, *, max_distance=6, nbits=8,
                           endpoint_context="label", use_labels=True):
    """Sparse per-base-node counts of unordered pairs at distances 1..D.

    Features are invariant to node identifiers and row-equivariant under
    permutation. Disconnected pairs and pairs outside the radius are omitted.
    Distance blocks are collision-free relative to each other; within each
    block the endpoint signatures are independently hashed.
    """
    if (isinstance(max_distance, bool) or not isinstance(max_distance, Integral)
            or max_distance < 1 or isinstance(nbits, bool)
            or not isinstance(nbits, Integral) or not 1 <= nbits <= 20):
        raise ValueError("Use a positive distance and 1..20 hash bits")
    if endpoint_context not in ("label", "degree", "neighborhood"):
        raise ValueError("Endpoint context must be label, degree or neighborhood")
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Distance pair features require an undirected simple graph")
    nodes = list(graph)
    indices = {u: i for i, u in enumerate(nodes)}
    signatures = [_endpoint_signature(graph, u, endpoint_context, use_labels) for u in nodes]
    width = 1 << nbits
    rr, cc = [], []
    for i, u in enumerate(nodes):
        for v, distance in nx.single_source_shortest_path_length(graph, u, cutoff=max_distance).items():
            j = indices[v]
            if j <= i:
                continue
            col = (distance - 1) * width + _pair_bucket(signatures[i], signatures[j], nbits)
            rr.extend((i, j))
            cc.extend((col, col))
    return coo_matrix((np.ones(len(rr), dtype=np.float32), (rr, cc)),
                      shape=(len(nodes), max_distance * width)).tocsr()


class DistancePairNodeTransformer:
    """Append distance-aware pair interpretations to a supplied node transformer.

    An exact additive condition can use NodeSumCondition on this same object.
    The original raw features (including bias/degree columns, if present) are
    left untouched. Pair weight allows balanced scaling before a joint SVD.
    """

    def __init__(self, node_transformer, *, max_distance=6, pair_nbits=8,
                 endpoint_context="label", use_labels=True, pair_weight=1.):
        if not np.isfinite(pair_weight) or pair_weight <= 0:
            raise ValueError("pair_weight must be finite and positive")
        if max_distance < 1 or not 1 <= pair_nbits <= 20:
            raise ValueError("Invalid distance or hash width")
        if endpoint_context not in ("label","degree","neighborhood"):
            raise ValueError("Unknown endpoint context")
        self.node_transformer = node_transformer
        self.max_distance = max_distance
        self.pair_nbits = pair_nbits
        self.endpoint_context = endpoint_context
        self.use_labels = use_labels
        self.pair_weight = float(pair_weight)

    def fit(self, graphs, y=None):
        self.node_transformer.fit(graphs)
        return self

    def preparation_progress(self, verbose=0):
        hook = getattr(self.node_transformer, "preparation_progress", None)
        return hook(verbose) if callable(hook) else nullcontext()

    def pair_rows(self, graph):
        return distance_pair_features(graph, max_distance=self.max_distance,
                                      nbits=self.pair_nbits,
                                      endpoint_context=self.endpoint_context,
                                      use_labels=self.use_labels)

    def transform(self, graphs):
        graphs = list(graphs)
        base = self.node_transformer.transform(graphs)
        if len(base) != len(graphs):
            raise ValueError("Base transformer must return one matrix per graph")
        result = []
        for graph, rows in zip(graphs, base):
            if rows.shape[0] != len(graph):
                raise ValueError("Base transformer must return one row per node")
            pairs = self.pair_rows(graph)
            result.append(hstack((csr_matrix(rows), self.pair_weight * pairs), format="csr"))
        return result
