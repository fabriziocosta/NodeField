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


def distance_fragment_shells(graph, base_rows, *, max_distance=6, nbits=8):
    """Aggregate remote abstract-fragment counts in disjoint distance shells.

    For each unordered pair at distance d, each endpoint receives the other's
    base feature row in shell d. Unlike hashing the entire endpoint signature,
    this retains partial matches of shared abstract fragments. Re-hash base
    feature columns into a bounded shell width; no graph IDs or labels enter
    beyond the supplied base transformer.
    """
    base=csr_matrix(base_rows).tocoo()
    nodes=list(graph);n=len(nodes)
    if base.shape[0]!=n or max_distance<1 or not 1<=nbits<=20:
        raise ValueError("Invalid base-row shape or shell configuration")
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Distance shells require an undirected simple graph")
    width=1<<nbits
    # The base feature columns are already stable structural hash IDs.
    # Folding them bounds each shell while preserving its separate distance.
    folded=coo_matrix((base.data,(base.row,base.col%width)),shape=(n,width)).tocsr()
    indices={u:i for i,u in enumerate(nodes)}
    rr=[[] for _ in range(max_distance)]
    cc=[[] for _ in range(max_distance)]
    for i,u in enumerate(nodes):
        for v,d in nx.single_source_shortest_path_length(graph,u,cutoff=max_distance).items():
            j=indices[v]
            if j<=i:continue
            rr[d-1].extend((i,j));cc[d-1].extend((j,i))
    shells=[]
    for rows,cols in zip(rr,cc):
        adjacency=coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(n,n)).tocsr()
        shells.append(adjacency@folded)
    return hstack(shells,format="csr")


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
        if endpoint_context not in ("label","degree","neighborhood","fragments"):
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

    def pair_rows(self, graph, base_rows=None):
        if self.endpoint_context=="fragments":
            if base_rows is None:
                base_rows=self.node_transformer.transform([graph])[0]
            return distance_fragment_shells(graph,base_rows,max_distance=self.max_distance,
                                            nbits=self.pair_nbits)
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
            pairs = self.pair_rows(graph,rows)
            result.append(hstack((csr_matrix(rows), self.pair_weight * pairs), format="csr"))
        return result
