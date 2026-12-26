"""Distance-indexed pair participation features for any AbstractGraph node encoder.

An interpretation is an unordered pair of endpoints at a specified geodesic
distance. Each endpoint receives the same feature. Distance has its own block
because the induced graph of two nonadjacent vertices cannot distinguish
distance two from distance six. No node identifiers enter the feature key.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from functools import lru_cache
from hashlib import blake2b
from numbers import Integral

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack


def distance_bands(max_distance=6, intervals=None):
    """Validate sorted distinct inclusive intervals; overlapping scales are allowed."""
    if intervals is None:
        if isinstance(max_distance,bool) or not isinstance(max_distance,Integral) or max_distance<1:
            raise ValueError("Max distance must be a positive integer")
        return tuple((d,d) for d in range(1,max_distance+1))
    bands=tuple(tuple(x) for x in intervals)
    if (not bands or any(len(x)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in x)
                         or x[0]<1 or x[1]<x[0] for x in bands)
            or any(a>=b for a,b in zip(bands,bands[1:]))):
        raise ValueError("Distance intervals must be positive, inclusive, sorted and distinct")
    return bands


def _band_lookup(bands):
    result={}
    for i,(lo,hi) in enumerate(bands):
        for d in range(lo,hi+1):
            result.setdefault(d,[]).append(i)
    return result


def abstractgraph_pair_operators(intervals):
    """Explicit AbstractGraph operator for each distance interval."""
    from abstractgraph.operators import combination, compose, node
    return tuple(compose(combination(number_of_elements=(2,2),distance=band),node())
                 for band in distance_bands(intervals=intervals))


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


def distance_pair_features(graph, *, max_distance=6, nbits=8, intervals=None,
                           endpoint_context="label", use_labels=True):
    """Sparse per-base-node counts of unordered pairs at distances 1..D.

    Features are invariant to node identifiers and row-equivariant under
    permutation. Disconnected pairs and pairs outside the radius are omitted.
    Distance blocks are collision-free relative to each other; within each
    block the endpoint signatures are independently hashed.
    """
    bands=distance_bands(max_distance,intervals)
    lookup=_band_lookup(bands)
    cutoff=max(hi for _,hi in bands)
    if isinstance(nbits,bool) or not isinstance(nbits,Integral) or not 1<=nbits<=20:
        raise ValueError("Use 1..20 hash bits")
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
        for v, distance in nx.single_source_shortest_path_length(graph, u, cutoff=cutoff).items():
            j = indices[v]
            if j <= i or distance not in lookup:
                continue
            bucket=_pair_bucket(signatures[i], signatures[j], nbits)
            for band in lookup[distance]:
                col=band*width+bucket
                rr.extend((i,j));cc.extend((col,col))
    return coo_matrix((np.ones(len(rr), dtype=np.float32), (rr, cc)),
                      shape=(len(nodes), len(bands) * width)).tocsr()


@lru_cache(maxsize=16)
def _operator_pair_decomposition(min_distance,max_distance):
    return abstractgraph_pair_operators(((min_distance,max_distance),))[0]


def operator_distance_pair_features(graph, *, max_distance=6, nbits=8, intervals=None,
                                    use_labels=True,use_edge_labels=True):
    """Use AbstractGraph's combination-of-singletons operator explicitly.

    Preserve the mapped pair's node labels, and the bond label for distance-one
    pairs. Partition the interpretation nodes by their actual base-graph
    shortest-path distance before hashing the mapped subgraph. A single
    bounded combination operator avoids repeating the construction for each
    distance; its output is exactly the union of the individual distance
    decompositions.
    """
    from abstractgraph.graphs import AbstractGraph, get_mapped_subgraph
    from abstractgraph.vectorize import graph_hash_label_function_factory,hash_graph
    bands=distance_bands(max_distance,intervals)
    lookup=_band_lookup(bands)
    cutoff=max(hi for _,hi in bands)
    if graph.is_directed() or graph.is_multigraph() or not 1<=nbits<=20:
        raise ValueError("Expected an undirected simple graph and valid pair feature settings")
    if not use_labels:
        from nodefield.representation.graph_support import unlabeled_graph
        graph=unlabeled_graph(graph)
    nodes=list(graph);index={u:i for i,u in enumerate(nodes)}
    base=AbstractGraph(graph=graph)
    base.create_default_interpretation_node()
    interpreted=_operator_pair_decomposition(bands[0][0],cutoff)(base)
    label=graph_hash_label_function_factory(nbits=nbits)
    distances=dict(nx.all_pairs_shortest_path_length(graph,cutoff=cutoff))
    rr=[];cc=[];width=1<<nbits
    for _,attrs in interpreted.interpretation_graph.nodes(data=True):
        mapped=get_mapped_subgraph(attrs)
        if mapped is None or len(mapped)!=2:
            raise ValueError("Combination-of-singletons must map two distinct endpoints")
        u,v=list(mapped)
        d=distances[u].get(v)
        if d is None or not bands[0][0]<=d<=cutoff:
            raise ValueError("Unexpected distance in AbstractGraph pair decomposition")
        if d not in lookup:
            continue
        if use_edge_labels:
            bucket=label(attrs)
        else:
            # Keep the actual singleton combination and its endpoint labels,
            # optionally coarsening only the induced edge label at distance 1.
            mapped=mapped.copy()
            nx.set_edge_attributes(mapped,"-","label")
            bucket=hash_graph(mapped,nbits=nbits,hash_mode="fast")
        for band in lookup[d]:
            col=band*width+bucket
            rr.extend((index[u],index[v]));cc.extend((col,col))
    return coo_matrix((np.ones(len(rr),dtype=np.float32),(rr,cc)),
                      shape=(len(nodes),len(bands)*width)).tocsr()


def distance_fragment_shells(graph, base_rows, *, max_distance=6, nbits=8, intervals=None):
    """Aggregate remote abstract-fragment counts in disjoint distance shells.

    For each unordered pair at distance d, each endpoint receives the other's
    base feature row in shell d. Unlike hashing the entire endpoint signature,
    this retains partial matches of shared abstract fragments. Re-hash base
    feature columns into a bounded shell width; no graph IDs or labels enter
    beyond the supplied base transformer.
    """
    bands=distance_bands(max_distance,intervals)
    lookup=_band_lookup(bands)
    cutoff=max(hi for _,hi in bands)
    base=csr_matrix(base_rows).tocoo()
    nodes=list(graph);n=len(nodes)
    if base.shape[0]!=n or not 1<=nbits<=20:
        raise ValueError("Invalid base-row shape or shell configuration")
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Distance shells require an undirected simple graph")
    width=1<<nbits
    # The base feature columns are already stable structural hash IDs.
    # Folding them bounds each shell while preserving its separate distance.
    folded=coo_matrix((base.data,(base.row,base.col%width)),shape=(n,width)).tocsr()
    indices={u:i for i,u in enumerate(nodes)}
    rr=[[] for _ in bands]
    cc=[[] for _ in bands]
    for i,u in enumerate(nodes):
        for v,d in nx.single_source_shortest_path_length(graph,u,cutoff=cutoff).items():
            j=indices[v]
            if j<=i or d not in lookup:continue
            for band in lookup[d]:
                rr[band].extend((i,j));cc[band].extend((j,i))
    shells=[]
    for rows,cols in zip(rr,cc):
        adjacency=coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(n,n)).tocsr()
        shells.append(adjacency@folded)
    return hstack(shells,format="csr")

def _embed_with_operator_pairs(graph, transformer, max_distance, nbits, intervals, use_labels, use_edge_labels):
    """One process owns both exact decompositions of a graph."""
    base = transformer.transform([graph])[0]
    pairs = operator_distance_pair_features(graph, max_distance=max_distance, nbits=nbits,
        intervals=intervals, use_labels=use_labels, use_edge_labels=use_edge_labels)
    return base, pairs


class DistancePairNodeTransformer:
    """Append distance-aware pair interpretations to a supplied node transformer.

    An exact additive condition can use NodeSumCondition on this same object.
    The original raw features (including bias/degree columns, if present) are
    left untouched. Pair weight allows balanced scaling before a joint SVD.
    """

    def __init__(self, node_transformer, *, max_distance=6, pair_nbits=8,
                 endpoint_context="operator", use_labels=True, pair_weight=1.,intervals=None,
                 use_edge_labels=True):
        if not np.isfinite(pair_weight) or pair_weight <= 0:
            raise ValueError("pair_weight must be finite and positive")
        bands=distance_bands(max_distance,intervals)
        if not 1 <= pair_nbits <= 20:
            raise ValueError("Invalid hash width")
        if endpoint_context not in ("label","degree","neighborhood","fragments","operator"):
            raise ValueError("Unknown endpoint context")
        self.node_transformer = node_transformer
        self.max_distance = max(hi for _,hi in bands)
        self.intervals = bands
        self.pair_nbits = pair_nbits
        self.endpoint_context = endpoint_context
        self.use_labels = use_labels
        self.use_edge_labels = use_edge_labels
        self.pair_weight = float(pair_weight)

    @property
    def pair_feature_width(self):
        return len(distance_bands(self.max_distance,getattr(self,"intervals",None)))*(1<<self.pair_nbits)

    def fit(self, graphs, y=None):
        self.node_transformer.fit(graphs)
        return self

    def preparation_progress(self, verbose=0):
        hook = getattr(self.node_transformer, "preparation_progress", None)
        return hook(verbose) if callable(hook) else nullcontext()

    def pair_rows(self, graph, base_rows=None):
        if self.endpoint_context=="operator":
            return operator_distance_pair_features(graph,max_distance=self.max_distance,
                nbits=self.pair_nbits,use_labels=self.use_labels,intervals=getattr(self,"intervals",None),
                use_edge_labels=getattr(self,"use_edge_labels",True))
        if self.endpoint_context=="fragments":
            if base_rows is None:
                base_rows=self.node_transformer.transform([graph])[0]
            return distance_fragment_shells(graph,base_rows,max_distance=self.max_distance,
                                            nbits=self.pair_nbits,intervals=getattr(self,"intervals",None))
        return distance_pair_features(graph, max_distance=self.max_distance,
                                      nbits=self.pair_nbits,
                                      endpoint_context=self.endpoint_context,
                                      use_labels=self.use_labels,intervals=getattr(self,"intervals",None))

    def transform(self, graphs):
        graphs = list(graphs)
        if not graphs:
            return []
        original = self.node_transformer
        operator_rows = None
        if self.endpoint_context == "operator":
            from abstractgraph.vectorize import AbstractGraphNodeTransformer
            from joblib import Parallel, delayed, parallel_config
            workers = getattr(original, "n_jobs", getattr(original, "workers", 1)) or 1
            workers = min(len(graphs), int(workers)) if workers > 0 else workers
            if len(graphs) < 4:
                workers = 1
            arguments = dict(max_distance=self.max_distance, nbits=self.pair_nbits,
                             intervals=getattr(self, "intervals", None),
                             use_labels=self.use_labels,
                             use_edge_labels=getattr(self, "use_edge_labels", True))
            with parallel_config(backend="loky", inner_max_num_threads=1):
                if type(original) is AbstractGraphNodeTransformer:
                    # The concrete upstream transformer independently embeds
                    # each graph. Fuse both decompositions into the same
                    # worker call, rather than launch two pools per batch.
                    serial = copy(original)
                    serial.n_jobs = 1
                    results = Parallel(n_jobs=workers)(
                        delayed(_embed_with_operator_pairs)(g, serial, **arguments) for g in graphs)
                    base, operator_rows = zip(*results)
                else:
                    # Preserve arbitrary custom batched transformers and
                    # the unlabeled encoder's shared topology cache.
                    base = original.transform(graphs)
                    operator_rows = Parallel(n_jobs=workers)(
                        delayed(operator_distance_pair_features)(g, **arguments) for g in graphs)
        else:
            base = original.transform(graphs)
        if len(base) != len(graphs):
            raise ValueError("Base transformer must return one matrix per graph")
        result = []
        for index, (graph, rows) in enumerate(zip(graphs, base)):
            if rows.shape[0] != len(graph):
                raise ValueError("Base transformer must return one row per node")
            pairs = operator_rows[index] if operator_rows is not None else self.pair_rows(graph, rows)
            result.append(hstack((csr_matrix(rows), self.pair_weight * pairs), format="csr"))
        return result
