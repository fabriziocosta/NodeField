"""Unlabeled per-base-node count features from AbstractGraph decompositions."""
from __future__ import annotations

from collections import OrderedDict
import networkx as nx
from nodefield.utils.graph_hashing import topology_hash
from abstractgraph.operators import add, neighborhood, cycle, union_of_shortest_paths, degree
from abstractgraph.vectorize import AbstractGraphNodeTransformer


def structural_operator():
    """Generic local, cyclic, and geodesic fragments; no motif labels."""
    return add(neighborhood(radius=1),neighborhood(radius=2),cycle(),
               union_of_shortest_paths(length=(1,4)),degree(value=1),degree(value=2),
               degree(value=(3,2**31-1)),dedup=False)


def labeled_abstract_node_transformer(*, nbits=10, workers=1, decomposition_function=None):
    """Build an ordinary label-preserving AbstractGraph node feature transformer.

    The caller chooses the decomposition; the default uses the same families
    as the unlabeled structural encoder, but preserves chemical labels.
    """
    return AbstractGraphNodeTransformer(
        nbits=nbits, decomposition_function=(
            structural_operator() if decomposition_function is None else decomposition_function
        ), return_dense=False, n_jobs=workers,
    )


class AbstractStructureNodeEncoder:
    """Scikit-learn-shaped adapter with exact topology cache and row alignment.

    Node/edge labels and metadata are deliberately not copied. Topologically
    isomorphic graphs can reuse a feature matrix only after an exact graph
    matching step; returned rows are always ordered like the actual graph.
    The cache is bounded and is not serialized into a fitted model.
    A supplied domain-specific decomposition is supported; caching is disabled
    by default for custom operators, unless the caller knows their output is
    deterministic and invariant to graph isomorphism.
    """
    def __init__(self,nbits=10,cache_size=None,decomposition_function=None):
        self.nbits=nbits
        self.cache_size=(512 if decomposition_function is None else 0) if cache_size is None else cache_size
        self.transformer=AbstractGraphNodeTransformer(
            nbits=nbits,decomposition_function=structural_operator() if decomposition_function is None else decomposition_function,
            return_dense=False,n_jobs=1)
        self.cache=OrderedDict()
        self._counter=0

    def fit(self,graphs,y=None):
        self.transformer.fit(graphs,y)
        return self

    def _unlabel(self,g):
        h=nx.Graph()
        h.add_nodes_from((u,{"label":"-"}) for u in g)
        h.add_edges_from((u,v,{"label":"-"}) for u,v in g.edges())
        return h

    def _one(self,g):
        h=self._unlabel(g)
        # Cycle basis may be order-dependent for multicyclic graphs. Cache
        # only graphs with cycle rank <= 1; no false claim of general exactness.
        cacheable=self.cache_size>0 and h.number_of_edges()-len(h)+nx.number_connected_components(h)<=1
        if cacheable:
            signature=(len(h),h.number_of_edges(),topology_hash(h))
            for key,(sig,old,rows) in list(self.cache.items()):
                if sig!=signature:continue
                matcher=nx.algorithms.isomorphism.GraphMatcher(h,old)
                if matcher.is_isomorphic():
                    order={u:i for i,u in enumerate(old)}
                    indices=[order[matcher.mapping[u]] for u in h]
                    self.cache.move_to_end(key)
                    return rows[indices]
        rows=self.transformer.transform([h])[0]
        if cacheable:
            self._counter+=1
            self.cache[self._counter]=(signature,h,rows)
            while len(self.cache)>self.cache_size:
                self.cache.popitem(last=False)
        return rows

    def transform(self,graphs):
        return [self._one(g) for g in graphs]

    def clear_cache(self):
        self.cache.clear()

    def __getstate__(self):
        state=self.__dict__.copy()
        state["cache"]=OrderedDict()
        return state
