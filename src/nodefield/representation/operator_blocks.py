"""Generic AbstractGraph operator blocks for raw per-node feature counts.

Each operator has its own hash namespace. A base transformer may be any
object retaining one row per node. Membership counts are accumulated on
the actual mapped subgraph's base vertices, not just pair endpoints.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from numbers import Integral

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack


def operator_node_features(graph, operator, *, nbits=8):
    """One exact mapped-subgraph participation matrix, without extra bias."""
    from abstractgraph.graphs import AbstractGraph, get_mapped_subgraph
    from abstractgraph.vectorize import graph_hash_label_function_factory
    if isinstance(nbits,bool) or not isinstance(nbits,Integral) or not 1<=nbits<=20:
        raise ValueError("Use 1..20 hash bits")
    base=AbstractGraph(graph=graph)
    base.create_default_interpretation_node()
    interpreted=operator(base)
    label=graph_hash_label_function_factory(nbits=nbits)
    index={u:i for i,u in enumerate(graph)}
    rr=[];cc=[]
    for _,attrs in interpreted.interpretation_graph.nodes(data=True):
        fragment=get_mapped_subgraph(attrs)
        if fragment is None:
            raise ValueError("Operator output has no mapped base subgraph")
        column=label(attrs)
        nodes=[index[u] for u in fragment]
        rr.extend(nodes);cc.extend([column]*len(nodes))
    return coo_matrix((np.ones(len(rr),dtype=np.float32),(rr,cc)),
                      shape=(len(graph),1<<nbits)).tocsr()


def unlabeled_shortest_path_operators(intervals):
    """Exact AbstractGraph union-of-shortest-paths on an unlabeled graph."""
    from abstractgraph.operators import compose, unlabel, union_of_shortest_paths
    from .distance_pairs import distance_bands
    return tuple(compose(union_of_shortest_paths(length=band),unlabel())
                 for band in distance_bands(intervals=intervals))


def _operator_rows(graph, operators, nbits, weights):
    return hstack([w*operator_node_features(graph,operator,nbits=nbits)
                   for operator,w in zip(operators,weights)],format="csr")


def _combined_exact_rows(graph, transformer, operators, nbits, weights):
    return transformer.transform([graph])[0],_operator_rows(graph,operators,nbits,weights)


class OperatorBlockNodeTransformer:
    """Append separate mapped-fragment feature blocks to a node transformer.

    A decomposition may encode structure only (e.g. compose(union of
    shortest paths, unlabel)) alongside label-preserving base features.
    Block separation prevents different operator semantics from colliding.
    """
    def __init__(self,node_transformer,operators,*,nbits=8,weights=None,workers=None):
        if isinstance(nbits,bool) or not isinstance(nbits,Integral) or not 1<=nbits<=20:
            raise ValueError("Use 1..20 hash bits")
        self.node_transformer=node_transformer
        self.operators=tuple(operators)
        if not self.operators or any(not callable(op) for op in self.operators):
            raise ValueError("Supply at least one callable AbstractGraph operator")
        self.nbits=int(nbits)
        self.weights=np.ones(len(self.operators)) if weights is None else np.asarray(weights,dtype=float)
        if (self.weights.shape!=(len(self.operators),) or not np.isfinite(self.weights).all()
                or np.any(self.weights<=0)):
            raise ValueError("Supply one positive finite weight per operator")
        if workers is None:
            workers=getattr(node_transformer,"workers",getattr(node_transformer,"n_jobs",1))
        self.workers=1 if workers is None else int(workers)
        if self.workers==0:raise ValueError("Workers cannot be zero")

    @property
    def operator_feature_width(self):
        return len(self.operators)*(1<<self.nbits)

    def fit(self,graphs,y=None):
        self.node_transformer.fit(graphs)
        return self

    def preparation_progress(self,verbose=0):
        hook=getattr(self.node_transformer,"preparation_progress",None)
        return hook(verbose) if callable(hook) else nullcontext()

    def transform(self,graphs):
        from abstractgraph.vectorize import AbstractGraphNodeTransformer
        from joblib import Parallel,delayed,parallel_config
        graphs=list(graphs)
        if not graphs:return []
        workers=1 if len(graphs)<4 else self.workers
        if workers>0:workers=min(workers,len(graphs))
        original=self.node_transformer
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if type(original) is AbstractGraphNodeTransformer:
                serial=copy(original);serial.n_jobs=1
                result=Parallel(n_jobs=workers)(delayed(_combined_exact_rows)(
                    g,serial,self.operators,self.nbits,self.weights) for g in graphs)
                base,blocks=zip(*result)
            else:
                base=original.transform(graphs)
                blocks=Parallel(n_jobs=workers)(delayed(_operator_rows)(
                    g,self.operators,self.nbits,self.weights) for g in graphs)
        if len(base)!=len(graphs) or any(r.shape[0]!=len(g) for r,g in zip(base,graphs)):
            raise ValueError("Base transformer must preserve graph and node row order")
        return [hstack((csr_matrix(a),b),format="csr") for a,b in zip(base,blocks)]
