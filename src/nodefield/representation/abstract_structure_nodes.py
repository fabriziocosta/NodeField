"""Unlabeled per-base-node count features from AbstractGraph decompositions."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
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


def _fast_node_rows(transformer, graph):
    """Exact sparse node features, assembled once as COO instead of row updates.

    Only the ecosystem's concrete transformer has this known contract. An
    externally supplied subclass or different transformer retains its own
    implementation; no assumptions are made about custom feature semantics.
    """
    if type(transformer) is not AbstractGraphNodeTransformer:
        return transformer.transform([graph])[0]
    from abstractgraph.graphs import AbstractGraph, get_mapped_subgraph
    from abstractgraph.vectorize import graph_hash_label_function_factory

    abstract = AbstractGraph(graph=graph)
    abstract.create_default_interpretation_node()
    abstract = transformer.decomposition_function(abstract)
    label = graph_hash_label_function_factory(nbits=transformer.nbits)
    abstract.label_function = label
    abstract.apply_label_function()
    abstract.apply_attribute_function()
    base = abstract.base_graph
    index = {u: i for i, u in enumerate(base)}
    rows, columns, values = [], [], []
    width = None
    for _, attrs in abstract.interpretation_graph.nodes(data=True):
        value = np.asarray(1.0 if attrs.get("attribute") is None else attrs["attribute"], dtype=float)
        if value.ndim == 0:
            value = value.reshape(1)
        if value.ndim != 1:
            raise TypeError("Interpretation attributes must be scalar or one-dimensional")
        if width is None:
            width = len(value)
        elif len(value) != width:
            raise ValueError("Inconsistent interpretation attribute width")
        mapped = get_mapped_subgraph(attrs)
        if mapped is None:
            continue
        members = [index[u] for u in mapped if u in index]
        start = int(attrs["label"]) * width
        for offset, weight in enumerate(value):
            col = start + offset
            # vectorize overwrites these hash buckets with bias and degree.
            if col < 2 or weight == 0:
                continue
            rows.extend(members)
            columns.extend([col] * len(members))
            values.extend([weight] * len(members))
    n = len(base)
    for u, i in index.items():
        rows.extend((i, i))
        columns.extend((0, 1))
        values.extend((1., float(base.degree(u))))
    result = coo_matrix((values, (rows, columns)),
                        shape=(n, (1 << transformer.nbits) * (width if width is not None else 1))).tocsr()
    result.eliminate_zeros()
    return result.toarray() if transformer.return_dense else result


def _compute_structure(index, transformer, graph):
    """Independent exact transform; retain original row and graph order."""
    return index, _fast_node_rows(transformer, graph)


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
    def __init__(self,nbits=10,cache_size=None,decomposition_function=None, *, workers=1):
        if not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.workers = workers
        self._verbose = 0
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

    def _cacheable(self, h):
        # Cycle basis may be order-dependent for multicyclic graphs. Cache
        # only graphs with cycle rank <= 1; no false claim of general exactness.
        return self.cache_size > 0 and h.number_of_edges() - len(h) + nx.number_connected_components(h) <= 1

    def _one(self, h):
        cacheable = self._cacheable(h)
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
        rows=_fast_node_rows(self.transformer,h)
        if cacheable:
            self._counter+=1
            self.cache[self._counter]=(signature,h,rows)
            while len(self.cache)>self.cache_size:
                self.cache.popitem(last=False)
        return rows

    @contextmanager
    def preparation_progress(self, verbose=0):
        """Show feature extraction only when preparing a training corpus."""
        previous = getattr(self, "_verbose", 0)
        previous_rows = getattr(self, "_preparation_rows", None)
        self._verbose = verbose
        self._preparation_rows = {}
        try:
            yield
        finally:
            self._verbose = previous
            self._preparation_rows = previous_rows

    def transform(self, graphs):
        from tqdm.auto import tqdm

        graphs = [self._unlabel(g) for g in graphs]
        memo = getattr(self, "_preparation_rows", None)
        # Identical ordered input graphs may reuse exact features even if
        # their cycle basis is not invariant under arbitrary permutations.
        keys = [(tuple(g), tuple(g.edges())) for g in graphs] if memo is not None else None
        rows = [None] * len(graphs)
        pending = []
        workers = getattr(self, "workers", 1)
        with tqdm(total=len(graphs), desc="Embed graph nodes (AbstractGraph)", unit="graph",
                  disable=not getattr(self, "_verbose", 0), leave=True) as progress:
            for i, graph in enumerate(graphs):
                if memo is not None and keys[i] in memo:
                    rows[i] = memo[keys[i]]
                    progress.update(1)
                elif self._cacheable(graph) or workers == 1:
                    rows[i] = self._one(graph)
                    progress.update(1)
                else:
                    pending.append((i, graph))
            if len(pending) < 4 or workers == 1:
                for i, graph in pending:
                    rows[i] = self._one(graph)
                    progress.update(1)
            else:
                # Compute only uncached independent graphs in workers. No
                # approximated or topology-shared multicycle features.
                from joblib import Parallel, delayed, parallel_config
                n_jobs = min(workers, len(pending))
                with parallel_config(backend="loky", inner_max_num_threads=1):
                    results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                        delayed(_compute_structure)(i, self.transformer, g) for i, g in pending)
                    for i, row in results:
                        rows[i] = row
                        progress.update(1)
        if memo is not None:
            memo.update(zip(keys, rows))
        return rows

    def clear_cache(self):
        self.cache.clear()

    def __getstate__(self):
        state=self.__dict__.copy()
        state["cache"]=OrderedDict()
        state["_verbose"]=0
        state.pop("_preparation_rows", None)
        return state
