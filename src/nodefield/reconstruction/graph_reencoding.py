"""NetworkX adapter for the representation-independent re-encoding search."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

import networkx as nx
import numpy as np

from nodefield.reconstruction.reencoding import _matrix, reencode_adjacency


def _attributes_equal(a, b):
    """Strict attribute equality, including nested arrays and containers."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_attributes_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (tuple, list)) and isinstance(b, type(a)):
        return len(a) == len(b) and all(_attributes_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _category(value, vocabulary):
    for i, entry in enumerate(vocabulary):
        if _attributes_equal(value, entry):
            return i
    vocabulary.append(deepcopy(value))
    return len(vocabulary) - 1


class GraphMatrixCodec:
    """Exact simple-graph topology/attribute conversion, with deterministic slot order.

    Every distinct full edge-attribute dictionary gets a positive integer type;
    0 is a missing edge. Node and graph attributes remain fixed. Decoding a new
    matrix preserves these attributes, with independent deep copies. Equivalent
    node-attribute dictionaries define conservative reassignment groups. A
    caller may split groups but cannot merge nodes whose attributes differ.

    Edge types are opaque categories: their numeric IDs are not bond orders.
    A molecular encoder/validator receives the original attribute values on
    decoded networkx graphs. Chemical validity still needs an explicit domain
    callback, since the codec does not infer chemical constraints.
    """

    def __init__(self, graph, *, nodelist=None, extra_edge_attributes=()):
        if (
            graph is None
            or len(graph) < 1
            or graph.is_directed()
            or graph.is_multigraph()
            or nx.number_of_selfloops(graph)
        ):
            raise ValueError("GraphMatrixCodec expects a nonempty simple undirected graph.")
        self.nodes = tuple(graph if nodelist is None else nodelist)
        if len(self.nodes) != len(graph) or set(self.nodes) != set(graph):
            raise ValueError("nodelist must contain every graph node exactly once.")
        slot = {node: i for i, node in enumerate(self.nodes)}
        self._graph_attrs = deepcopy(graph.graph)
        self._node_attrs = tuple(deepcopy(graph.nodes[node]) for node in self.nodes)
        vocabulary = []
        self.reassignment_groups = tuple(_category(a, vocabulary) for a in self._node_attrs)
        edge_vocab = []
        a = np.zeros((len(graph), len(graph)), dtype=np.int64)
        for u, v, data in graph.edges(data=True):
            a[slot[u], slot[v]] = a[slot[v], slot[u]] = 1 + _category(data, edge_vocab)
        for attrs in extra_edge_attributes:
            if not isinstance(attrs, Mapping):
                raise ValueError("extra_edge_attributes must contain attribute dictionaries.")
            _category(dict(attrs), edge_vocab)
        self._edge_attrs = tuple(edge_vocab)
        self._adjacency = a

    @property
    def adjacency(self):
        """The initial matrix as an independent copy."""
        return self._adjacency.copy()

    @property
    def edge_attributes(self):
        """A copy of the categorical vocabulary, indexed by label minus one."""
        return deepcopy(self._edge_attrs)

    def grouped(self, groups=None):
        """Return automatic groups, optionally refined by supplied group IDs."""
        if groups is None:
            return self.reassignment_groups
        if len(groups) != len(self.nodes):
            raise ValueError("Group labels must align with graph slots.")
        return tuple(zip(self.reassignment_groups, groups))

    def decode(self, adjacency):
        a = _matrix(adjacency)
        if a.shape != self._adjacency.shape or a.max() > len(self._edge_attrs):
            raise ValueError("Matrix contains incompatible graph slots or unknown edge types.")
        return self._decode_valid_matrix(a)

    def _decode_valid_matrix(self, a):
        # Internal fast path for matrices already screened by GraphConstraints;
        # used repeatedly when running an expensive graph encoder.
        graph = nx.Graph()
        graph.graph.update(deepcopy(self._graph_attrs))
        graph.add_nodes_from(
            (node, deepcopy(attrs)) for node, attrs in zip(self.nodes, self._node_attrs)
        )
        graph.add_edges_from(
            (
                self.nodes[int(u)], self.nodes[int(v)],
                deepcopy(self._edge_attrs[int(a[u, v]) - 1]),
            )
            for u, v in zip(*np.where(np.triu(a, 1)))
        )
        return graph

    def decode_many(self, matrices):
        """Map a batch of screened matrices to feature-encoder input graphs."""
        b = np.asarray(matrices)
        if (
            b.ndim != 3
            or b.shape[1:] != self._adjacency.shape
            or b.dtype.kind not in "biu"
            or (b < 0).any()
            or (b > len(self._edge_attrs)).any()
            or not np.array_equal(b, b.transpose(0, 2, 1))
            or np.diagonal(b, axis1=1, axis2=2).any()
        ):
            raise ValueError("Expected compatible symmetric integer edge-type matrices.")
        return [self._decode_valid_matrix(a) for a in b]


def reencode_graph(
    graph,
    target_embeddings,
    encode_graphs,
    *,
    nodelist=None,
    condition_target=None,
    encode_conditions=None,
    graph_validity=None,
    allow_node_reassignment=False,
    reassignment_groups=None,
    preserve_edge_labels=True,
    extra_edge_attributes=(),
    encoder_cache_entries=0,
    **kwargs,
):
    """NetworkX wrapper returning (refined graph, ReencodingResult).

    encode_graphs and optional encode_conditions consume lists of graphs. Node
    embeddings must follow nodelist order. By default every edge attribute is
    preserved as a categorical token and all node/graph attributes stay fixed.
    With preserve_edge_labels=False, relabeling may use the input vocabulary
    plus explicit extra_edge_attributes. graph_validity is an optional whole-
    graph predicate for chemical valence, fixed substructure or other domains.
    Graph metadata is copied; encoders must recompute topology-dependent
    properties rather than rely on cached descriptors from the input graph.
    encoder_cache_entries > 0 explicitly opts into exact isomorphism caching
    and asserts encoder equivariance/invariance within attribute-based groups.
    It creates a bounded per-graph cache and records its usage in the result.
    All other reencode_adjacency keyword options are passed through.
    """
    if (
        isinstance(encoder_cache_entries, bool)
        or not isinstance(encoder_cache_entries, (int, np.integer))
        or encoder_cache_entries < 0
    ):
        raise ValueError("encoder_cache_entries must be a nonnegative integer.")
    if encode_conditions is not None and condition_target is None:
        raise ValueError("A condition encoder requires condition_target.")
    extra_edge_attributes = tuple(extra_edge_attributes)
    codec = GraphMatrixCodec(graph, nodelist=nodelist, extra_edge_attributes=extra_edge_attributes)
    if preserve_edge_labels and extra_edge_attributes:
        raise ValueError("Additional edge attributes require preserve_edge_labels=False.")

    def encode(matrices):
        graphs = codec.decode_many(matrices)
        result = encode_graphs(graphs)
        if encode_conditions is not None:
            return np.asarray(result), np.asarray(encode_conditions(graphs))
        return result

    def valid(a):
        # Custom matrix moves cannot introduce an unknown edge category even
        # when the label inventory constraint is disabled.
        return bool(
            int(a.max()) <= len(codec._edge_attrs)
            and (graph_validity is None or graph_validity(codec._decode_valid_matrix(a)))
        )

    cache = None
    if encoder_cache_entries:
        from nodefield.reconstruction.reencoding_cache import IsomorphicEncoderCache

        cache = IsomorphicEncoderCache(
            encode,
            node_groups=codec.grouped(reassignment_groups),
            max_entries=encoder_cache_entries,
        )
    result = reencode_adjacency(
        codec.adjacency,
        target_embeddings,
        cache if cache is not None else encode,
        condition_target=condition_target,
        validity=valid if graph_validity is not None or not preserve_edge_labels else None,
        allow_node_reassignment=allow_node_reassignment,
        reassignment_groups=codec.grouped(reassignment_groups),
        preserve_edge_labels=preserve_edge_labels,
        edge_label_values=(
            None if preserve_edge_labels else tuple(range(1, len(codec._edge_attrs) + 1))
        ),
        **kwargs,
    )
    if cache is not None:
        result = replace(result, encoder_cache_info=cache.cache_info())
    return codec.decode(result.adjacency), result
