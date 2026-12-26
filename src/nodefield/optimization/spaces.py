"""Reusable domain-neutral labeled-graph search space and exact deduplication."""

from __future__ import annotations

from collections import Counter, defaultdict

import networkx as nx
import numpy as np

from nodefield.reconstruction.neighborhood import TypedNeighborhood

from .types import GraphDescription


class IsomorphicIndex:
    """WL hashes are buckets, not identities; resolve collisions by exact matching."""

    def __init__(self):
        self.buckets = defaultdict(list)
        self.count = 0

    def key(self, graph):
        # Hash explicitly labeled graph; include graph size for inexpensive
        # separation. The exact comparison also handles hash collisions.
        h = nx.weisfeiler_lehman_graph_hash(graph, node_attr="label", edge_attr="label")
        bucket = self.buckets[(len(graph), graph.number_of_edges(), h)]
        for key, old in bucket:
            if nx.is_isomorphic(
                graph,
                old,
                node_match=lambda a, b: a["label"] == b["label"],
                edge_match=lambda a, b: a["label"] == b["label"],
            ):
                return key
        key = self.count
        self.count += 1
        bucket.append((key, graph.copy()))
        return key


class IsomorphicGraphDeduplicator:
    """Request-local exact labeled graph identity, independent of domain validity."""

    def __init__(self):
        self.index = IsomorphicIndex()

    def fit(self, graphs):
        self.index = IsomorphicIndex()
        for graph in graphs:
            self.index.key(graph)
        return self

    def filter(self, graphs):
        kept = []
        for graph in graphs:
            count = self.index.count
            self.index.key(graph)
            if self.index.count > count:
                kept.append(graph)
        return kept

    def fit_filter(self, graphs):
        return self.fit([]).filter(graphs)


def connected_simple(graph, minimum, maximum):
    return (
        isinstance(graph, nx.Graph)
        and not graph.is_directed()
        and not graph.is_multigraph()
        and minimum <= len(graph) <= maximum
        and not nx.number_of_selfloops(graph)
        and nx.is_connected(graph)
    )


def graph_inventory(graph):
    """A domain-neutral diversity signature, not an identity."""
    return (
        frozenset(Counter(d.get("label") for _, d in graph.nodes(data=True)).items()),
        graph.number_of_edges(),
    )


def size_bounds(model, seeds, config):
    data = (
        getattr(model, "_loaded_provenance", None)
        or getattr(model, "_optimization_provenance", None)
        or {}
    )
    capacity = int(
        getattr(
            getattr(model, "backbone", None), "capacity", max((len(g) for g in seeds), default=1)
        )
    )
    learned = getattr(getattr(model, "domain_adapter", None), "learned_planner", False)
    lower = config.min_nodes
    if lower is None:
        lower = int(getattr(model.planner, "minimum_nodes", 1) if learned else
                    data.get("min_size", data.get("min_nodes", 1)))
    upper = config.max_nodes
    if upper is None:
        upper = capacity if learned else int(data.get("max_size", data.get("max_nodes", capacity)))
    if not 1 <= lower <= upper <= capacity:
        raise ValueError("Optimization size bounds must fit the model capacity")
    return lower, upper


def structural_features(graphs, node_labels, edge_labels, max_nodes):
    """Generic size, degree and typed incidence histograms for scalar regression."""
    node_map = {v: i for i, v in enumerate(node_labels)}
    edge_map = {v: i for i, v in enumerate(edge_labels)}
    rows = []
    for g in graphs:
        n, m = len(g), g.number_of_edges()
        degree = np.array(list(dict(g.degree()).values()), int)
        types = np.array([node_map[d["label"]] for _, d in g.nodes(data=True)], int)
        incidence = np.bincount(types * max_nodes + degree, minlength=len(node_labels) * max_nodes)
        pairs = np.zeros((len(edge_labels), len(node_labels), len(node_labels)), float)
        for u, v, d in g.edges(data=True):
            a, b = sorted((node_map[g.nodes[u]["label"]], node_map[g.nodes[v]["label"]]))
            pairs[edge_map[d["label"]], a, b] += 1
        rows.append(
            np.r_[
                n,
                m,
                m - n + 1,
                degree.max(),
                degree.std(),
                (degree == 1).sum(),
                (degree >= 3).sum(),
                sum(nx.triangles(g).values()) / 3,
                np.bincount(types, minlength=len(node_labels)),
                np.bincount(degree, minlength=max_nodes),
                incidence,
                pairs.ravel(),
            ]
        )
    return np.asarray(rows, float)


class LabelledGraphSpace:
    """Connected labeled graphs, exact isomorphism, and generic mutations.

    Subclasses define the feature/condition representation and domain validity.
    The default is local-only and works without a particular chemical or
    artificial grammar. Node and edge label alphabets are explicit.
    """

    supports_global = False

    def __init__(self, model, seeds, config, *, node_labels=None, edge_labels=None):
        self.model = model
        self.settings = config
        self.min_nodes, self.max_nodes = size_bounds(model, seeds, config)
        self.node_labels = tuple(
            node_labels
            if node_labels is not None
            else dict.fromkeys(d.get("label", 0) for g in seeds for _, d in g.nodes(data=True))
        )
        self.edge_labels = tuple(
            edge_labels
            if edge_labels is not None
            else dict.fromkeys(d.get("label", 0) for g in seeds for _, _, d in g.edges(data=True))
        )
        if not self.node_labels:
            raise ValueError("A node label alphabet is required")
        if not self.edge_labels:
            self.edge_labels = (0,)
        self.node_map = {v: i for i, v in enumerate(self.node_labels)}
        self.edge_map = {v: i + 1 for i, v in enumerate(self.edge_labels)}
        self.index = IsomorphicIndex()

    def prepare(self, graph):
        if not connected_simple(graph, self.min_nodes, self.max_nodes):
            return None
        # Optimization works in the same typed-graph representation as
        # NodeField; stale graph metadata must not leak into new candidates.
        h = nx.Graph()
        h.add_nodes_from((u, {"label": d.get("label", 0)}) for u, d in graph.nodes(data=True))
        h.add_edges_from((u, v, {"label": d.get("label", 0)}) for u, v, d in graph.edges(data=True))
        if any(d["label"] not in self.node_map for _, d in h.nodes(data=True)) or any(
            d["label"] not in self.edge_map for _, _, d in h.edges(data=True)
        ):
            return None
        return self.index.key(h), h

    def _arrays(self, graph):
        ids = {u: i for i, u in enumerate(graph)}
        labels = np.array([self.node_map[graph.nodes[u]["label"]] for u in graph], dtype=int)
        adjacency = np.zeros((len(graph), len(graph)), dtype=np.int16)
        for u, v, d in graph.edges(data=True):
            i, j = ids[u], ids[v]
            adjacency[i, j] = adjacency[j, i] = self.edge_map[d["label"]]
        return labels, adjacency

    def neighborhood(self, graph, rng):
        labels, adjacency = self._arrays(graph)
        return TypedNeighborhood(
            labels,
            adjacency,
            self.settings,
            rng,
            min_nodes=self.min_nodes,
            max_nodes=self.max_nodes,
            node_labels=range(len(self.node_labels)),
            edge_labels=range(1, len(self.edge_labels) + 1),
        )

    def accept_local(self, neighborhood, state):
        labels, a = state
        h = nx.Graph()
        h.add_nodes_from((i, {"label": self.node_labels[int(t)]}) for i, t in enumerate(labels))
        h.add_edges_from(
            (int(i), int(j), {"label": self.edge_labels[int(a[i, j]) - 1]})
            for i, j in zip(*np.where(np.triu(a, 1) > 0))
        )
        return self.prepare(h)

    def structural_features(self, graphs):
        return structural_features(graphs, self.node_labels, self.edge_labels, self.max_nodes)

    def describe(self, graphs):
        return GraphDescription(self.structural_features(graphs))

    def repair_condition(self, condition):
        return None
