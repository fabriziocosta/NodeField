"""Molecular search-space adapter: raw NSPPK conditions and chemical identity."""

from __future__ import annotations

import networkx as nx
import numpy as np

from nodefield.optimization.spaces import connected_simple, size_bounds
from nodefield.optimization.types import GraphDescription

from .adapter import molecule_from_graph
from .features import BONDS, ELEMENTS
from .mutation import MolecularMutationSettings, MolecularNeighborhood


class MolecularOptimizationSpace:
    supports_global = True

    def __init__(self, model, seeds, settings):
        self.model = model
        self.min_nodes, self.max_nodes = size_bounds(model, seeds, settings)
        self.mutation = MolecularMutationSettings(
            variable_edges=settings.variable_edges,
            variable_nodes=settings.variable_nodes,
            min_nodes=self.min_nodes,
            max_nodes=self.max_nodes,
            node_move_fraction=settings.node_move_fraction,
        )

    def prepare(self, graph):
        from rdkit import Chem

        if not connected_simple(graph, self.min_nodes, self.max_nodes):
            return None
        if any(d.get("label") not in ELEMENTS for _, d in graph.nodes(data=True)) or any(
            d.get("label") not in BONDS.values() for _, _, d in graph.edges(data=True)
        ):
            return None
        mol = molecule_from_graph(graph)
        if mol is None:
            return None
        h = nx.Graph()
        h.add_nodes_from((u, {"label": d["label"]}) for u, d in graph.nodes(data=True))
        h.add_edges_from((u, v, {"label": d["label"]}) for u, v, d in graph.edges(data=True))
        return Chem.MolToSmiles(mol, isomericSmiles=False), h

    def neighborhood(self, graph, rng):
        return MolecularNeighborhood(graph, self.mutation, rng)

    def accept_local(self, neighborhood, state):
        # Validate the generated edit once and return canonical chemical identity.
        return neighborhood.validated(state)

    def describe(self, graphs):
        q = self.model.domain_adapter.descriptor(graphs)
        return GraphDescription(q, q)

    def perturb_condition(self, condition, rng):
        q = np.asarray(condition, float).copy()
        if rng.random() < 0.25:
            q[0] += rng.choice((-1, 1))
            q[1] += 2 * rng.choice((-1, 0, 1))
        return q

    def repair_condition(self, condition):
        q = np.maximum(np.asarray(condition, dtype=float), 0.0)
        if q.ndim != 1 or len(q) < 2 or not np.isfinite(q).all():
            return None
        n = int(np.clip(np.rint(q[0]), self.min_nodes, self.max_nodes))
        e = int(np.clip(np.rint(q[1] / 2), n - 1, n * (n - 1) // 2))
        q[0], q[1] = n, 2 * e
        return q.astype(np.float32)
