"""Molecular label vocabulary and typed graph conversion."""

import networkx as nx
import numpy as np

ELEMENTS = ("C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
MAX_VALENCE = np.array([4, 3, 2, 1, 5, 6, 1, 1, 1], dtype=int)
BONDS = {1: "single", 2: "double", 3: "triple"}


def typed_graph(atoms, a):
    g = nx.Graph()
    g.add_nodes_from((i, {"label": ELEMENTS[int(t)]}) for i, t in enumerate(atoms))
    for i, j in zip(*np.where(np.triu(a, 1))):
        g.add_edge(int(i), int(j), label=BONDS[int(a[i, j])])
    return g
