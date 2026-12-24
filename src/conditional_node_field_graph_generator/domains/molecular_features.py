"""Lightweight process workers for actual graph and node NSPPK features."""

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


def encode_chunk(cases, graph_kernel, node_kernel):
    """Both kernels have been initialized from training graphs only."""
    graphs = [typed_graph(atoms, a) for atoms, a in cases]
    return graph_kernel.transform(graphs), node_kernel.transform(graphs)


def encode_graph_chunk(cases, graph_kernel):
    return graph_kernel.transform([typed_graph(atoms, a) for atoms, a in cases])


GRAPH_KERNEL = dict(radius=2, distance=4, connector=1, nbits=11, dense=False, parallel=False)
NODE_KERNEL = dict(radius=1, distance=2, connector=0, nbits=10, dense=False, parallel=False)
