"""Artificial graph visualization for the joint-field notebooks."""
from __future__ import annotations

from typing import Iterable
import networkx as nx
from nodefield.domains.artificial import make_artificial_graph_plotter

def build_artificial_plotter(
    *,
    node_alphabet_size: int = 3,
    node_alphabet_kind: str = "int",
    component_specific_alphabets: bool = True,
):
    """Build the standard artificial graph plotter used by NodeField demos."""
    return make_artificial_graph_plotter(
        node_alphabet_size,
        node_alphabet_kind=node_alphabet_kind,
        component_specific_alphabets=component_specific_alphabets,
    )


def summarize_graphs(graphs: Iterable[nx.Graph]) -> dict[str, list[int]]:
    """Return compact sample diagnostics for a list of generated graphs."""
    graph_list = list(graphs)
    return {
        "node_counts": [graph.number_of_nodes() for graph in graph_list],
        "edge_counts": [graph.number_of_edges() for graph in graph_list],
        "connected_components": [nx.number_connected_components(graph) for graph in graph_list],
    }


def draw_artificial_graphs(
    graphs,
    *,
    n: int | None = None,
    title: str | None = None,
    titles=None,
    n_graphs_per_line: int = 7,
    plotter=None,
):
    """Draw artificial graphs with the same notebook-facing shape as ``draw_graphs``."""
    graph_list = list(graphs or [])
    if n is not None:
        graph_list = graph_list[: int(n)]
    if not graph_list:
        print("No graphs to display.")
        return None
    if titles is None:
        titles = [f"graph {idx}" for idx in range(len(graph_list))]
    if title is not None:
        titles = [f"{title} | {item}" for item in titles]
    if plotter is None:
        plotter = build_artificial_plotter()
    return plotter(
        graph_list,
        n_cols=max(1, min(int(n_graphs_per_line), len(graph_list))),
        titles=titles,
    )


__all__ = ["build_artificial_plotter", "summarize_graphs", "draw_artificial_graphs"]
