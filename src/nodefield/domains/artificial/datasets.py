"""Synthetic dataset builders."""

import json
import math
import random
from pathlib import Path

import networkx as nx
import numpy as np
from toolz import curry

from nodefield.utils.naming_utils import sanitize_model_token
















def _make_alphabet(size, kind="int", offset=0):
    if size <= 0:
        raise ValueError("Alphabet size must be >= 1.")

    if kind == "int":
        return list(range(offset, offset + size))

    if kind == "letter":
        if offset + size > 26:
            raise ValueError("Letter alphabet supports at most 26 symbols across all components.")
        return [chr(ord("A") + i) for i in range(offset, offset + size)]

    raise ValueError("kind must be 'int' or 'letter'.")


def _make_component_alphabets(size, kind="int", component_specific_alphabets=True):
    components = ("cycle", "path", "star")
    if not component_specific_alphabets:
        shared_alphabet = _make_alphabet(size, kind)
        return {component: shared_alphabet for component in components}
    return {
        component: _make_alphabet(size, kind, offset=component_index * size)
        for component_index, component in enumerate(components)
    }


_ARTIFICIAL_SECTION_COLOR_RAMPS = {
    "cycle": ("#fee2e2", "#fca5a5", "#dc2626"),
    "path": ("#dbeafe", "#93c5fd", "#2563eb"),
    "star": ("#dcfce7", "#86efac", "#16a34a"),
}


def _hex_to_rgb(color):
    color = color.lstrip("#")
    return tuple(int(color[index:index + 2], 16) for index in (0, 2, 4))


def _rgb_to_hex(rgb):
    return "#" + "".join(f"{max(0, min(255, int(round(channel)))):02x}" for channel in rgb)


def _interpolate_color(left, right, t):
    left_rgb = _hex_to_rgb(left)
    right_rgb = _hex_to_rgb(right)
    return _rgb_to_hex(
        tuple((1.0 - t) * left_channel + t * right_channel for left_channel, right_channel in zip(left_rgb, right_rgb))
    )


def _section_palette(section, size):
    size = int(size)
    if size < 1:
        raise ValueError("node_alphabet_size must be >= 1.")
    ramp = _ARTIFICIAL_SECTION_COLOR_RAMPS[section]
    if size == 1:
        return [ramp[-1]]
    if size == 2:
        return [ramp[0], ramp[-1]]
    if size == 3:
        return list(ramp)
    colors = []
    for idx in range(size):
        t = idx / float(size - 1)
        if t <= 0.5:
            colors.append(_interpolate_color(ramp[0], ramp[1], t * 2.0))
        else:
            colors.append(_interpolate_color(ramp[1], ramp[2], (t - 0.5) * 2.0))
    return colors


def artificial_node_label_colors(
    node_alphabet_size,
    *,
    node_alphabet_kind="int",
    component_specific_alphabets=True,
):
    """Return fixed red/blue/green label colors for artificial cycle/path/star graphs."""
    size = int(node_alphabet_size)
    alphabets = _make_component_alphabets(
        size,
        node_alphabet_kind,
        component_specific_alphabets=component_specific_alphabets,
    )
    colors = {}
    for section in ("cycle", "path", "star"):
        for label, color in zip(alphabets[section], _section_palette(section, size)):
            colors[label] = color
    return colors


def make_artificial_graph_plotter(
    node_alphabet_size,
    *,
    node_alphabet_kind="int",
    component_specific_alphabets=True,
):
    """Build a plot function with fixed red/blue/green artificial-section colors."""
    node_label_colors = artificial_node_label_colors(
        node_alphabet_size,
        node_alphabet_kind=node_alphabet_kind,
        component_specific_alphabets=component_specific_alphabets,
    )

    def _layout(graph, layout):
        if callable(layout):
            return layout(graph)
        if layout == "spring":
            return nx.spring_layout(graph)
        if layout == "circular":
            return nx.circular_layout(graph)
        if layout == "shell":
            return nx.shell_layout(graph)
        return nx.kamada_kawai_layout(graph)

    def _draw_single_graph(
        graph,
        *,
        ax=None,
        size=4,
        title=None,
        layout="kamada_kawai",
        show_label=True,
        node_size=300,
        node_edgecolors="black",
        node_linewidths=2,
        edge_width=2,
        label_font_size=8,
        title_font_size=9,
        **kwargs,
    ):
        del kwargs
        import matplotlib.pyplot as plt

        fig = None
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(float(size), float(size)))
        ax.axis("off")
        if title is not None:
            ax.set_title(str(title), fontsize=title_font_size)
        if graph is None:
            ax.text(0.5, 0.5, "None", ha="center", va="center")
            return fig
        if graph.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "empty", ha="center", va="center")
            return fig
        pos = _layout(graph, layout)
        labels = {}
        node_colors = []
        for node, attrs in graph.nodes(data=True):
            label = attrs.get("label", "")
            labels[node] = str(label)
            node_colors.append(node_label_colors.get(label, "#d1d5db"))
        nx.draw_networkx_edges(graph, pos, width=edge_width, ax=ax)
        nx.draw_networkx_nodes(
            graph,
            pos,
            ax=ax,
            node_color=node_colors,
            edgecolors=node_edgecolors,
            linewidths=node_linewidths,
            node_size=node_size,
        )
        if show_label:
            nx.draw_networkx_labels(graph, pos, labels=labels, font_size=label_font_size, ax=ax)
        return fig

    def plot_artificial_graphs(
        graph_or_graphs=None,
        *,
        n_cols=None,
        titles=None,
        size=4,
        **kwargs,
    ):
        """Plot one graph or a graph list with fixed artificial-section colors."""
        import matplotlib.pyplot as plt

        if graph_or_graphs is None and "graph" in kwargs:
            graph_or_graphs = kwargs.pop("graph")
        if isinstance(graph_or_graphs, nx.Graph) or graph_or_graphs is None:
            return _draw_single_graph(graph_or_graphs, size=size, **kwargs)

        graph_list = list(graph_or_graphs)
        if not graph_list:
            print("No graphs to display.")
            return None
        if titles is not None and len(titles) != len(graph_list):
            raise ValueError(
                f"titles must align with graphs (got {len(titles)} titles for {len(graph_list)} graphs)."
            )
        if n_cols is None:
            n_cols = len(graph_list)
        n_cols = max(1, int(n_cols))
        n_rows = int(math.ceil(len(graph_list) / float(n_cols)))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(float(size) * n_cols, float(size) * n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        else:
            axes = list(np.asarray(axes).flatten())
        for idx, graph in enumerate(graph_list):
            title = None if titles is None else titles[idx]
            _draw_single_graph(graph, ax=axes[idx], title=title, **kwargs)
        for ax in axes[len(graph_list):]:
            ax.axis("off")
        fig.tight_layout()
        return fig

    plot_artificial_graphs.node_label_colors = node_label_colors
    plot_artificial_graphs.plot_kwargs = {
        "size": 4,
        "show_label": True,
        "node_size": 300,
        "node_linewidths": 2,
        "edge_width": 2,
    }
    return plot_artificial_graphs


def generate_cycle_path_star_graph(
    cycle_length,
    path_length,
    num_rays,
    ray_length,
    num_cycles=1,
    n_iterations=1,
    node_alphabet_size=1,
    edge_alphabet_size=1,
    node_alphabet_kind="int",
    edge_alphabet_kind="int",
    component_specific_alphabets=True,
    seed=None,
    _unit_parameter_sampler=None,
):
    """Generate one connected iterative cycle -> path -> star-ray NetworkX graph."""

    if not isinstance(n_iterations, int) or n_iterations < 1:
        raise ValueError("n_iterations must be an integer >= 1.")

    def validate_unit_parameters(params):
        if (
            params["cycle_length"] < 0
            or params["path_length"] < 0
            or params["num_rays"] < 0
            or params["ray_length"] < 0
        ):
            raise ValueError("Structural parameters must be non-negative.")
        if not isinstance(params["num_cycles"], int) or params["num_cycles"] < 0:
            raise ValueError("num_cycles must be an integer >= 0.")
        if params["num_cycles"] == 0 and params["path_length"] == 0 and params["num_rays"] == 0:
            raise ValueError("At least one of num_cycles, path_length, or num_rays must be positive.")
        if params["cycle_length"] == 0 and params["num_cycles"] > 1:
            raise ValueError("num_cycles must be 1 when cycle_length is 0.")

    fixed_unit_parameters = {
        "cycle_length": cycle_length,
        "num_cycles": num_cycles,
        "path_length": path_length,
        "num_rays": num_rays,
        "ray_length": ray_length,
    }
    if _unit_parameter_sampler is None:
        validate_unit_parameters(fixed_unit_parameters)

    rng = random.Random(seed)
    node_labels_by_component = _make_component_alphabets(
        node_alphabet_size,
        node_alphabet_kind,
        component_specific_alphabets=component_specific_alphabets,
    )
    edge_labels_by_component = _make_component_alphabets(
        edge_alphabet_size,
        edge_alphabet_kind,
        component_specific_alphabets=component_specific_alphabets,
    )

    graph = nx.Graph()
    next_node = 0

    def assign_node_label(node, component):
        graph.nodes[node]["label"] = rng.choice(node_labels_by_component[component])
        graph.nodes[node]["label_component"] = component

    def add_node(role, component):
        nonlocal next_node
        node = next_node
        next_node += 1
        graph.add_node(node, role=role)
        assign_node_label(node, component)
        return node

    def add_edge(u, v, role, component):
        graph.add_edge(
            u,
            v,
            label=rng.choice(edge_labels_by_component[component]),
            role=role,
            label_component=component,
        )

    iteration_parameters = []

    def add_cycle_path_star_unit(attach_to=None):
        params = dict(_unit_parameter_sampler() if _unit_parameter_sampler is not None else fixed_unit_parameters)
        validate_unit_parameters(params)
        iteration_parameters.append(params)

        unit_cycle_length = params["cycle_length"]
        unit_num_cycles = params["num_cycles"]
        unit_path_length = params["path_length"]
        unit_num_rays = params["num_rays"]
        unit_ray_length = params["ray_length"]

        current = None
        if unit_num_cycles > 0:
            if unit_cycle_length == 0:
                cycle_nodes = [add_node("cycle_anchor", "cycle")]
            elif unit_cycle_length < 3:
                raise ValueError("cycle_length must be 0 or >= 3 for a simple cycle.")
            else:
                cycle_nodes = [add_node("cycle", "cycle") for _ in range(unit_cycle_length)]
                for i in range(unit_cycle_length):
                    add_edge(cycle_nodes[i], cycle_nodes[(i + 1) % unit_cycle_length], "cycle", "cycle")
                previous_cycle_nodes = cycle_nodes
                for _ in range(1, unit_num_cycles):
                    shared_edge_idx = rng.randrange(unit_cycle_length)
                    shared_u = previous_cycle_nodes[shared_edge_idx]
                    shared_v = previous_cycle_nodes[(shared_edge_idx + 1) % unit_cycle_length]
                    new_cycle_nodes = [shared_u, shared_v]
                    new_cycle_nodes.extend(add_node("cycle", "cycle") for _ in range(unit_cycle_length - 2))
                    for i in range(1, unit_cycle_length):
                        add_edge(new_cycle_nodes[i], new_cycle_nodes[(i + 1) % unit_cycle_length], "cycle", "cycle")
                    previous_cycle_nodes = new_cycle_nodes

            current = rng.choice(cycle_nodes)
            graph.nodes[current]["role"] = "cycle_anchor"
            if attach_to is not None:
                add_edge(attach_to, current, "iteration_link", "cycle")

        for _ in range(unit_path_length):
            new_node = add_node("path", "path")
            if current is not None:
                add_edge(current, new_node, "path", "path")
            elif attach_to is not None:
                add_edge(attach_to, new_node, "iteration_link", "path")
            current = new_node

        ray_endpoints = []
        if unit_num_rays > 0:
            hub = add_node("star_hub", "star")
            if current is not None:
                add_edge(current, hub, "star_ray", "star")
            elif attach_to is not None:
                add_edge(attach_to, hub, "iteration_link", "star")

            for ray_id in range(unit_num_rays):
                current = hub
                for step in range(unit_ray_length):
                    role = f"ray_{ray_id}_node"
                    if step == unit_ray_length - 1:
                        role = f"ray_{ray_id}_leaf"
                    new_node = add_node(role, "star")
                    add_edge(current, new_node, "star_ray", "star")
                    current = new_node
                ray_endpoints.append(current)
        return ray_endpoints

    frontier = [None]
    for _ in range(n_iterations):
        next_frontier = []
        for attach_to in frontier:
            next_frontier.extend(add_cycle_path_star_unit(attach_to=attach_to))
        frontier = next_frontier
        if not frontier:
            break

    graph.graph["metadata"] = {
        "cycle_length": cycle_length,
        "num_cycles": num_cycles,
        "n_iterations": n_iterations,
        "path_length": path_length,
        "num_rays": num_rays,
        "ray_length": ray_length,
        "iteration_parameters": iteration_parameters,
        "node_alphabet_size": node_alphabet_size,
        "edge_alphabet_size": edge_alphabet_size,
        "component_specific_alphabets": component_specific_alphabets,
        "node_alphabets_by_component": node_labels_by_component,
        "edge_alphabets_by_component": edge_labels_by_component,
    }

    assert nx.is_connected(graph)
    return graph






_ARTIFICIAL_DATASET_CONFIG_KEYS = (
    "num_graphs",
    "cycle_length",
    "num_cycles",
    "n_iterations",
    "path_length",
    "num_rays",
    "ray_length",
    "node_alphabet_size",
    "edge_alphabet_size",
    "node_alphabet_kind",
    "edge_alphabet_kind",
    "component_specific_alphabets",
    "seed",
)
