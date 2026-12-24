"""Synthetic dataset builders."""

import json
import math
import random
from pathlib import Path

import networkx as nx
import numpy as np
from toolz import curry

from nodefield.utils.naming_utils import sanitize_model_token
from nodefield.domains.artificial.primitives import make_graph_generator


def _normalize_hash_value(value):
    if isinstance(value, np.ndarray):
        return tuple(_normalize_hash_value(item) for item in value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_hash_value(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _normalize_hash_value(val)) for key, val in value.items()))
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def _graph_hash(graph):
    hashed_graph = nx.Graph()
    hashed_graph.add_nodes_from(graph.nodes())
    hashed_graph.add_edges_from(graph.edges())

    for node, attrs in graph.nodes(data=True):
        hashed_graph.nodes[node]["_dedupe_label"] = repr(
            tuple(sorted((key, _normalize_hash_value(val)) for key, val in attrs.items()))
        )
    for u, v, attrs in graph.edges(data=True):
        hashed_graph.edges[u, v]["_dedupe_label"] = repr(
            tuple(sorted((key, _normalize_hash_value(val)) for key, val in attrs.items()))
        )
    return nx.weisfeiler_lehman_graph_hash(
        hashed_graph,
        node_attr="_dedupe_label",
        edge_attr="_dedupe_label",
    )


class _FallbackGraphHashDeduper:
    def __init__(self):
        self._seen_hashes = set()

    def fit_filter(self, graphs):
        self._seen_hashes = set()
        return self.filter(graphs)

    def filter(self, graphs):
        unique_graphs = []
        for graph in graphs:
            graph_key = _graph_hash(graph)
            if graph_key in self._seen_hashes:
                continue
            self._seen_hashes.add(graph_key)
            unique_graphs.append(graph)
        return unique_graphs


def _make_duplicate_detection_estimator():
    try:
        from abstractgraph.hashing import GraphHashDeduper
    except ImportError as exc:
        GraphHashDeduper = _FallbackGraphHashDeduper
    return GraphHashDeduper()


class AttributeGenerator(object):
    def __init__(self, data_mtx, targets):
        self.target_classes = sorted(list(set(targets)))
        self.num_classes = len(self.target_classes)
        self.attributes = [data_mtx[[i for i, y in enumerate(targets) if y == t]] for t in self.target_classes]

    def transform(self, class_seq):
        attribute_list = []
        for y in class_seq:
            attributes = self.attributes[y]
            idx = np.random.randint(len(attributes))
            attribute_list.append(attributes[idx].flatten())
        return attribute_list


@curry
def make_graph(graph_generator, alphabet_size, attribute_generator):
    graph = graph_generator
    nx.set_edge_attributes(graph, "-", "label")

    if attribute_generator is not None:
        num_classes = attribute_generator.num_classes
    else:
        num_classes = alphabet_size

    labels = np.random.randint(num_classes, size=nx.number_of_nodes(graph))
    labels_dict = {node_idx: label for node_idx, label in enumerate(labels)}
    nx.set_node_attributes(graph, labels_dict, "true_label")

    labels_dict = {node_idx: label % alphabet_size for node_idx, label in enumerate(labels)}
    nx.set_node_attributes(graph, labels_dict, "label")

    if attribute_generator is not None:
        attributes = attribute_generator.transform(labels)
        attributes_dict = {node_idx: attribute for node_idx, attribute in enumerate(attributes)}
        nx.set_node_attributes(graph, attributes_dict, "vec")
    return graph.copy()


class ArtificialGraphConstructor(object):
    def __init__(self, graph_type="cycle", instance_size=4, alphabet_size=3, attribute_generator=None):
        self.graph_type = graph_type
        self.instance_size = instance_size
        self.alphabet_size = alphabet_size
        self.attribute_generator = attribute_generator
        self.graph_generator = make_graph_generator(graph_type, instance_size)

    def sample(self, n_samples=1):
        samples = [
            make_graph(self.graph_generator, self.alphabet_size, self.attribute_generator)
            for _ in range(n_samples)
        ]
        if n_samples == 1:
            return samples[0]
        return samples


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


def _sample_int_parameter(value, rng, name, *, minimum=None, valid_values=None):
    """Resolve either a fixed integer or an inclusive integer range."""
    if isinstance(value, list):
        value = tuple(value)

    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f"{name} range must be a 2-tuple: (min, max).")
        low, high = value
        if not isinstance(low, int) or not isinstance(high, int):
            raise TypeError(f"{name} range bounds must be integers.")
        if high < low:
            raise ValueError(f"{name} range max must be >= min.")
        candidates = list(range(low, high + 1))
        if minimum is not None:
            candidates = [candidate for candidate in candidates if candidate >= minimum]
        if valid_values is not None:
            candidates = [candidate for candidate in candidates if valid_values(candidate)]
        if not candidates:
            raise ValueError(f"{name} range {value!r} contains no valid values.")
        return rng.choice(candidates)

    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or a 2-tuple integer range.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    if valid_values is not None and not valid_values(value):
        raise ValueError(f"{name} has invalid value {value!r}.")
    return value


def _max_int_parameter(value):
    if isinstance(value, list):
        value = tuple(value)
    if isinstance(value, tuple):
        return int(value[1])
    return int(value)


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


def _normalize_config_value(value):
    if isinstance(value, tuple):
        return [_normalize_config_value(item) for item in value]
    if isinstance(value, list):
        return [_normalize_config_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_config_value(val) for key, val in value.items()}
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def _dump_simple_yaml(config):
    return "".join(
        f"{key}: {json.dumps(_normalize_config_value(value))}\n"
        for key, value in config.items()
    )


def _load_simple_yaml(path):
    config = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Invalid config line {line_number}: {raw_line!r}")
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Invalid empty config key on line {line_number}.")
        if value == "":
            config[key] = None
            continue
        try:
            config[key] = json.loads(value)
        except json.JSONDecodeError:
            config[key] = value
    return config


def _read_artificial_dataset_config(path):
    try:
        import yaml
    except ImportError:
        return _load_simple_yaml(path)

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("Artificial dataset config file must contain a mapping.")
    return config


def _format_config_crumb(value):
    value = _normalize_config_value(value)
    if isinstance(value, list):
        return "-".join(_format_config_crumb(item) for item in value)
    if isinstance(value, tuple):
        return "-".join(_format_config_crumb(item) for item in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _artificial_dataset_config_stem(config):
    crumbs = [
        "artificial-cycle-path-star",
        f"n{_format_config_crumb(config['num_graphs'])}",
        f"c{_format_config_crumb(config['cycle_length'])}",
        f"p{_format_config_crumb(config['path_length'])}",
        (
            f"r{_format_config_crumb(config['num_rays'])}"
            f"x{_format_config_crumb(config['ray_length'])}"
        ),
    ]
    if config.get("num_cycles", 1) != 1:
        crumbs.insert(3, f"nc{_format_config_crumb(config['num_cycles'])}")
    if config.get("n_iterations", 1) != 1:
        iteration_crumb_index = 4 if config.get("num_cycles", 1) != 1 else 3
        crumbs.insert(iteration_crumb_index, f"ni{_format_config_crumb(config['n_iterations'])}")
    if config.get("node_alphabet_size", 1) != 1:
        crumbs.append(f"na{_format_config_crumb(config['node_alphabet_size'])}")
    if config.get("edge_alphabet_size", 1) != 1:
        crumbs.append(f"ea{_format_config_crumb(config['edge_alphabet_size'])}")
    if config.get("node_alphabet_kind", "int") != "int":
        crumbs.append(f"nl{_format_config_crumb(config['node_alphabet_kind'])}")
    if config.get("edge_alphabet_kind", "int") != "int":
        crumbs.append(f"el{_format_config_crumb(config['edge_alphabet_kind'])}")
    if not bool(config.get("component_specific_alphabets", True)):
        crumbs.append("shared-alphabet")
    return sanitize_model_token("-".join(crumbs))


def _write_artificial_dataset_config(config, directory=None):
    output_dir = Path.cwd() if directory is None else Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{_artificial_dataset_config_stem(config)}.yaml"
    path.write_text(_dump_simple_yaml(config), encoding="utf-8")
    print(f"Saved artificial dataset config: {path.name}")
    return path


def generate_artificial_dataset(
    num_graphs=None,
    cycle_length=None,
    num_cycles=1,
    n_iterations=1,
    path_length=None,
    num_rays=None,
    ray_length=None,
    node_alphabet_size=1,
    edge_alphabet_size=1,
    node_alphabet_kind="int",
    edge_alphabet_kind="int",
    component_specific_alphabets=True,
    seed=None,
    save_config=True,
    save_config_dir=None,
    load_from_file=None,
):
    """Generate cycle -> path -> star-ray artificial NetworkX graphs.

    When ``save_config`` is enabled, configs are written to the current
    directory by default for backwards compatibility. Pass ``save_config_dir``
    to keep generated configs in a dedicated artifact/config directory.
    """

    config = {
        "num_graphs": num_graphs,
        "cycle_length": cycle_length,
        "num_cycles": num_cycles,
        "n_iterations": n_iterations,
        "path_length": path_length,
        "num_rays": num_rays,
        "ray_length": ray_length,
        "node_alphabet_size": node_alphabet_size,
        "edge_alphabet_size": edge_alphabet_size,
        "node_alphabet_kind": node_alphabet_kind,
        "edge_alphabet_kind": edge_alphabet_kind,
        "component_specific_alphabets": component_specific_alphabets,
        "seed": seed,
    }

    if load_from_file is not None:
        loaded_config = {
            key: value
            for key, value in _read_artificial_dataset_config(load_from_file).items()
            if key in _ARTIFICIAL_DATASET_CONFIG_KEYS
        }
        config.update(loaded_config)

    missing_parameters = [
        name
        for name in ("num_graphs", "cycle_length", "path_length", "num_rays", "ray_length")
        if config[name] is None
    ]
    if missing_parameters:
        joined_names = ", ".join(missing_parameters)
        raise TypeError(f"Missing required artificial dataset parameter(s): {joined_names}.")

    num_graphs = config["num_graphs"]
    cycle_length = config["cycle_length"]
    num_cycles = config["num_cycles"]
    n_iterations = config["n_iterations"]
    path_length = config["path_length"]
    num_rays = config["num_rays"]
    ray_length = config["ray_length"]
    node_alphabet_size = config["node_alphabet_size"]
    edge_alphabet_size = config["edge_alphabet_size"]
    node_alphabet_kind = config["node_alphabet_kind"]
    edge_alphabet_kind = config["edge_alphabet_kind"]
    component_specific_alphabets = config["component_specific_alphabets"]
    seed = config["seed"]

    if not isinstance(num_graphs, int) or num_graphs < 0:
        raise ValueError("num_graphs must be a non-negative integer.")
    if not isinstance(n_iterations, int) or n_iterations < 1:
        raise ValueError("n_iterations must be an integer >= 1.")

    if save_config:
        _write_artificial_dataset_config(config, directory=save_config_dir)

    rng = random.Random(seed)
    graphs = []

    for _ in range(num_graphs):
        sampled_node_alphabet_size = _sample_int_parameter(
            node_alphabet_size,
            rng,
            "node_alphabet_size",
            minimum=1,
        )
        sampled_edge_alphabet_size = _sample_int_parameter(
            edge_alphabet_size,
            rng,
            "edge_alphabet_size",
            minimum=1,
        )

        def sample_unit_parameters():
            sampled_num_cycles = _sample_int_parameter(num_cycles, rng, "num_cycles", minimum=0)
            sampled_cycle_length = _sample_int_parameter(
                cycle_length,
                rng,
                "cycle_length",
                minimum=0,
                valid_values=(
                    None
                    if sampled_num_cycles == 0
                    else lambda candidate: candidate == 0 or candidate >= 3
                ),
            )
            if sampled_cycle_length == 0 and sampled_num_cycles > 1:
                raise ValueError("num_cycles must be 1 when cycle_length is 0.")
            return {
                "cycle_length": sampled_cycle_length,
                "num_cycles": sampled_num_cycles,
                "path_length": _sample_int_parameter(path_length, rng, "path_length", minimum=0),
                "num_rays": _sample_int_parameter(num_rays, rng, "num_rays", minimum=0),
                "ray_length": _sample_int_parameter(ray_length, rng, "ray_length", minimum=0),
            }

        pending_unit_parameters = [sample_unit_parameters()]

        def next_unit_parameters():
            if pending_unit_parameters:
                return pending_unit_parameters.pop(0)
            return sample_unit_parameters()

        first_unit_parameters = pending_unit_parameters[0]
        graphs.append(
            generate_cycle_path_star_graph(
                cycle_length=first_unit_parameters["cycle_length"],
                num_cycles=first_unit_parameters["num_cycles"],
                n_iterations=n_iterations,
                path_length=first_unit_parameters["path_length"],
                num_rays=first_unit_parameters["num_rays"],
                ray_length=first_unit_parameters["ray_length"],
                node_alphabet_size=sampled_node_alphabet_size,
                edge_alphabet_size=sampled_edge_alphabet_size,
                node_alphabet_kind=node_alphabet_kind,
                edge_alphabet_kind=edge_alphabet_kind,
                component_specific_alphabets=component_specific_alphabets,
                seed=rng.randint(0, 2**32 - 1),
                _unit_parameter_sampler=next_unit_parameters,
            )
        )

    plot_fn = make_artificial_graph_plotter(
        node_alphabet_size=_max_int_parameter(node_alphabet_size),
        node_alphabet_kind=node_alphabet_kind,
        component_specific_alphabets=component_specific_alphabets,
    )
    return graphs, plot_fn


def link_graphs(graph_source, graph_target, n_link_edges=0):
    n = nx.number_of_nodes(graph_source)
    graph_source_endpoints = np.random.randint(nx.number_of_nodes(graph_source), size=n_link_edges)
    graph_target_endpoints = np.random.randint(nx.number_of_nodes(graph_target), size=n_link_edges)
    graph = nx.disjoint_union(graph_source, graph_target)
    for u, v in graph_source.edges():
        graph.edges[u, v]["true_label"] = "source"
    for u, v in graph_target.edges():
        graph.edges[u + n, v + n]["true_label"] = "destination"
    for s, t in zip(graph_source_endpoints, graph_target_endpoints):
        graph.add_edge(s, t + n, label="-", true_label="joint")
    return graph


def make_graphs(
    graph_generator_target_type,
    graph_generator_context_type,
    target_size,
    context_size,
    alphabet_size,
    attribute_generator,
    n_link_edges,
    num_graphs,
    use_single_target=True,
):
    context_graphs = []
    for _ in range(num_graphs):
        graph_generator = make_graph_generator(graph_generator_context_type, context_size)
        context_graph = make_graph(graph_generator, alphabet_size, attribute_generator)
        context_graphs.append(context_graph.copy())

    if use_single_target:
        graph_generator = make_graph_generator(graph_generator_target_type, target_size)
        target_graph = make_graph(graph_generator, alphabet_size, attribute_generator)
        target_graphs = [target_graph.copy()] * num_graphs
    else:
        target_graphs = []
        for _ in range(num_graphs):
            graph_generator = make_graph_generator(graph_generator_target_type, target_size)
            target_graph = make_graph(graph_generator, alphabet_size, attribute_generator)
            target_graphs.append(target_graph.copy())

    graphs = [
        link_graphs(graph_source=target_graph, graph_target=context_graph, n_link_edges=n_link_edges)
        for target_graph, context_graph in zip(target_graphs, context_graphs)
    ]
    return graphs


def make_graphs_classification_dataset(
    graph_generator_target_type,
    graph_generator_context_type,
    target_size,
    context_size,
    alphabet_size,
    n_link_edges,
    num_graphs,
    attribute_generator=None,
):
    pos_graphs = make_graphs(
        graph_generator_target_type,
        graph_generator_context_type,
        target_size,
        context_size,
        alphabet_size,
        attribute_generator,
        n_link_edges,
        num_graphs,
        use_single_target=True,
    )
    neg_graphs = make_graphs(
        graph_generator_target_type,
        graph_generator_context_type,
        target_size,
        context_size,
        alphabet_size,
        attribute_generator,
        n_link_edges,
        num_graphs,
        use_single_target=False,
    )
    gdde = _make_duplicate_detection_estimator()
    pos_graphs = gdde.fit_filter(pos_graphs)
    neg_graphs = gdde.filter(neg_graphs)
    targets = np.array([1] * len(pos_graphs) + [0] * len(neg_graphs))
    graphs = pos_graphs + neg_graphs
    return graphs, targets, pos_graphs, neg_graphs


def make_two_types_graphs_classification_dataset(
    graph_generator_target_type_pos,
    graph_generator_context_type_pos,
    graph_generator_target_type_neg,
    graph_generator_context_type_neg,
    target_size,
    context_size,
    alphabet_size,
    n_link_edges,
    num_graphs,
    attribute_generator=None,
):
    pos_graphs = make_graphs(
        graph_generator_target_type_pos,
        graph_generator_context_type_pos,
        target_size,
        context_size,
        alphabet_size,
        attribute_generator,
        n_link_edges,
        num_graphs,
        use_single_target=True,
    )
    neg_graphs = make_graphs(
        graph_generator_target_type_neg,
        graph_generator_context_type_neg,
        target_size,
        context_size,
        alphabet_size,
        attribute_generator,
        n_link_edges,
        num_graphs,
        use_single_target=True,
    )
    gdde = _make_duplicate_detection_estimator()
    pos_graphs = gdde.fit_filter(pos_graphs)
    neg_graphs = gdde.filter(neg_graphs)
    targets = np.array([1] * len(pos_graphs) + [0] * len(neg_graphs))
    graphs = pos_graphs + neg_graphs
    return graphs, targets, pos_graphs, neg_graphs


class ArtificialGraphDatasetConstructor(object):
    def __init__(
        self,
        graph_generator_target_type_pos,
        graph_generator_context_type_pos,
        graph_generator_target_type_neg,
        graph_generator_context_type_neg,
        target_size_pos,
        context_size_pos,
        alphabet_size_pos,
        n_link_edges_pos,
        target_size_neg,
        context_size_neg,
        alphabet_size_neg,
        n_link_edges_neg,
        attribute_generator=None,
    ):
        self.graph_generator_target_type_pos = graph_generator_target_type_pos
        self.graph_generator_context_type_pos = graph_generator_context_type_pos
        self.graph_generator_target_type_neg = graph_generator_target_type_neg
        self.graph_generator_context_type_neg = graph_generator_context_type_neg
        self.target_size_pos = target_size_pos
        self.context_size_pos = context_size_pos
        self.alphabet_size_pos = alphabet_size_pos
        self.n_link_edges_pos = n_link_edges_pos
        self.target_size_neg = target_size_neg
        self.context_size_neg = context_size_neg
        self.alphabet_size_neg = alphabet_size_neg
        self.n_link_edges_neg = n_link_edges_neg
        self.attribute_generator = attribute_generator

    def get_graph_types(self):
        return ["path", "tree", "cycle", "degree", "regular", "dense"]

    def sample(self, n_samples, return_separate_classes=False):
        pos_graphs = make_graphs(
            self.graph_generator_target_type_pos,
            self.graph_generator_context_type_pos,
            self.target_size_pos,
            self.context_size_pos,
            self.alphabet_size_pos,
            self.attribute_generator,
            self.n_link_edges_pos,
            n_samples,
            use_single_target=True,
        )
        neg_graphs = make_graphs(
            self.graph_generator_target_type_neg,
            self.graph_generator_context_type_neg,
            self.target_size_neg,
            self.context_size_neg,
            self.alphabet_size_neg,
            self.attribute_generator,
            self.n_link_edges_neg,
            n_samples,
            use_single_target=True,
        )
        gdde = _make_duplicate_detection_estimator()
        pos_graphs = gdde.fit_filter(pos_graphs)
        neg_graphs = gdde.filter(neg_graphs)
        targets = np.array([1] * len(pos_graphs) + [0] * len(neg_graphs))
        graphs = pos_graphs + neg_graphs
        if return_separate_classes:
            return pos_graphs, neg_graphs
        return graphs, targets


__all__ = [
    "ArtificialGraphConstructor",
    "ArtificialGraphDatasetConstructor",
    "AttributeGenerator",
    "generate_artificial_dataset",
    "generate_cycle_path_star_graph",
    "make_artificial_graph_plotter",
    "link_graphs",
    "make_graph",
    "make_graphs",
    "make_graphs_classification_dataset",
    "make_two_types_graphs_classification_dataset",
]
