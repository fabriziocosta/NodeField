"""Visualization and lightweight analysis helpers used by demos."""

from __future__ import annotations

import hashlib
import math

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
try:
    from abstractgraph_graphicalizer.chem import draw_molecules
except ModuleNotFoundError:  # pragma: no cover - depends on optional chemistry extra
    draw_molecules = None

try:
    from IPython.display import display
except Exception:  # pragma: no cover
    def display(obj):  # type: ignore
        print(obj)


def sample_positive_endpoint_pair(graphs, targets):
    positive_indices = np.flatnonzero(np.asarray(targets) != 0)
    if positive_indices.size < 2:
        raise RuntimeError("Need at least two positive training graphs for interpolation.")
    selected_indices = np.random.choice(positive_indices, size=2, replace=False)
    selected_targets = [targets[int(idx)] for idx in selected_indices]
    return (
        selected_indices.tolist(),
        selected_targets,
        graphs[int(selected_indices[0])],
        graphs[int(selected_indices[1])],
    )


def show_molecules(graphs, n=12, title=None, legends=None, *, n_graphs_per_line=7, return_figure=False):
    graph_list = list(graphs)[:n]
    if title:
        print(title)
    if not graph_list:
        print("No graphs to display.")
        return None
    if draw_molecules is None:
        raise ModuleNotFoundError(
            "show_molecules requires the optional chemistry extra. "
            "Install nodefield[chem] or nodefield[full]."
        )
    figure = draw_molecules(graph_list, titles=legends, n_graphs_per_line=n_graphs_per_line)
    if return_figure:
        return figure
    return None


def offset_neg_graphs(graphs, targets, offset=10):
    out_graphs = []
    for graph, target in zip(graphs, targets):
        graph_copy = graph.copy()
        if target == 0:
            for u in graph_copy.nodes():
                graph_copy.nodes[u]["label"] += offset
        out_graphs.append(graph_copy)
    return out_graphs, targets


def select_pos_neg(sampled_graphs, sampled_targets, n_lines=3, n_graphs_per_line=12):
    cap = n_graphs_per_line * n_lines
    pos_graphs = [g for g, t in zip(sampled_graphs, sampled_targets) if t == 1][:cap]
    neg_graphs = [g for g, t in zip(sampled_graphs, sampled_targets) if t != 1][:cap]
    return pos_graphs, neg_graphs


def plot_sample(
    sampled_graphs,
    sampled_targets,
    haystack=None,
    n_lines=3,
    n_graphs_per_line=12,
    compute_is_valid_fn=None,
):
    pos_graphs, neg_graphs = select_pos_neg(
        sampled_graphs,
        sampled_targets,
        n_lines=n_lines,
        n_graphs_per_line=n_graphs_per_line,
    )
    gs = pos_graphs + neg_graphs
    if haystack is not None:
        if compute_is_valid_fn is None:
            raise ValueError("compute_is_valid_fn is required when haystack is provided.")
        validity = list(compute_is_valid_fn(pos_graphs, haystack)) + list(compute_is_valid_fn(neg_graphs, haystack))
        titles = [f"valid={bool(value)}" for value in validity]
        plot_networkx_graphs(gs, n_cols=n_graphs_per_line, titles=titles)
    else:
        plot_networkx_graphs(gs, n_cols=n_graphs_per_line)


def infer_display_mode(graphs):
    if not graphs:
        return "not_molecule"
    atom_symbols = {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Br", "I",
    }
    for graph in graphs[:20]:
        graph_meta = getattr(graph, "graph", {})
        if any(key in graph_meta for key in ("smiles", "mol", "molecule", "inchi")):
            return "molecule"
        for _, attrs in graph.nodes(data=True):
            if "symbol" in attrs or "atomic_num" in attrs or "atom" in attrs:
                return "molecule"
            label = attrs.get("label")
            if isinstance(label, str) and label in atom_symbols:
                return "molecule"
    return "not_molecule"


def plot_networkx_graphs(
    graphs,
    cmap="tab20",
    light=0.4,
    size=4,
    n_cols=None,
    show_label=True,
    color_offset=200,
    mode="not_molecule",
    titles=None,
    node_label_colors=None,
    node_size=300,
    node_edgecolors="black",
    node_linewidths=2,
    edge_width=2,
    label_font_size=None,
    title_font_size=None,
    layout="kamada_kawai",
):
    if mode == "molecule":
        if draw_molecules is None:
            raise ModuleNotFoundError(
                "Molecule rendering requires the optional chemistry extra. "
                "Install nodefield[chem] or nodefield[full]."
            )
        draw_molecules(graphs, n_graphs_per_line=max(1, n_cols or len(graphs)))
        return
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    n_graphs = len(graphs)
    if n_graphs == 0:
        print("No graphs to display.")
        return
    if titles is not None and len(titles) != n_graphs:
        raise ValueError(f"titles must align with graphs (got {len(titles)} titles for {n_graphs} graphs).")
    if n_cols is None:
        n_cols = n_graphs
    n_rows = math.ceil(n_graphs / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(size * n_cols, size * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = list(axes.flatten())
    else:
        axes = axes.flatten()

    def get_color_for_label(label):
        if node_label_colors is not None:
            if label in node_label_colors:
                return node_label_colors[label]
            label_key = str(label)
            if label_key in node_label_colors:
                return node_label_colors[label_key]
        hash_val = hashlib.md5(str(label).encode("utf-8")).hexdigest()
        numeric_hash = int(hash_val, 16) + color_offset
        normalized = (numeric_hash % 1000) / 999.0
        base_color = cmap(normalized)
        lightened = tuple((1 - light) * base_color[i] + light for i in range(3))
        if len(base_color) == 4:
            lightened += (base_color[3],)
        return lightened

    def get_layout(graph):
        if callable(layout):
            return layout(graph)
        if layout == "spring":
            return nx.spring_layout(graph)
        if layout == "circular":
            return nx.circular_layout(graph)
        if layout == "shell":
            return nx.shell_layout(graph)
        return nx.kamada_kawai_layout(graph)

    for i, graph in enumerate(graphs):
        ax = axes[i]
        ax.axis("off")
        if titles is not None:
            ax.set_title(str(titles[i]), fontsize=title_font_size)
        pos = get_layout(graph)
        node_colors = []
        labels = {}
        for node in graph.nodes():
            label = graph.nodes[node].get("label", "")
            node_colors.append(get_color_for_label(label))
            labels[node] = str(label)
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
            label_kwargs = {"labels": labels, "ax": ax}
            if label_font_size is not None:
                label_kwargs["font_size"] = label_font_size
            nx.draw_networkx_labels(graph, pos, **label_kwargs)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.show()






def graph_label_histogram(graph, label_classes):
    hist = np.zeros(len(label_classes), dtype=float)
    class_to_idx = {label: idx for idx, label in enumerate(label_classes)}
    for _, data in graph.nodes(data=True):
        label = data.get("label")
        if label in class_to_idx:
            hist[class_to_idx[label]] += 1.0
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist




def plot_label_histogram_alignment(summary):
    label_classes = summary["label_classes"]
    mean_conditioning = summary["mean_conditioning"]
    mean_generated = summary["mean_generated"]
    mean_abs_diff = summary["mean_abs_diff"]
    mean_diff = summary["mean_diff"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    x = np.arange(len(label_classes))
    width = 0.38
    axes[0].bar(x - width / 2, mean_conditioning, width, label="conditioning")
    axes[0].bar(x + width / 2, mean_generated, width, label="generated")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(label_classes, rotation=45, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Average label histogram")
    axes[0].legend()
    axes[1].bar(x, mean_abs_diff, color="tomato")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(label_classes, rotation=45, ha="right")
    axes[1].set_ylim(0, max(0.05, mean_abs_diff.max() * 1.2))
    axes[1].set_title("Average absolute histogram difference")
    axes[2].bar(x, mean_diff, color=["seagreen" if v >= 0 else "firebrick" for v in mean_diff])
    axes[2].axhline(0, color="black", linewidth=1)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(label_classes, rotation=45, ha="right")
    axes[2].set_title("Signed histogram bias")
    plt.tight_layout()
    plt.show()




def _normalized_counter(values):
    series = pd.Series(list(values), dtype=object)
    if len(series) == 0:
        return pd.Series(dtype=float)
    counts = series.value_counts(dropna=False).sort_index(key=lambda idx: idx.map(str))
    return counts / counts.sum()


def _collect_graph_statistics(graphs):
    node_counts = [graph.number_of_nodes() for graph in graphs]
    edge_counts = [graph.number_of_edges() for graph in graphs]
    node_labels = [attrs.get("label") for graph in graphs for _, attrs in graph.nodes(data=True)]
    edge_labels = [attrs.get("label") for graph in graphs for _, _, attrs in graph.edges(data=True)]
    return {
        "node_count": _normalized_counter(node_counts),
        "edge_count": _normalized_counter(edge_counts),
        "atom_label": _normalized_counter(node_labels),
        "bond_label": _normalized_counter(edge_labels),
    }


def _compare_distribution(real_dist, generated_dist, metric_name):
    support = real_dist.index.union(generated_dist.index)
    real_aligned = real_dist.reindex(support, fill_value=0.0)
    generated_aligned = generated_dist.reindex(support, fill_value=0.0)
    comparison = pd.DataFrame({"real": real_aligned, "generated": generated_aligned})
    comparison["abs_diff"] = (comparison["generated"] - comparison["real"]).abs()
    tv_distance = 0.5 * comparison["abs_diff"].sum()
    print(f"{metric_name}: TV distance = {tv_distance:.4f}")
    return comparison.sort_index(key=lambda idx: idx.map(str)), tv_distance




def _median_iqr(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.nan, np.nan, np.nan
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return q1, med, q3


def plot_similarity_distribution_with_iqr(sim_high, sim_low, target_high, target_low):
    q1_high, med_high, q3_high = _median_iqr(sim_high)
    q1_low, med_low, q3_low = _median_iqr(sim_low)
    labels = [f"desired_target={target_high}", f"desired_target={target_low}"]
    medians = np.array([med_high, med_low], dtype=float)
    lower = medians - np.array([q1_high, q1_low], dtype=float)
    upper = np.array([q3_high, q3_low], dtype=float) - medians
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, medians, color=["#4C78A8", "#F58518"], alpha=0.85)
    ax.errorbar(
        x,
        medians,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="black",
        capsize=8,
        linewidth=1.6,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Cosine Similarity To Hidden Target")
    ax.set_title("Generated Similarity Distributions (Median With IQR Whiskers)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.show()
    print(f"{labels[0]} -> n={len(sim_high)}, median={med_high:.4f}, q1={q1_high:.4f}, q3={q3_high:.4f}")
    print(f"{labels[1]} -> n={len(sim_low)}, median={med_low:.4f}, q1={q1_low:.4f}, q3={q3_low:.4f}")
    if len(sim_high) and len(sim_low):
        print(f"median(high) - median(low) = {med_high - med_low:.4f}")
    return {
        "high": {"n": len(sim_high), "q1": q1_high, "median": med_high, "q3": q3_high},
        "low": {"n": len(sim_low), "q1": q1_low, "median": med_low, "q3": q3_low},
        "median_delta": med_high - med_low if len(sim_high) and len(sim_low) else np.nan,
    }
