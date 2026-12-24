"""Readable tables and visualizations for the measured Graph Atlas experiment."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from nodefield.experiments.shared.reencoding_nsppk_experiment import (
    graph_atlas,
    graph_from_edges,
    triangles,
)


METHODS = ("initial", "legacy", "optimized", "cached", "steered", "steered_cached")
NAMES = {"initial": "Initial ILP", "legacy": "Legacy", "optimized": "Modular",
         "cached": "Modular + cache", "steered": "Conditioned",
         "steered_cached": "Conditioned + cache"}
COLORS = {"initial": "#b9c2cd", "legacy": "#8a9aab", "optimized": "#4777ad",
          "cached": "#2c8c88", "steered": "#e3934d", "steered_cached": "#b95d36"}


def load_results(directory):
    """Load the archived same-draw rows and split metadata."""
    directory = Path(directory)
    payloads = [json.loads(p.read_text()) for p in sorted(directory.glob("nsppk-seed-*.json"))]
    if not payloads:
        raise FileNotFoundError(f"No measured seed outputs in {directory}")
    return pd.DataFrame([row for d in payloads for row in d["rows"]]), [d["metadata"] for d in payloads]


def summarize(rows):
    data = rows.copy()
    data["condition_exact"] = (
        data.valid & (data.triangles == data.requested_triangles)
    ).astype(float)
    data["triangle_absolute_error"] = (data.triangles - data.requested_triangles).abs()
    return (
        data.groupby(["task", "method"], sort=False)
        .agg(samples=("sample", "size"), valid=("valid", "mean"),
             exact_condition=("condition_exact", "mean"), triangle_mae=("triangle_absolute_error", "mean"),
             exact_graph=("exact", "mean"), novel=("novel", "mean"),
             node_mse=("node_mse", "mean"), oracle_gap=("objective_gap", "mean"),
             evaluations=("evaluations", "mean"), actual_encodes=("actual_encodes", "mean"),
             search_seconds=("search_seconds_per_sample", "mean"))
        .reset_index()
    )


def plot_conditioning(rows):
    """Show achieved triangle count distributions, not only their means."""
    data = rows[rows.task == "generated"]
    methods = ["initial", "cached", "steered_cached"]
    fig, axes = plt.subplots(1, len(methods), figsize=(12, 4.4), layout="constrained",
                             sharex=True, sharey=True)
    levels = np.arange(5)
    for ax, method in zip(axes, methods):
        d = data[data.method == method]
        table = np.zeros((5, 5))
        for req in levels:
            group = d[d.requested_triangles == req]
            for observed in levels:
                table[observed, req] = (group.triangles == observed).sum() / max(1, len(group))
        image = ax.imshow(table, cmap="Blues", vmin=0., vmax=1., origin="lower")
        for i in levels:
            for j in levels:
                val = table[i, j]
                ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                        color="white" if val > .55 else "#17324b", fontsize=9)
        ax.set_xticks(levels)
        ax.set_yticks(levels)
        ax.set_title(NAMES[method])
        ax.set_xlabel("Requested triangles")
    axes[0].set_ylabel("Achieved triangles")
    fig.colorbar(image, ax=axes, shrink=.75, label="Fraction of draws")
    fig.suptitle("NSPPK Graph Atlas: same generated proposals, different reconstruction")
    return fig


def _draw_graph(ax, graph, title):
    if graph is None:
        ax.text(.5, .5, "No valid graph", ha="center", va="center", transform=ax.transAxes)
    else:
        pos = nx.kamada_kawai_layout(graph)
        participation = nx.triangles(graph)
        nx.draw_networkx_edges(graph, pos, ax=ax, width=1.5, edge_color="#85909b")
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=185,
                               node_color=["#cc7449" if participation[v] else "#487ba8" for v in graph],
                               edgecolors="white", linewidths=.8)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def plot_examples(rows, metadata):
    """Predetermined first draw per target, not cherry-picked success cases."""
    seed = min(m["seed"] for m in metadata)
    train_ids = next(m["train_ids"] for m in metadata if m["seed"] == seed)
    pool = graph_atlas()
    d = rows[(rows.task == "generated") & (rows.seed == seed)]
    fig, axes = plt.subplots(4, 5, figsize=(12.5, 9.7), layout="constrained")
    for target in range(5):
        exemplars = sorted(i for i in train_ids if pool[i].number_of_edges() == 9 and triangles(pool[i]) == target)
        exemplar = pool[exemplars[0]] if exemplars else None
        _draw_graph(axes[0, target], exemplar, f"Train exemplar | {target} triangles")
        sample = int(d.loc[d.requested_triangles == target, "sample"].min())
        for row, method in enumerate(("initial", "cached", "steered_cached"), start=1):
            result = d[(d["sample"] == sample) & (d.method == method)].iloc[0]
            graph = graph_from_edges(result.edges) if result.valid else None
            count = int(result.triangles) if result.valid else "–"
            _draw_graph(axes[row, target], graph, f"{NAMES[method]} | {count}")
    fig.suptitle(f"Graph Atlas | first generated draw per requested count, seed {seed}\n"
                 "Orange nodes participate in at least one triangle; all graphs have 7 vertices and 9 edges")
    return fig


def plot_reconstruction(rows):
    s = summarize(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    methods = list(METHODS)
    idx = np.arange(len(methods))
    for ax, task in zip(axes, ("heldout_clean", "heldout_noisy")):
        d = s[s.task == task].set_index("method").reindex(methods)
        bars = ax.bar(idx, d.exact_graph.astype(float) * 100,
                      color=[COLORS[m] for m in methods])
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=3)
        ax.set_ylim(0, 110)
        ax.set_xticks(idx, [NAMES[m] for m in methods], rotation=35, ha="right")
        ax.set_title("Known held-out vectors" if task == "heldout_clean" else "Known held-out vectors + noise")
        ax.set_ylabel("Exact graph isomorphism (%)")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Inverse problem diagnostics (not generated samples)")
    return fig


def plot_search_cost(rows):
    s = summarize(rows)
    d = s[(s.task == "generated") & (s.method != "initial")].set_index("method")
    methods = [m for m in METHODS if m in d.index]
    d = d.reindex(methods)
    idx = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    axes[0].bar(idx - .18, d.evaluations, width=.36, color="#8b9bb0", label="Candidate evaluations")
    axes[0].bar(idx + .18, d.actual_encodes, width=.36, color="#267e83", label="Physical encoder calls (graphs)")
    axes[0].legend(fontsize=9)
    axes[0].set_ylabel("Mean per graph")
    axes[1].bar(idx, d.search_seconds, color=[COLORS[m] for m in methods])
    axes[1].set_ylabel("Mean seconds per graph")
    for ax in axes:
        ax.set_xticks(idx, [NAMES[m] for m in methods], rotation=35, ha="right")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Reconstruction cost on frozen NodeField draws (budget 300)")
    return fig


def plot_cache(cache_rows):
    frame = pd.DataFrame(cache_rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for scenario, color, marker in (("repeated", "#267e83", "o"), ("unique", "#7a8290", "s")):
        d = frame[frame.scenario == scenario]
        grouped = d.groupby("nodes")
        x = list(grouped.groups)
        field = "cpu_speedup" if "cpu_speedup" in d else "speedup"
        q = grouped[field].median()
        axes[0].plot(x, q, color=color, marker=marker, label=scenario)
        axes[0].scatter(d.nodes, d[field], color=color, alpha=.35, s=25)
        rate = (d.encoded/d.requested).groupby(d.nodes).mean()
        axes[1].plot(x, rate * 100, color=color, marker=marker, label=scenario)
    axes[0].axhline(1., color="#657281", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Plain / cache CPU time")
    axes[1].set_ylabel("Actual encodings (% of requests)")
    axes[1].set_ylim(0, 110)
    for ax in axes:
        ax.set_xlabel("Graph size (vertices)")
        ax.set_xticks([7, 12, 24])
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("NSPPK encoder cache: repeated permutations vs unique structures")
    return fig
