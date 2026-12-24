"""Reproducible visual summaries of the paired synthetic re-encoding benchmark."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from nodefield.experiments.shared.reencoding_graph_experiment import FAMILIES, UNSEEN_FAMILY, Request

NAMES = {
    "path": "Path",
    "branching_tree": "Branching tree",
    "star": "Star",
    "short_cycle": "Short cycle",
    "middle_cycle": "Middle cycle*",
    "long_cycle": "Long cycle",
    "ring": "Ring",
    "chord_triangle": "Ring + short chord",
    "chord_open": "Ring + long chord",
}
ORDER = (
    "path", "branching_tree", "star", "short_cycle", "middle_cycle",
    "long_cycle", "ring", "chord_triangle", "chord_open",
)
METHOD_NAMES = {
    "initial": "Initial graph",
    "legacy": "Previous search",
    "modular": "Modular search",
    "legacy_conditioned": "Previous + condition",
    "modular_conditioned": "Modular + condition",
    "modular_uniform": "Modular (uniform moves)",
    "modular_condition_weight4": "Modular (condition weight 4)",
}
COLORS = {
    "initial": "#79869a",
    "legacy": "#996247",
    "modular": "#287a8f",
    "legacy_conditioned": "#cc9e58",
    "modular_conditioned": "#3c8556",
    "modular_uniform": "#8773a7",
    "modular_condition_weight4": "#38592e",
}
FONT = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#243548",
    "axes.titlecolor": "#203043",
    "xtick.color": "#405066",
    "ytick.color": "#405066",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def load_measurements(directory):
    d = Path(directory)
    return (
        pd.read_csv(d / "generation_samples.csv.gz"),
        json.loads((d / "fit_metadata.json").read_text()),
        json.loads((d / "generation_examples.json").read_text()),
        pd.read_csv(d / "scaling.csv"),
        json.loads(gzip.decompress((d / "scaling_examples.json.gz").read_bytes())),
        pd.read_csv(d / "counterfactual.csv"),
        json.loads(gzip.decompress((d / "counterfactual_examples.json.gz").read_bytes())),
    )


def _graph(a):
    a = np.asarray(a)
    if np.any(a < 0):
        return None
    return nx.from_numpy_array(a)


def _layout(g, seed):
    """Readable deterministic layouts, including paths and rings."""
    n = len(g)
    if n < 2:
        return {next(iter(g)): np.zeros(2)}
    degrees = dict(g.degree())
    if nx.is_connected(g) and g.number_of_edges() == n - 1 and max(degrees.values()) <= 2:
        ends = [v for v, d in degrees.items() if d == 1]
        order = nx.shortest_path(g, ends[0], ends[-1])
        return {v: np.array([x, 0.0]) for v, x in zip(order, np.linspace(-1, 1, n))}
    if nx.is_connected(g) and g.number_of_edges() == n and all(d == 2 for d in degrees.values()):
        order = nx.cycle_basis(g)[0]
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return {v: np.array([np.cos(t), np.sin(t)]) for v, t in zip(order, theta)}
    # Kamada–Kawai separates long branches and avoids spring layouts in
    # which adjacent vertices on a long chain can almost overlap.
    pos = nx.kamada_kawai_layout(g)
    xy = np.stack([pos[v] for v in g])
    xy -= xy.mean(0)
    if len(g) > 2:
        _, _, basis = np.linalg.svd(xy, full_matrices=False)
        xy = xy @ basis.T
    xy /= max(float(np.abs(xy).max()), 1e-9)
    return dict(zip(g, xy))


def _draw(ax, a, subtitle="", *, ok=None, seed=14, node_size=100):
    g = _graph(a) if a is not None else None
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="box")
    if g is None:
        ax.text(0.5, 0.5, "Missing graph", ha="center", va="center",
                transform=ax.transAxes, color="#a34f35")
        ax.set_title(subtitle, fontsize=8, color="#984b35")
        return
    # Draw each unlabeled graph independently. The search may reassign node
    # slots, so matching a drawing layout is not evidence of node identity.
    pos = _layout(g, seed)
    xy = np.stack(list(pos.values()))
    spread = np.ptp(xy, axis=0)
    if spread[0] > 2 * max(spread[1], 1e-9):
        # Use the full panel width for elongated trees/chains; a force
        # layout has no metric meaning, so stretching is harmless.
        ax.set_aspect("auto")
    core = set(nx.k_core(g, k=2))
    colors = ["#3283a7" if v in core else "#a8b5c7" for v in g]
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#7a8c99", width=1.05, alpha=0.9)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=node_size,
                           linewidths=0.55, edgecolors="white")
    if ok is not None:
        ax.set_title(subtitle, fontsize=7.8, color="#27623d" if ok else "#a35637")
    else:
        ax.set_title(subtitle, fontsize=8, color="#34465a")
    ax.set_xlim(-1.16, 1.16)
    ax.set_ylim(-1.16, 1.16)


def _stats_label(row):
    if not bool(row.get("valid", True)):
        return "invalid"
    return (
        f"degree {int(row['achieved_degree'])} · core {int(row['achieved_core'])} · "
        f"triangles {int(row['achieved_triangles'])}"
    )


def plot_training_families(fits):
    with plt.rc_context(FONT):
        examples = fits[0]["examples"]
        n = min(x["n"] for x in examples)
        examples = [x for x in examples if x["n"] == n]
        fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.8), layout="constrained")
        fig.suptitle(f"Eight training graph families ({n} vertices)", fontsize=16, fontweight="bold")
        for ax, row in zip(axes.ravel(), examples):
            req = Request(row["family"], n)
            info = req.statistics * np.array([n - 1, n, n])
            _draw(ax, row["adjacency"], node_size=150, subtitle=(
                f"{NAMES[row['family']]}\n"
                f"{req.edge_count} edges · degree {info[0]:.0f} · core {info[1]:.0f}"
                f" · tri {info[2]:.0f}"
            ))
        return fig


def plot_graph_examples(examples, n, *, split="proposal"):
    """Render first draw of every family; no selection by success."""
    methods = ("initial", "modular", "modular_conditioned")
    lookup = {(x["family"], x["method"]): x for x in examples
              if x["n"] == n and x["split"] == split}
    ncols = 4 if split == "clean" else 3
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(len(ORDER), ncols, figsize=(11.5 if split == "clean" else 9.8, 18.2),
                                 layout="constrained")
        fig.suptitle(
            f"{'Held-out reconstruction' if split == 'clean' else 'Conditioned generation'} · "
            f"{n} nodes\nFirst draw for every requested family (including failures)",
            fontsize=14, fontweight="bold",
        )
        for i, family in enumerate(ORDER):
            req = Request(family, n)
            first = lookup[(family, "initial")]
            target = req.statistics * np.array([n - 1, n, n])
            label = f"{NAMES[family]}\nrequested degree {target[0]:.0f}, core {target[1]:.0f}, tri {target[2]:.0f}"
            offset = 0
            if split == "clean":
                _draw(axes[i, 0], first["truth"], label, node_size=95)
                offset = 1
            for j, method in enumerate(methods):
                row = lookup[(family, method)]
                prefix = METHOD_NAMES[method]
                if split != "clean" and j == 0:
                    prefix = label + "\n" + prefix
                _draw(
                    axes[i, j + offset], row["adjacency"],
                    prefix + "\n" + _stats_label(row),
                    ok=bool(row["family_match"]),
                    node_size=80,
                )
        return fig


def high_budget(frame):
    budget = int(frame["budget"].max())
    return frame[(frame.method == "initial") | (frame.budget == budget)].copy()


def quality_summary(frame):
    """Mean over draws and independent training seeds; failures in denominator."""
    f = high_budget(frame)
    return f.groupby(["split", "seen_size", "method"], observed=True).agg(
        requested=("family_match", "size"),
        valid=("valid", "mean"),
        family_success=("family_match", "mean"),
        exact_condition=("condition_exact", "mean"),
        isomorphic=("isomorphic", "mean"),
        node_mse=("node_mse", "mean"),
        condition_mse=("condition_mse", "mean"),
        median_ms=("seconds", lambda x: 1000 * np.median(x)),
    ).reset_index()


def _sweep(ax, frame, families, feature, ylabel):
    methods = ("initial", "modular", "modular_conditioned")
    x = np.arange(len(families))
    desired = [
        frame.loc[frame.family == f, "target_" + feature].iloc[0] for f in families
    ]
    ax.plot(x, desired, color="#243548", linestyle="--", marker="x", lw=1.5,
            label="Requested", zorder=4)
    for offset, method in zip((-0.075, 0.0, 0.075), methods):
        sub = frame[frame.method == method].groupby("family", observed=True)["achieved_" + feature]
        means = sub.mean().reindex(families).to_numpy(dtype=float)
        stds = sub.std().reindex(families).to_numpy(dtype=float)
        ax.errorbar(x + offset, means, yerr=stds, marker="o", markersize=3.8, lw=1.25,
                    elinewidth=0.8, capsize=2, color=COLORS[method], label=METHOD_NAMES[method],
                    alpha=0.95)
    ax.set_xticks(x, [NAMES[f].replace("Ring + ", "") for f in families], rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.17)


def plot_condition_sweep(frame):
    f = high_budget(frame)
    f = f[f.split == "proposal"]
    sizes = sorted(f.n.unique())
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(len(sizes), 3, figsize=(11.6, 6.1), layout="constrained",
                                 squeeze=False)
        fig.suptitle("Steer the generator with interpretable graph statistics",
                     fontsize=16, fontweight="bold")
        for i, n in enumerate(sizes):
            sub = f[f.n == n]
            label = "training size" if bool(sub.seen_size.iloc[0]) else "unseen size"
            for ax, fam, feat, title in (
                (axes[i, 0], ("path", "branching_tree", "star"), "degree", "Maximum degree"),
                (axes[i, 1], ("short_cycle", "middle_cycle", "long_cycle", "ring"), "core", "2-core vertices"),
                (axes[i, 2], ("chord_open", "chord_triangle"), "triangles", "Triangles"),
            ):
                _sweep(ax, sub, fam, feat, title)
                ax.set_title(f"{n} nodes ({label})", fontsize=10, fontweight="bold")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False)
        return fig


def plot_quality_efficiency(frame):
    f = high_budget(frame)
    methods = ("initial", "legacy", "modular", "legacy_conditioned", "modular_conditioned")
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0), layout="constrained")
        fig.suptitle("Paired reconstruction fidelity and optimization cost", fontsize=16, fontweight="bold")
        for ax, split, metric, title in (
            (axes[0, 0], "proposal", "family_match", "Requested family recovered"),
            (axes[0, 1], "proposal", "condition_exact", "All requested statistics satisfied"),
            (axes[1, 0], "clean", "isomorphic", "Exact held-out graph isomorphism"),
        ):
            sub = f[f.split == split]
            xs = np.arange(2)
            for j, method in enumerate(methods):
                agg = sub[sub.method == method].groupby("seen_size", observed=True)[metric].mean()
                ys = [float(agg.get(True, np.nan)), float(agg.get(False, np.nan))]
                ax.bar(xs + (j - 2) * 0.145, ys, width=0.14, color=COLORS[method],
                       label=METHOD_NAMES[method])
            ax.set_xticks(xs, ["Seen size", "Unseen size"])
            ax.set_ylim(0, 1.06)
            ax.set_yticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="y", alpha=0.15)
        # Optimizer time vs node embedding loss on the same proposal draws.
        ax = axes[1, 1]
        sub = frame[(frame.split == "proposal") & frame.method.isin(methods[1:])]
        for method, p in sub.groupby("method", observed=True):
            agg = p.groupby("budget").agg(seconds=("seconds", "median"), mse=("node_mse", "mean"))
            ax.plot(agg.seconds * 1000, np.sqrt(agg.mse), marker="o", color=COLORS[method], lw=1.5)
            for budget, row in agg.iterrows():
                ax.annotate(str(budget), (row.seconds * 1000, np.sqrt(row.mse)),
                            xytext=(3, 3), textcoords="offset points", fontsize=7)
        initial = np.sqrt(f[(f.split == "proposal") & (f.method == "initial")].node_mse.mean())
        ax.axhline(initial, color=COLORS["initial"], linestyle="--", linewidth=1)
        ax.set_xlabel("Median refinement time (ms/graph; log scale)")
        ax.set_xscale("log")
        ax.set_ylabel("Scaled embedding RMSE")
        ax.set_title("Search budget / time / fidelity", fontweight="bold")
        ax.grid(alpha=0.15)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=3, loc="outside lower center", frameon=False)
        return fig


def plot_scaling(frame):
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.9), layout="constrained")
        fig.suptitle("Sparse graph stress test · same corrupted initial topology",
                     fontsize=14, fontweight="bold")
        for (method, budget), group in frame.groupby(["method", "budget"], observed=True):
            agg = group.groupby("n").agg(seconds=("seconds", "median"),
                                         mse_reduction=("relative_reduction", "mean"))
            style = "-" if budget == frame.budget.max() else "--"
            label = f"{METHOD_NAMES[method]}, {budget} evaluations"
            axes[0].plot(agg.index, 1000 * agg.seconds, color=COLORS[method], ls=style,
                         marker="o", lw=1.6, label=label)
            axes[1].plot(agg.index, agg.mse_reduction, color=COLORS[method], ls=style,
                         marker="o", lw=1.6, label=label)
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Median ms per graph (log scale)")
        axes[1].set_ylabel("Mean fraction of initial MSE removed")
        axes[1].set_ylim(0, 1.03)
        for ax in axes:
            ax.set_xlabel("Number of vertices")
            ax.set_xticks(sorted(frame.n.unique()))
            ax.grid(alpha=0.17)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=2, loc="outside lower center", frameon=False)
        return fig


def plot_counterfactual(frame):
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), layout="constrained")
        fig.suptitle("Change only the graph-space target; keep the same generated nodes",
                     fontsize=14, fontweight="bold")
        weights = sorted(frame.condition_weight.unique())
        for w, color in zip(weights, ("#79869a", "#287a8f", "#3c8556")):
            sub = frame[frame.condition_weight == w]
            agg = sub.groupby("target_core").agg(
                achieved=("achieved_core", "mean"), sd=("achieved_core", "std"),
                node_mse=("node_mse", "mean"), condition_mse=("condition_mse", "mean")
            )
            axes[0].errorbar(agg.index, agg.achieved, yerr=agg.sd, marker="o", capsize=2,
                             color=color, label=f"Weight {w:g}")
            axes[1].scatter(np.sqrt(agg.condition_mse), np.sqrt(agg.node_mse), color=color,
                            s=45, label=f"Weight {w:g}")
            for k, row in agg.iterrows():
                axes[1].annotate(f"k={k:g}", (np.sqrt(row.condition_mse), np.sqrt(row.node_mse)),
                                 xytext=(3, 3), textcoords="offset points", fontsize=7)
        desired = sorted(frame.target_core.unique())
        axes[0].plot(desired, desired, color="#243548", ls="--", marker="x", label="Exact request")
        axes[0].set_xlabel("Requested 2-core size")
        axes[0].set_ylabel("Achieved 2-core size")
        axes[0].set_xticks(desired)
        axes[1].set_xlabel("Scaled condition RMSE (lower is better)")
        axes[1].set_ylabel("Scaled node embedding RMSE")
        for ax in axes:
            ax.grid(alpha=0.17)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False)
        return fig


def plot_counterfactual_examples(examples):
    """Same predetermined middle-cycle proposal in every cell."""
    families = ("short_cycle", "middle_cycle", "long_cycle")
    weights = sorted({x["condition_weight"] for x in examples})
    lookup = {(x["requested_family"], x["condition_weight"]): x for x in examples}
    with plt.rc_context(FONT):
        fig, axes = plt.subplots(len(families), len(weights), figsize=(8.8, 7.4),
                                 layout="constrained")
        fig.suptitle("One fixed proposal · alternative graph-space requests", fontsize=14,
                     fontweight="bold")
        for i, family in enumerate(families):
            for j, weight in enumerate(weights):
                row = lookup[family, weight]
                subtitle = (f"Request core {row['target_core']} · Weight {weight:g}\n"
                            + _stats_label(row))
                _draw(axes[i, j], row["adjacency"], subtitle, ok=bool(row["family_match"]),
                      node_size=115)
        return fig


def plot_condition_weights(frame):
    """Paired feature-only and condition-weight sensitivity at one budget."""
    budget = int(frame.loc[frame.budget > 0, "budget"].min())
    data = frame[(frame.split == "proposal") & (frame.budget == budget)
                 & frame.method.isin(("modular", "modular_conditioned",
                                      "modular_condition_weight4"))]
    sizes = sorted(data.n.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.1),
                             layout="constrained", sharey=True, squeeze=False)
    for n, ax in zip(sizes, axes[0]):
        subset = data[data.n == n]
        rates = subset.groupby("condition_weight")[["family_match", "condition_exact"]].mean()
        x = np.arange(len(rates))
        for j, (metric, label, color) in enumerate((
            ("family_match", "Requested family", "#547CA8"),
            ("condition_exact", "Exact descriptors", "#35A087"),
        )):
            shift = -.18 if j == 0 else .18
            ax.bar(x + shift, rates[metric], .36, color=color, label=label)
            for i, value in enumerate(rates[metric]):
                ax.text(i + shift, value + .018, f"{value:.0%}", ha="center", fontsize=9)
        ax.set_xticks(x, [str(int(v)) for v in rates.index])
        ax.set_ylim(0, 1.13)
        ax.set_title(f"{n} nodes" + (" (seen size)" if subset.seen_size.all() else " (unseen size)"))
        ax.set_xlabel("Condition weight")
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Fraction of generated draws")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"Graph-space steering at a fixed {budget}-evaluation budget", fontsize=13)
    return fig


def write_figures(directory):
    d = Path(directory)
    frame, fits, examples, scaling, _, cf, cf_examples = load_measurements(d)
    sizes = sorted(frame.n.unique())
    figs = {
        "training_families": plot_training_families(fits),
        "generation_seen": plot_graph_examples(examples, sizes[0]),
        "generation_unseen": plot_graph_examples(examples, sizes[-1]),
        "clean_unseen": plot_graph_examples(examples, sizes[-1], split="clean"),
        "conditioning_sweep": plot_condition_sweep(frame),
        "condition_weight_sensitivity": plot_condition_weights(frame),
        "quality_efficiency": plot_quality_efficiency(frame),
        "scaling": plot_scaling(scaling),
        "counterfactual": plot_counterfactual(cf),
        "counterfactual_examples": plot_counterfactual_examples(cf_examples),
    }
    paths = []
    for name, fig in figs.items():
        path = d / f"{name}.png"
        fig.savefig(path, dpi=118)
        plt.close(fig)
        # Lossless compression keeps the static GitHub figures manageable.
        from PIL import Image
        with Image.open(path) as im:
            pixels = im.copy()
        pixels.save(path, optimize=True)
        paths.append(path)
    return paths
