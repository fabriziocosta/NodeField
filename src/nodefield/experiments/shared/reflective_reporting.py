"""Notebook views of measured teacher and matched held-out student results."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .reflection_study_evaluation import graph_from_json, summarize, table_from_result, paired_comparison


def teacher_summary(report):
    """Separate verified acceptance from independent graph metrics."""
    domain = report["domain"]
    rows = []
    for name, run in report["training"].items():
        teacher = pd.DataFrame(run["teacher"])
        if teacher.empty:
            continue
        paired = teacher.dropna(subset=["initial_feedback", "final_feedback"])
        accepted = paired[paired.accepted]
        for group, g in (("all paired", paired), ("accepted", accepted)):
            entry = dict(model=name, group=group, requested=len(teacher),
                         pairs=len(g), verified=int(g.accepted.sum()),
                         initial_feedback=g.initial_feedback.mean(),
                         final_feedback=g.final_feedback.mean(),
                         initial_acceptance_error=g.get("initial_acceptance_error", g.initial_feedback).mean(),
                         final_acceptance_error=g.get("final_acceptance_error", g.final_feedback).mean())
            if domain == "artificial":
                entry.update(initial_independent=g.initial_structural_error.mean(),
                             final_independent=g.final_structural_error.mean(),
                             independently_improved=int((g.final_structural_error < g.initial_structural_error).sum()),
                             independently_worse=int((g.final_structural_error > g.initial_structural_error).sum()),
                             initial_exact=int(g.initial_exact.sum()), final_exact=int(g.final_exact.sum()))
            else:
                v = g.dropna(subset=["initial_relative_l2", "final_relative_l2"])
                entry.update(initial_independent=v.initial_relative_l2.mean(),
                             final_independent=v.final_relative_l2.mean(),
                             independently_improved=int((v.final_relative_l2 < v.initial_relative_l2).sum()),
                             independently_worse=int((v.final_relative_l2 > v.initial_relative_l2).sum()),
                             initial_cosine=v.initial_cosine.mean(), final_cosine=v.final_cosine.mean(),
                             initial_feasible=g.initial_feasible.sum(), final_feasible=g.final_feasible.sum(),
                             final_training_novel=int(g.final_training_novel.sum()),
                             initial_exact=int(g.get("initial_exact", pd.Series(False, index=g.index)).sum()),
                             final_exact=int(g.get("final_exact", pd.Series(False, index=g.index)).sum()))
            rows.append(entry)
    return pd.DataFrame(rows)


def training_summary(report):
    """Expose checkpoint restoration, cost, and optional teacher alignment."""
    rows = []
    for arm, run in report["training"].items():
        first = run["rounds"][0] if run["rounds"] else {}
        last = run["rounds"][-1] if run["rounds"] else {}
        rows.append(dict(model=arm, source_arm=run.get("source_arm"),
            optimizer_steps=run["statistics"].get("optimizer_steps"),
            cumulative_steps=run.get("cumulative_optimizer_steps",
                                     run["statistics"].get("optimizer_steps")),
            teacher_requested=run["statistics"].get("requested"),
            teacher_accepted=run["statistics"].get("accepted", run["statistics"].get("teacher_count")),
            teacher_attempts=run["statistics"].get("teacher_attempts"),
            teacher_graph_evaluations=run["statistics"].get("teacher_graph_evaluations"),
            teacher_seconds=run["statistics"].get("teacher_seconds"),
            training_seconds=run["statistics"].get("training_seconds", run.get("wall_seconds")),
            validation_before=first.get("validation_before"), validation_after=last.get("validation_after"),
            restored_best=last.get("restored_best"), best_step=last.get("best_step"),
            alignment_graph_loss_before=last.get("alignment_initial_graph_loss"),
            alignment_graph_loss_after=last.get("alignment_final_graph_loss"),
            alignment_rms_shift=last.get("alignment_rms_shift"),
            residual_beta=run.get("beta"),
            residual_correction_rms=(run["history"][0].get("residual_correction_rms")
                                     if run["history"] else None),
            residual_target_shift_rms=(run["history"][0].get("residual_target_shift_rms")
                                       if run["history"] else None)))
    return pd.DataFrame(rows)


def matched_summary(report, panel="test"):
    result = summarize(report["evaluations"], report["domain"])
    return result[result.panel == panel].reset_index(drop=True)


def comparison_summary(report, panel="test"):
    variants = report["evaluations"]
    student = report.get("validation_selected_reflective", "reflective")
    pairs = [(student, "baseline"), (student, "real_only")]
    matched = report["training"].get("initial_only", {}).get("statistics", {}).get("matched_reflective_arm")
    if matched is not None:
        pairs.append((matched, "initial_only"))
    if "grammar_objective" in variants:
        pairs.extend([("grammar_objective", "reflective_relabel"),
                      ("grammar_objective", "real_only")])
    if "grammar_verified" in variants:
        pairs.append(("grammar_verified", "reflective"))
    if "grammar_objective_high" in variants:
        pairs.extend([("grammar_objective_high", "grammar_objective"),
                      ("grammar_objective_high", "real_only")])
    if student.startswith("reflective_residual") and "reflective_quality" in variants:
        pairs.append((student, "reflective_quality"))
    if "reflective_support" in variants and student != "reflective_support":
        pairs.append(("reflective_support", "real_only"))
    if "reflective_round2" in variants:
        pairs.extend([("reflective_round2", "real_only_round2"),
                      ("reflective_round2", report["validation_selected_round1"])])
    return pd.concat([paired_comparison(variants, report["domain"], panel=panel,
                                        score_arm=arm, reference_arm=reference)
                      for arm, reference in pairs], ignore_index=True)


def plot_teacher(report, arm="reflective"):
    """Scatter actual feedback vs independent quality change for accepted teachers."""
    teacher = pd.DataFrame(report["training"][arm]["teacher"])
    teacher = teacher[teacher.accepted].dropna(subset=["initial_feedback", "final_feedback"])
    if report["domain"] == "artificial":
        initial, final, name = "initial_structural_error", "final_structural_error", "Exact grammar error"
    else:
        initial, final, name = "initial_relative_l2", "final_relative_l2", "Raw NSPPK relative L2"
    teacher = teacher.dropna(subset=[initial, final])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, x, y, label in ((axes[0], "initial_feedback", "final_feedback", "Teacher feedback"),
                             (axes[1], initial, final, name)):
        ax.scatter(teacher[x], teacher[y], s=15, alpha=.5, color="#416987")
        maximum = max(teacher[x].max(), teacher[y].max()) if len(teacher) else 1.
        if not np.isfinite(maximum) or maximum == 0:
            maximum = 1.
        ax.plot([0, maximum], [0, maximum], "--", color="#888", linewidth=1)
        ax.set(xlabel=f"Initial {label}", ylabel=f"Final {label}", title=f"{len(teacher)} accepted pairs")
        ax.grid(alpha=.15)
    fig.suptitle(f"{arm}: improvement lies below the diagonal; independent metric may disagree")
    return fig


def plot_heldout(report):
    """Student quality initial draw versus matched selected portfolio."""
    table = matched_summary(report)
    metric = "mean_structural_error" if report["domain"] == "artificial" else "mean_cosine"
    label = "Mean exact grammar error (lower better)" if report["domain"] == "artificial" else "Mean NSPPK cosine (failed = 0)"
    models = list(table.model.unique())
    fig, axes = plt.subplots(1, 2, figsize=(max(11, 2.4*len(models)), 4), layout="constrained")
    x = np.arange(len(models))
    for ax, names, title in ((axes[0], metric, label), (axes[1], "accepted", "Accepted / all requests")):
        for off, stage, color in ((-.18, "initial", "#6fa9be"), (.18, "final", "#365570")):
            t = table[table.stage == stage].set_index("model").reindex(models)
            y = t[names] if names != "accepted" else t.accepted / t.requests
            bars = ax.bar(x + off, y, .34, color=color, label=stage)
            ax.bar_label(bars, fmt="%.3f" if report["domain"] == "molecular" or names == "accepted" else "%.1f",
                         fontsize=8, padding=2)
        ax.set_xticks(x, [m.replace("_", "\n") for m in models])
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.15)
    axes[0].legend()
    return fig


def plot_paired_changes(report):
    """Distribution of paired held-out differences; no independent draws as replicates."""
    frame = table_from_result(report["evaluations"])
    frame = frame[frame.panel == "test"].copy()
    if report["domain"] == "molecular":
        frame["quality"] = frame.cosine.fillna(0.)
        title = "NSPPK cosine gain"
    else:
        frame["quality"] = -frame.structural_error
        title = "Grammar error reduction"
    student = report.get("validation_selected_reflective", "reflective")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for ax, stage in zip(axes, ("initial", "final")):
        s = frame[frame.stage == stage].pivot(index=["query", "seed"], columns="model", values="quality")
        for reference, color in (("baseline", "#5a8c9c"), ("real_only", "#be7852")):
            if student not in s or reference not in s:
                continue
            d = (s[student] - s[reference]).groupby(level="query").mean().sort_values().to_numpy()
            ax.plot(np.linspace(0, 1, len(d)), d, label=f"vs {reference}", color=color)
        ax.axhline(0, color="#777", ls="--", lw=1)
        ax.set(xlabel="Held-out condition quantile", ylabel=title, title=stage)
        ax.grid(alpha=.15)
    axes[0].legend()
    return fig


def plot_training(report):
    """Compare the matched continuation loss and separate real validation objective."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for arm, values in report["training"].items():
        h = pd.DataFrame(values["history"])
        if h.empty:
            continue
        t = np.arange(1, len(h)+1)
        axes[0].plot(t, h.real_loss.rolling(10, min_periods=1).mean(), label=arm)
        if "validation_loss" in h:
            axes[1].plot(t[h.validation_loss.notna()], h.validation_loss.dropna(), "o-", label=arm, ms=3)
    axes[0].set(xlabel="Optimizer update", ylabel="Real replay loss (rolling mean)")
    axes[1].set(xlabel="Optimizer update", ylabel="Held-out validation training loss")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    return fig


def _draw(report, graphs, titles):
    if report["domain"] == "artificial":
        from nodefield.domains.artificial.rendering import draw_artificial_graphs
        return draw_artificial_graphs(graphs, titles=titles, n_graphs_per_line=len(graphs))
    from nodefield.utils.visualization import show_molecules
    return show_molecules(graphs, n=len(graphs), legends=titles,
                          n_graphs_per_line=len(graphs), return_figure=True)


def teacher_examples(report, *, n=3):
    """First accepted graph pairs with persisted representations (not best picks)."""
    rows = report["training"]["reflective"]["teacher"]
    graphs, titles = [], []
    measure = "structural_error" if report["domain"] == "artificial" else "relative_l2"
    for row in rows:
        if not row["accepted"] or not row.get("initial_graph") or not row.get("final_graph"):
            continue
        for stage in ("initial", "final"):
            graphs.append(graph_from_json(row[f"{stage}_graph"]))
            value = row[f"{stage}_{measure}"]
            titles.append(f"Train {row['query']}: {stage}\nerror {value:.3g}" if value is not None else stage)
        if len(graphs) == 2*n:
            break
    return [_draw(report, graphs[i:i+2], titles[i:i+2]) for i in range(0, len(graphs), 2)]


def heldout_examples(report, *, n=4):
    """Render best, median, and worst paired effects to illustrate trade-offs.

    Select only examples where all displayed graph variants decoded. Error/
    success claims rely on the full tables, not this display subset.
    """
    student = report.get("validation_selected_reflective", "reflective")
    variants = report["evaluations"]
    seed = report["settings"]["test_seeds"][0]
    panel = {arm: next((e for e in values if e["panel"] == "test" and e["seed"] == seed), None)
             for arm, values in variants.items()}
    if any(panel.get(arm) is None for arm in ("baseline", "real_only", student)):
        return []
    lookup = {arm: {(r["query"], r["stage"]): r for r in panel[arm]["rows"]}
              for arm in ("baseline", "real_only", student)}
    required = [("baseline", "initial"), ("baseline", "final"),
                ("real_only", "final"), (student, "initial"), (student, "final")]
    good = []
    for i, reference in enumerate(panel["baseline"]["references"]):
        if not all(lookup[arm][i, stage]["graph"] is not None for arm, stage in required):
            continue
        b, a = lookup["baseline"][i, "final"], lookup[student][i, "final"]
        gain = (a["cosine"] - b["cosine"] if report["domain"] == "molecular"
                else b["structural_error"] - a["structural_error"])
        good.append((gain, i, reference))
    good.sort(key=lambda x: x[0])
    indices = sorted(set(np.rint(np.linspace(0, len(good)-1, min(n, len(good)))).astype(int))) if good else []
    figures = []
    for item in indices:
        gain, i, reference = good[item]
        graphs = [graph_from_json(reference)]
        titles = [f"Reference {i}\nΔ = {gain:+.3g}"]
        for arm, stage in required:
            row = lookup[arm][i, stage]
            graphs.append(graph_from_json(row["graph"]))
            metric = row["cosine"] if report["domain"] == "molecular" else row["structural_error"]
            names = {"baseline": "Original", "real_only": "Real-only", student: "Reflective"}
            titles.append(f"{names[arm]} {stage}\n{metric:.3g}")
        figures.append(_draw(report, graphs, titles))
    return figures


def write_summary_tables(reports, directory):
    """Export compact tables alongside the retained graph-level records."""
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "quality_summary.csv": lambda r: summarize(r["evaluations"], r["domain"]),
        "teacher_summary.csv": teacher_summary,
        "paired_heldout.csv": comparison_summary,
        "training_summary.csv": training_summary,
    }
    for filename, summarize_report in tables.items():
        data = pd.concat([summarize_report(report).assign(domain=domain)
                          for domain, report in reports.items()], ignore_index=True)
        data.to_csv(directory / filename, index=False)
