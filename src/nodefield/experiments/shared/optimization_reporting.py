"""Notebook reporting for the public oracle optimizer; no search logic."""
from __future__ import annotations
from dataclasses import asdict
import pandas as pd


def optimization_summary(results):
    """Summarize named completed runs without re-evaluating the oracle."""
    rows = []
    for name, r in results.items():
        initial = [o.score for o in r.observations if o.source == "seed"]
        seed_best = (max if r.maximize else min)(initial)
        rows.append(dict(policy=name,initial_best=seed_best,best_score=r.best_score,
                         best_new_score=r.best_new_score,
                         improvement=(r.best_score-seed_best)*(1 if r.maximize else -1),
                         **r.statistics))
    return pd.DataFrame(rows)


def optimization_history(results):
    """One row per completed step for plotting or CSV export."""
    return pd.DataFrame([
        dict(policy=name,**asdict(step))
        for name,r in results.items() for step in r.history
    ])


def plot_optimization_history(results):
    """Actual measured best score against oracle-query count and wall time."""
    import matplotlib.pyplot as plt
    table = optimization_history(results)
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for policy,g in table.groupby("policy",sort=False):
        for ax,x,label in ((axes[0],"oracle_calls","Actual oracle queries"),
                           (axes[1],"elapsed","Elapsed seconds")):
            ax.step(g[x],g.best_score,where="post",label=policy,linewidth=2)
            ax.set(xlabel=label,ylabel="Best measured score")
            ax.grid(alpha=.2)
    axes[0].legend()
    return fig


def plot_policy_comparison(table, *, objective="mean_improvement"):
    """Mean paired-panel quality as a function of cost, using saved observations."""
    import matplotlib.pyplot as plt
    required={"policy","cap","mean_calls","mean_seconds",objective}
    if not required.issubset(table):
        raise ValueError(f"Missing required columns: {required-set(table)}")
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for policy,g in table.groupby("policy",sort=False):
        g=g.sort_values("cap")
        for ax,x,label in ((axes[0],"mean_calls","Mean actual oracle calls"),
                           (axes[1],"mean_seconds","Mean elapsed seconds")):
            ax.plot(g[x],g[objective],marker="o",ms=4,label=policy)
            ax.set(xlabel=label,ylabel=objective.replace("_"," ").capitalize())
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    return fig


def result_prefix(result, cap):
    """Retrospective prefix using only actual oracle observations.

    Pre-scored seeds are free, and queried seed scores are counted. Never
    interpolate unknown scores or pretend a partial batch took less time.
    """
    points=[p for p in result.observations if p.query is None or p.query<=cap]
    if not points:
        return dict(calls=0,best=None,seconds=0.)
    return dict(calls=sum(p.query is not None for p in points),
                best=(max if result.maximize else min)(p.score for p in points),
                seconds=max(p.elapsed for p in points))
