"""Training gradient diagnostics and held-out end-to-end comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .component_ablation_reporting import metrics, graph_examples
from .reflection_study_evaluation import paired_comparison

ARMS = ("joint_start", "mixture_start", "joint_only", "frozen_mixture", "end_to_end", "context_balanced")


def gradient_table(report):
    rows=[]
    weights={"node":1., "graph":.035, "context":.005}
    for arm,value in report["arms"].items():
        for d in value["diagnostics"]:
            multiplier=value.get("context_gradient_multiplier",1.) if d["loss"]=="context" else 1.
            rows.append(dict(arm=arm,**d,loss_weight=weights[d["loss"]],ar_multiplier=multiplier,
                weighted_ar_gradient_norm=d["ar_gradient_norm"]*weights[d["loss"]]*multiplier,
                weighted_field_gradient_norm=d["field_gradient_norm"]*weights[d["loss"]]))
    return pd.DataFrame(rows)


def training_table(report):
    return pd.DataFrame([dict(arm=arm,steps=len(a["history"]),best_step=a["best_step"],
        validation_before=a["validation_before"],validation_best=a["validation_best"],
        field_delta=a["parameter_delta_l2"]["field"],
        ar_delta=a["parameter_delta_l2"]["autoregressor"],
        ar_context_multiplier=a.get("context_gradient_multiplier",1.),seconds=a["seconds"])
        for arm,a in report["arms"].items()])


def comparison_table(report):
    rows=[]
    for baseline,variant in (("frozen_mixture","end_to_end"),("joint_only","end_to_end"),
                             ("mixture_start","end_to_end"),("joint_start","joint_only"),
                             ("end_to_end","context_balanced"),("frozen_mixture","context_balanced"),
                             ("joint_only","context_balanced")):
        if not {baseline,variant}.issubset(report["evaluations"]):continue
        rows.append(paired_comparison(report["evaluations"],report["domain"],
                                      reference_arm=baseline,score_arm=variant))
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def plot_study(reports):
    fig,axes=plt.subplots(3,len(reports),figsize=(12,9),squeeze=False,constrained_layout=True)
    for col,r in enumerate(reports):
        metric="mean_structural_error" if r["domain"]=="artificial" else "mean_cosine"
        frame=metrics(r).query("stage in ['initial','final']").pivot(index="model",columns="stage",values=metric)
        frame=frame.reindex(ARMS)
        frame.plot.bar(ax=axes[0,col],rot=30)
        axes[0,col].set(title=r["domain"].capitalize(),ylabel=metric.replace("_"," "))
        for arm,d in r["arms"].items():
            steps=[0]+[x["step"] for x in d["history"] if "validation_loss" in x]
            values=[d["validation_before"]]+[x["validation_loss"] for x in d["history"] if "validation_loss" in x]
            # Relative to each starting objective, to separate training
            # convergence from initial architecture-specific loss scales.
            axes[1,col].plot(steps,np.asarray(values)/values[0],label=arm)
        axes[1,col].set(xlabel="Continuation step",ylabel="Validation loss / starting loss")
        axes[1,col].legend(fontsize=8)
        data=gradient_table(r)
        d=data[data.arm=="end_to_end"]
        d.set_index("loss")[["weighted_ar_gradient_norm","weighted_field_gradient_norm"]].plot.bar(
            ax=axes[2,col],rot=0,logy=True)
        axes[2,col].set(ylabel="Weighted gradient L2 norm",title="Isolated backpropagation paths")
        axes[2,col].legend(fontsize=7)
    return fig


def examples(report):
    return graph_examples(report,names=[k for k in ("joint_only","frozen_mixture","end_to_end","context_balanced") if k in report["evaluations"]],count=4)
