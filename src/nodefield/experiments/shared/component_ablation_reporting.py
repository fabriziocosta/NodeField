"""Report matched factorial main effects, interventions and realized graphs."""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from .reflection_study_evaluation import (
    graph_from_json, summarize, table_from_result,
)

FACTORS = ("Autoregressive", "Feedback", "Self-distillation")
ARMS = [f"A{a}F{f}D{d}" for a, f, d in itertools.product((0, 1), repeat=3)]


def metrics(report):
    summary = summarize(report["evaluations"], report["domain"])
    if report["domain"] == "artificial":
        exact = []
        for arm, evaluations in report["evaluations"].items():
            for evaluation in evaluations:
                refs = [graph_from_json(g) for g in evaluation["references"]]
                for row in evaluation["rows"]:
                    candidate = graph_from_json(row["graph"])
                    exact.append((arm, row["stage"], candidate is not None
                            and nx.is_isomorphic(candidate, refs[row["query"]])))
        counts = pd.DataFrame(exact, columns=["model","stage","topology_exact"]).groupby(
            ["model","stage"]).topology_exact.sum().reset_index()
        summary = summary.merge(counts,on=["model","stage"])
    return summary


def _quality(report, stage="final"):
    df = table_from_result(report["evaluations"])
    df = df[df.stage == stage].copy()
    df["quality"] = (-df.structural_error if report["domain"]=="artificial"
                     else df.cosine.fillna(0.))
    return df.pivot(index=["query","seed"],columns="model",values="quality")


def _interval(delta, rng, n=2000):
    d = delta.groupby(level="query").mean().dropna().to_numpy()
    if not len(d):
        return (np.nan,np.nan,np.nan,0)
    draws = d[rng.integers(0,len(d),size=(n,len(d)))].mean(1)
    return float(d.mean()),float(np.quantile(draws,.025)),float(np.quantile(draws,.975)),len(d)


def factorial_effects(report, stage="final", seed=391):
    """Positive means improvement for both domains; bootstrap by query."""
    p = _quality(report, stage)
    rng = np.random.default_rng(seed)
    rows = []
    for i,factor in enumerate(FACTORS):
        other = [j for j in range(3) if j!=i]
        differences=[]
        for vals in itertools.product((0,1),repeat=2):
            low=[0,0,0]
            for j,v in zip(other,vals):low[j]=v
            high=low.copy();high[i]=1
            def name(v):return f"A{v[0]}F{v[1]}D{v[2]}"
            a,b=name(low),name(high)
            if a not in p or b not in p:continue
            d=p[b]-p[a];differences.append(d)
            mean,lo,hi,n=_interval(d,rng)
            rows.append(dict(factor=factor,comparison=f"{b} vs {a}",effect=mean,
                             ci_low=lo,ci_high=hi,queries=n))
        if len(differences)==4:
            mean,lo,hi,n=_interval(pd.concat(differences,axis=1).mean(axis=1),rng)
            rows.append(dict(factor=factor,comparison="Factorial average",effect=mean,
                             ci_low=lo,ci_high=hi,queries=n))
    return pd.DataFrame(rows)


def feedback_breakdown(report):
    """Compare frozen arms and isolate ranking on an identical portfolio."""
    df=metrics(report)
    keep=df.model.str.endswith("_frozen")|df.model.str.endswith("_train_only")
    df=df[keep & df.stage.isin(("final","unranked"))].copy()
    df["policy"]=df.apply(lambda r: ("train loss only" if r.model.endswith("_train_only")
        else "latent correction + rank" if r.model.startswith(("A0F1","A1F1")) and r.stage=="final"
        else "latent correction only" if r.stage=="unranked"
        else "no feedback"),axis=1)
    df["autoregressive"]=df.model.str.startswith("A1")
    cols=["autoregressive","policy","requests","accepted"]
    cols+=["mean_structural_error","topology_exact","exact"] if report["domain"]=="artificial" else ["mean_cosine","exact"]
    return df[cols].reset_index(drop=True)


def costs(report):
    rows=[]
    for name,a in report["arms"].items():
        stats=a.get("statistics",{})
        ev=report["evaluations"].get(name,[])
        rows.append(dict(model=name,outer=a["outer"],training_s=a["seconds"],
            optimizer_steps=stats.get("optimizer_steps",len(a.get("history",[]))),
            teacher_accepted=stats.get("accepted",0),
            teacher_graph_scores=stats.get("teacher_graph_evaluations",0),
            inference_s_per_request=(sum(e["elapsed"] for e in ev)/
                sum(len(e["references"]) for e in ev) if ev else np.nan)))
    return pd.DataFrame(rows)


def plot_factorial(reports):
    fig,axes=plt.subplots(2,len(reports),figsize=(13,7),squeeze=False,constrained_layout=True)
    for col,report in enumerate(reports):
        t=metrics(report).query("stage == 'final'").set_index("model").reindex(ARMS)
        metric="mean_structural_error" if report["domain"]=="artificial" else "mean_cosine"
        axes[0,col].bar(ARMS,t[metric],color=["#aaa8a4" if a.endswith("0") else "#417d9d" for a in ARMS])
        axes[0,col].set(title=report["domain"].capitalize(),ylabel=metric.replace("_"," "))
        axes[0,col].tick_params(axis="x",rotation=40)
        e=factorial_effects(report)
        e=e[e.comparison=="Factorial average"]
        if len(e):
            axes[1,col].errorbar(e.effect,e.factor,xerr=[(e.effect-e.ci_low).clip(lower=0),
                    (e.ci_high-e.effect).clip(lower=0)],fmt="o",capsize=4,color="#417d9d")
        axes[1,col].axvline(0,color="black",linewidth=.8)
        axes[1,col].set(xlabel="Average improvement (positive is better)",title="Paired 95% query bootstrap")
    return fig


def graph_examples(report, count=3, names=None):
    if names is None:
        names=[x for x in ("A0F0D0","A1F0D0","A0F1D0","A1F1D0","A1F1D1") if x in report["evaluations"]]
    else:
        names=list(names)
    evaluation=[report["evaluations"][name][0] for name in names]
    rowsets=[{r["query"]:r for r in e["rows"] if r["stage"]=="final"} for e in evaluation]
    queries=list(rowsets[0])[:count]
    fig,axs=plt.subplots(len(queries),len(names)+1,figsize=(14,2.4*len(queries)),
                        squeeze=False,constrained_layout=True)
    for i,axes in zip(queries,axs):
        reference=graph_from_json(evaluation[0]["references"][i])
        graphs=[reference]+[graph_from_json(r[i]["graph"]) for r in rowsets]
        for ax,g, label in zip(axes,graphs,["Reference"]+names):
            ax.axis("off");ax.set_title(label,fontsize=9)
            if g is None:continue
            if report["domain"]=="molecular":
                from rdkit.Chem.Draw import MolToImage
                from nodefield.domains.molecular.adapter import molecule_from_graph
                mol=molecule_from_graph(g)
                if mol is not None:ax.imshow(MolToImage(mol,size=(250,200)))
            else:
                labels=nx.get_node_attributes(g,"label")
                palette=("#bd5051","#477cbd","#519064")
                nx.draw_networkx(g,pos=nx.kamada_kawai_layout(g),ax=ax,labels=labels,
                    node_color=[palette[min(2,int(labels[v])//3)] for v in g],node_size=130,
                    font_size=7,edgecolors="black",linewidths=.5)
    return fig


def teacher_table(report):
    """Distinguish teacher improvements from a student's restored checkpoint."""
    rows=[]
    for name,arm in report["arms"].items():
        for round_ in arm.get("rounds",[]):
            rows.append(dict(model=name,round=round_["round"],
                requested=round_["requested"],accepted=round_["accepted"],
                teacher_initial_error=round_["mean_initial_error"],
                teacher_final_error=round_["mean_final_error"],
                validation_before=round_["validation_before"],
                validation_after=round_["validation_after"],
                best_step=round_["best_step"],optimizer_steps=round_["optimizer_steps"],
                restored_best=round_["restored_best"]))
    return pd.DataFrame(rows)


def factorial_interactions(report, stage="final", seed=392):
    """Difference of improvements: positive is synergy, negative redundancy."""
    p=_quality(report,stage)
    rng=np.random.default_rng(seed)
    if not set(ARMS).issubset(p.columns):
        return pd.DataFrame()
    def name(v):
        return f"A{v[0]}F{v[1]}D{v[2]}"
    rows=[]
    for i,j in itertools.combinations(range(3),2):
        k=next(v for v in range(3) if v not in (i,j))
        differences=[]
        for fixed in (0,1):
            v=[0,0,0];v[k]=fixed
            result=0
            for a,b in itertools.product((0,1),repeat=2):
                v[i],v[j]=a,b
                result+=p[name(v)]*(1 if a==b else -1)
            differences.append(result)
        delta=(differences[0]+differences[1])/2
        mean,lo,hi,n=_interval(delta,rng)
        rows.append(dict(interaction=f"{FACTORS[i]} × {FACTORS[j]}",effect=mean,
                         ci_low=lo,ci_high=hi,queries=n))
    delta=sum(p[name(v)]*((-1)**(3-sum(v))) for v in itertools.product((0,1),repeat=3))
    mean,lo,hi,n=_interval(delta,rng)
    rows.append(dict(interaction="Three-way",effect=mean,ci_low=lo,ci_high=hi,queries=n))
    return pd.DataFrame(rows)
