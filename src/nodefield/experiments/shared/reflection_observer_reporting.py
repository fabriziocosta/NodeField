"""Small reporting helpers for the structural-representation experiments."""
from __future__ import annotations
from pathlib import Path
import gzip
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx


def load_json(folder,name):
    with gzip.open(Path(folder)/(name+".json.gz"),"rt") as stream:
        return json.load(stream)


def scaling_table(folder):
    report=load_json(folder,"real_scaling")
    rows=[]
    for name,value in report["variants"].items():
        real=value["real_validation"];s=value["search"]["summary"]
        rows.append(dict(observer=name,n_real=2048 if name=="original" else int(name),
            exact_rounded=real["exact_rounded"],valid_requests=real["requested"],
            real_mae=real["mean_mae"],grammar_before=s["grammar_before"],
            grammar_after=s["grammar_after"],worsened=s["worsened"]))
    return pd.DataFrame(rows)


def critic_table(folder):
    report=load_json(folder,"generated_error_observer")
    return pd.DataFrame([dict(examples=int(k),validation_mae=v["validation"]["mae"],
        validation_spearman=v["validation"]["spearman"],
        **{x:v["search"]["summary"][x] for x in ("grammar_before","grammar_after","improved","worsened","exact")})
        for k,v in report["variants"].items()])


def decomposition_table(folder):
    report=load_json(folder,"abstract_structure")
    return pd.DataFrame([dict(feedback=k,**v["summary"]) for k,v in report["variants"].items()])


def plot_observer_scaling(folder):
    d=scaling_table(folder)
    new=d[d.observer!="original"].sort_values("n_real")
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    axs[0].plot(new.n_real,new.exact_rounded/new.valid_requests,"o-",color="#4472a0")
    axs[0].set(xscale="log",xlabel="Clean real training graphs",ylabel="Fraction exactly recovered",title="Valid-graph interpretation")
    axs[1].plot(new.n_real,new.grammar_after,"o-",color="#ba5b47",label="After optimizing proxy")
    axs[1].axhline(new.grammar_before.iloc[0],color="#888888",ls="--",label="Initial actual grammar error")
    axs[1].set(xscale="log",xlabel="Clean real training graphs",ylabel="Independent grammar error ↓",title="Optimization of generated graphs")
    axs[1].legend(fontsize=8)
    return fig


def plot_teacher_comparison(folder):
    s=decomposition_table(folder)
    c=critic_table(folder)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    idx=np.arange(len(c))
    axs[0].bar(idx,c.grammar_after,color="#4f8a76")
    axs[0].axhline(c.grammar_before.iloc[0],color="#888888",ls="--")
    axs[0].set(xticks=idx,xticklabels=c.examples.astype(str),xlabel="Real + imperfect training graphs",ylabel="Independent grammar error ↓",title="Calibrated error observer")
    idx=np.arange(len(s))
    axs[1].bar(idx,s.topology_exact_after,color=["#4472a0","#4f8a76"])
    axs[1].set(xticks=idx,xticklabels=["Reference","Learned expected\ndecomposition"],ylabel="Unlabeled exact graphs / 48",title="Abstract structural feedback")
    return fig


def representation_table(folder):
    report=load_json(folder,"abstract_node_model")
    rows=[]
    for name,a in report["arms"].items():
        for stage in ("initial","final"):
            r=[x for x in a["rows"] if x["stage"]==stage]
            rows.append(dict(representation=name,stage=stage,requested=len(r),
                 decoded=sum(x["decoded"] for x in r),topology_exact=sum(x["topology_exact"] for x in r),
                 grammar_exact=sum(x["grammar_exact"] for x in r),
                 mean_grammar_error=np.mean([x["grammar_error"] for x in r]),
                 prepare_seconds=a["prepare_seconds"],training_seconds=a["train_seconds"]))
    return pd.DataFrame(rows)


def plot_representation(folder):
    d=representation_table(folder)
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    d.pivot(index="stage",columns="representation",values="mean_grammar_error").plot.bar(ax=axs[0],rot=0)
    axs[0].set(ylabel="Mean grammar error ↓",title="Independent graph quality")
    d.pivot(index="stage",columns="representation",values="topology_exact").plot.bar(ax=axs[1],rot=0)
    axs[1].set(ylabel="Exact unlabeled topology / 51",title="Topology recovery")
    for ax in axs:ax.legend(fontsize=8)
    return fig


def representation_examples(folder,n=4):
    report=load_json(folder,"abstract_node_model")
    arms=("nsppk","abstract_structure")
    rows={name:[x for x in report["arms"][name]["rows"] if x["stage"]=="final"]
          for name in arms}
    # Predesign examples by successful independent topology under the new
    # representation; supplement with first remaining requests if needed.
    selected=[i for i,r in enumerate(rows[arms[1]]) if r["topology_exact"]]
    selected=(selected+[i for i in range(len(rows[arms[1]])) if i not in selected])[:n]
    fig,axs=plt.subplots(len(selected),3,figsize=(9,3*len(selected)),squeeze=False,constrained_layout=True)
    from nodefield.domains.artificial.corpus import training_graph
    from nodefield.domains.artificial.grammar import ArtificialCondition
    for ii,i in enumerate(selected):
        q=rows[arms[1]][i]["q"]
        reference=training_graph(ArtificialCondition.from_vector(q),np.random.default_rng(9941+i))
        graphs=[reference]
        for name in arms:
            row=rows[name][i]["graph"]
            if row is None:graphs.append(None);continue
            g=nx.Graph()
            g.add_nodes_from((u,d) for u,d in row["nodes"])
            g.add_edges_from((u,v,d) for u,v,d in row["edges"])
            graphs.append(g)
        for j,(g,ax) in enumerate(zip(graphs,axs[ii])):
            ax.axis("off")
            if g is None:
                ax.set_title("No graph");continue
            # The label families in this artificial corpus are 0..2 cycle,
            # 3..5 path, 6..8 branch. Color purely for visualization, not score.
            palette=["#4477aa","#e3a83c","#65a875"]
            colors=[palette[min(2,int(g.nodes[u].get("label",0))//3)] for u in g]
            nx.draw_networkx(g,pos=nx.kamada_kawai_layout(g),ax=ax,with_labels=False,
                             node_color=colors,node_size=90,edge_color="#999999",width=1.0)
            if j==0:ax.set_title(f"Reference q={tuple(int(v) for v in q)}",fontsize=9)
            else:
                r=rows[arms[j-1]][i]
                ax.set_title(f"{arms[j-1]} · error {r['grammar_error']:.0f}\nTopology exact: {r['topology_exact']}",fontsize=9)
    return fig


def opaque_table(folder):
    report=load_json(folder,"opaque_condition")
    rows=[]
    for draws in (1,4):
        r=[x for x in report["rows"] if x["draws"]==draws]
        valid=[x for x in r if x["valid"]]
        rows.append(dict(draws=draws,requests=len(r),valid=len(valid),
           exact_topology=sum(x["exact_unlabeled"] for x in valid),
           valid_mean_relative_l2=float(np.mean([x["relative_l2"] for x in valid])) if valid else None))
    return pd.DataFrame(rows)
