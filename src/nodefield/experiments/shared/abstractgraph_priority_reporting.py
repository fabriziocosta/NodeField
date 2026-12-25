"""Report the wider artificial and matched molecular representation tests."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from .reflection_study_evaluation import graph_from_json, summarize, paired_comparison


def artificial_table(report):
    rows=[]
    for name,evals in report["evaluations"].items():
        data=[]
        for ev in evals:
            refs=[graph_from_json(g) for g in ev["references"]]
            for row in ev["rows"]:
                graph=graph_from_json(row["graph"])
                data.append(dict(**row,topology_exact=bool(graph is not None and
                                 nx.is_isomorphic(graph,refs[row["query"]]))))
        frame=pd.DataFrame(data)
        for stage,group in frame.groupby("stage",sort=False):
            rows.append(dict(model=name,stage=stage,requests=len(group),decoded=int(group.decoded.sum()),
                             topology_exact=int(group.topology_exact.sum()),
                             grammar_exact=int(group.exact.sum()),grammar_error=group.structural_error.mean()))
    return pd.DataFrame(rows)


def artificial_plot(report):
    df=artificial_table(report)
    fig,ax=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
    df.pivot(index="stage",columns="model",values="grammar_error").plot.bar(ax=ax[0],rot=0)
    df.pivot(index="stage",columns="model",values="topology_exact").plot.bar(ax=ax[1],rot=0)
    ax[0].set(ylabel="Independent grammar error (lower better)",title="10,000 training graphs")
    ax[1].set(ylabel="Exact unlabeled topologies",title="Same independent conditions")
    for a in ax:a.legend(fontsize=8)
    return fig


def molecular_plot(report):
    d=summarize(report["evaluations"],"molecular").query("stage=='final'")
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    x=np.arange(len(d))
    axs[0].bar(x-.18,d.mean_cosine,width=.36,label="All requests incl. rejected")
    axs[0].bar(x+.18,d.ungated_mean_cosine,width=.36,label="Hard-valid (ungated)")
    axs[0].set(ylabel="NSPPK cosine",xticks=x,xticklabels=d.model,ylim=(0,1),
               title="Actual generated descriptors")
    axs[0].legend(fontsize=8)
    axs[1].bar(x,d.accepted/d.requests,color="#4f8a76")
    axs[1].set(ylabel="Accepted fraction",xticks=x,xticklabels=d.model,ylim=(0,1),
               title="Same Boolean support filter")
    for a in axs:a.tick_params(axis="x",rotation=14)
    return fig


def molecular_examples(report,n=3):
    from rdkit import Chem
    from rdkit.Chem.Draw import MolToImage
    names=list(report["evaluations"])
    evaluations=[r[0] for r in report["evaluations"].values()]
    rowsets=[{r["query"]:r for r in e["rows"] if r["stage"]=="final"} for e in evaluations]
    # Same deterministic cases in every column; prefer ones accepted by all.
    ids=list(rowsets[0])
    selected=[i for i in ids if all(rows[i]["valid"] for rows in rowsets)]
    selected=(selected+[i for i in ids if i not in selected])[:n]
    fig,axs=plt.subplots(len(selected),len(names)+1,figsize=(12,2.6*len(selected)),
                         squeeze=False,constrained_layout=True)
    for r,i in enumerate(selected):
        ref=rowsets[0][i]["reference"]
        cells=[("Requested reference",ref,None)]+[
            (name,rows[i].get("smiles"),rows[i].get("cosine"))
            for name,rows in zip(names,rowsets)]
        for a,(label,smiles,cos) in zip(axs[r],cells):
            a.axis("off")
            mol=Chem.MolFromSmiles(smiles) if smiles else None
            if mol is not None:a.imshow(MolToImage(mol,size=(300,220)))
            a.set_title(label+("\n"+f"cosine {cos:.3f}" if cos is not None else
                              ("\nNo accepted graph" if not smiles else "")),fontsize=9)
    return fig


def artificial_examples(report):
    """Show the first topology match and first miss on the same test seed."""
    names = list(report["evaluations"])
    evaluations = [report["evaluations"][name][0] for name in names]
    rowsets = [
        {row["query"]: row for row in ev["rows"] if row["stage"] == "final"}
        for ev in evaluations
    ]
    refs = [graph_from_json(graph) for graph in evaluations[0]["references"]]
    matches, misses = [], []
    for i, row in rowsets[-1].items():
        graph = graph_from_json(row["graph"])
        target = matches if graph is not None and nx.is_isomorphic(graph, refs[i]) else misses
        target.append(i)
    selected = matches[:2] + misses[:2]
    colors = ("#c34a48", "#477cbd", "#4f9662")
    fig, axes = plt.subplots(
        len(selected), len(names) + 1, figsize=(11, 2.8 * len(selected)),
        squeeze=False, constrained_layout=True,
    )
    for i, row_axes in zip(selected, axes):
        cells = [(f"Reference {rowsets[0][i]['reference']}", refs[i])]
        cells += [
            (f"{name}: error {rows[i]['structural_error']:.1f}", graph_from_json(rows[i]["graph"]))
            for name, rows in zip(names, rowsets)
        ]
        for ax, (title, graph) in zip(row_axes, cells):
            ax.set_title(title, fontsize=9)
            ax.axis("off")
            if graph is not None:
                labels = nx.get_node_attributes(graph, "label")
                nx.draw_networkx(
                    graph, pos=nx.kamada_kawai_layout(graph), ax=ax, labels=labels,
                    node_color=[colors[min(2, int(labels[v]) // 3)] for v in graph],
                    edgecolors="black", node_size=240, font_size=8, linewidths=0.6,
                )
    return fig
