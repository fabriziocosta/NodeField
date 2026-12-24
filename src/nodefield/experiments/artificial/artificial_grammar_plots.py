"""Measured-result analysis and rendering for cycle/path/star generation."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar, ERROR_NAMES

METHOD_LABELS={
    "initial":"Learned decoder","raw_feature":"Raw + embeddings","raw_grammar":"Raw + grammar",
    "projected_initial":"Count projection","projected_feature":"Projection + embeddings",
    "projected_grammar":"Projection + grammar","projected_directed":"Projection + directed search",
    "component_initial":"Component scaffold","component_feature":"Scaffold + embeddings",
    "component_grammar":"Scaffold + grammar","component_directed":"Scaffold + directed search",
    "component_grammar_only":"Scaffold + rule-only repair",
    "adaptive_grammar":"Adaptive exact-check gate",
    "component_directed_balanced":"Directed + ray balancing",
    "component_rule_balanced":"Rule-only + ray balancing",
}
METHODS=list(METHOD_LABELS)
MOTIF_COLORS=("#d95b59","#397bb9","#389a72")
PALETTE=("#748295","#8c9eba","#5c83ae","#9d7599","#80a4c7","#378cb4",
         "#246f99","#b5ac85","#b4a156","#9b852e","#7161af")


def graph_from_row(row):
    if not row["nodes"]:return None
    g=nx.Graph()
    g.add_nodes_from((int(v),{"label":int(label)}) for v,label in row["nodes"])
    g.add_edges_from((int(u),int(v),{"label":int(label)}) for u,v,label in row["edges"])
    return g


def load_results(directory):
    d=Path(directory); rows=[]; metadata={}
    for study in sorted(x for x in d.iterdir() if x.is_dir()):
        payloads=list(sorted(study.glob("*.json.gz")))+list(sorted(study.glob("*.json")))
        for p in payloads:
            if p.name.endswith(".json.gz"):
                payload=json.loads(gzip.decompress(p.read_bytes()))
            else:payload=json.loads(p.read_text())
            if "metadata" not in payload or "rows" not in payload:continue
            meta=payload["metadata"]; metadata[(study.name,meta["seed"])]=meta
            for r in payload["rows"]:
                rows.append({**r,"study":study.name,"condition_key":tuple(r["condition"][:4])})
    return pd.DataFrame(rows), metadata


def validate(rows,metadata):
    """Independent re-scoring and pair-count validation of archived records."""
    checkers={};validation={}
    for (study,seed),g in rows.groupby(["study","seed"]):
        meta=metadata[(study,seed)]; expected=len(meta["classes"])*meta["draws"]
        assert len(g)==expected*len(meta["methods"])
        assert set(g.method)==set(meta["methods"])
        assert not g.duplicated(["sample","method"]).any()
        assert (g.groupby("sample").size()==len(meta["methods"])).all()
        assert (g.evaluated<=meta["budget"]).all()
        for row in g.to_dict("records"):
            c=ArtificialCondition.from_vector(row["condition"])
            checker=checkers.setdefault(c,ArtificialGrammar(c)) if c not in checkers else checkers[c]
            actual=checker.error(graph_from_row(row))
            assert row["error"]==actual.total and row["exact_class"]==actual.valid
            assert row["errors"]==dict(zip(ERROR_NAMES,actual.vector))
            if actual.valid: assert row["valid_graph"] and row["motif_counts_correct"]
        validation[f"{study}-{seed}"]=dict(requests=expected,method_rows=len(g),
            exact_grammar_recomputed=True,all_evaluation_caps_respected=True)
    return validation


def summary(rows):
    return rows.groupby(["study","heldout","method"],sort=False).agg(
        draws=("sample","size"),valid_graph=("valid_graph","mean"),
        motif_counts_correct=("motif_counts_correct","mean"),
        exact_class=("exact_class","mean"),mean_error=("error","mean"),
        mean_node_mse=("node_mse","mean"),median_seconds=("seconds","median"),
        mean_evaluated=("evaluated","mean"),mean_physical_encodes=("physical_encodes","mean")
    ).reset_index()


def per_condition(rows):
    return rows.groupby(["study","condition_key","heldout","method"],sort=False).agg(
        draws=("sample","size"),exact_class=("exact_class","mean"),mean_error=("error","mean"),
        motif_counts_correct=("motif_counts_correct","mean"),mean_node_mse=("node_mse","mean")
    ).reset_index()


def classify_generated(rows, metadata):
    """Distinguish another valid parameter class from an off-grammar graph."""
    cache={}
    results=[]
    for (study,seed),group in rows.groupby(["study","seed"]):
        meta=metadata[(study,seed)]
        classes=[ArtificialCondition.from_vector(c) for c in meta["classes"]]
        for c in classes:
            if c not in cache:cache[c]=ArtificialGrammar(c)
        for row in group.to_dict("records"):
            requested=ArtificialCondition.from_vector(row["condition"])
            if row["exact_class"]:
                result="requested"
            else:
                g=graph_from_row(row)
                other=[] if g is None else [c for c in classes if c!=requested and
                    c.node_count==len(g) and c.edge_count==g.number_of_edges() and cache[c].error(g).valid]
                result="different valid class" if other else "off grammar"
            results.append(dict(study=study,seed=seed,heldout=row["heldout"],method=row["method"],
                sample=row["sample"],classification=result))
    return pd.DataFrame(results)


def label_entropy(rows):
    """Normalized marginal entropy within each motif, not graph-level diversity."""
    records=[]
    for (study,method),g in rows.groupby(["study","method"]):
        for m in range(3):
            counts=np.zeros(3,dtype=int)
            for nodes in g.nodes:
                for _,label in nodes:
                    if label//3==m:counts[label%3]+=1
            p=counts/counts.sum() if counts.sum() else counts
            entropy=-sum(v*np.log(v) for v in p if v>0)/np.log(3)
            records.append(dict(study=study,method=method,motif=m,label_count=int(counts.sum()),
                normalized_entropy=entropy,frequency_0=p[0],frequency_1=p[1],frequency_2=p[2]))
    return pd.DataFrame(records)


def exact_graph_diversity(rows):
    """Exact labeled isomorphism diversity within each accepted request class."""
    out=[]
    for (study,seed,condition,method),group in rows.groupby(["study","seed","condition_key","method"]):
        bins={}
        accepted=group[group.exact_class]
        for row in accepted.to_dict("records"):
            g=graph_from_row(row)
            key=nx.weisfeiler_lehman_graph_hash(g,node_attr="label",edge_attr="label")
            bucket=bins.setdefault(key,[])
            if not any(nx.is_isomorphic(g,h,node_match=lambda a,b:a["label"]==b["label"],
                                        edge_match=lambda a,b:a["label"]==b["label"]) for h in bucket):
                bucket.append(g)
        unique=sum(len(z) for z in bins.values())
        out.append(dict(study=study,seed=seed,condition=condition,method=method,
            heldout=bool(group.heldout.iloc[0]),draws=len(group),accepted=len(accepted),
            unique_accepted=unique,unique_fraction=unique/len(accepted) if len(accepted) else np.nan))
    return pd.DataFrame(out)


def _methods(rows):
    return [m for m in METHODS if m in set(rows.method)]


def plot_success(rows,study):
    data=rows[rows.study==study]; methods=_methods(data);x=np.arange(len(methods))
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained",sharey=True)
    for ax,held in zip(axes,(False,True)):
        g=data[data.heldout==held].groupby("method").agg(exact=("exact_class","mean"),counts=("motif_counts_correct","mean")).reindex(methods)
        ax.bar(x-.18,g["counts"],.36,color="#a6b7c8",label="Correct motif counts")
        ax.bar(x+.18,g["exact"],.36,color="#367ea1",label="Exact parameter class")
        for i,v in enumerate(g["exact"]):
            ax.text(i+.18,v+.025,f"{v:.0%}",fontsize=9,ha="center")
        ax.set_ylim(0,1.16);ax.set_title("Held-out parameter class" if held else "Seen parameter class")
        ax.set_xticks(x,[METHOD_LABELS[m] for m in methods],rotation=55,ha="right")
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel("Fraction of generated draws")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle(f"{study}: independent grammar acceptance")
    return fig


def plot_errors(rows,study):
    data=rows[rows.study==study];methods=_methods(data);x=np.arange(len(methods))
    fig,ax=plt.subplots(figsize=(10,4.6),layout="constrained")
    bottom=np.zeros(len(methods))
    for name in ERROR_NAMES:
        vals=np.asarray([np.mean([d[name] for d in data.loc[data.method==m,"errors"]]) for m in methods])
        ax.bar(x,vals,bottom=bottom,label=name.replace("_"," "))
        bottom+=vals
    ax.set_xticks(x,[METHOD_LABELS[m] for m in methods],rotation=45,ha="right")
    ax.set_ylabel("Mean structural discrepancy");ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=9)
    ax.set_title(f"{study}: which structural rules are violated?")
    return fig


def plot_cycle_sweep(rows,study):
    data=rows[rows.study==study]; methods=_methods(data)
    data=data.assign(cycle_length=data.condition_key.map(lambda x:x[0]))
    fig,ax=plt.subplots(figsize=(9,4.6),layout="constrained")
    for m in methods:
        g=data[data.method==m].groupby("cycle_length").exact_class.mean()
        ax.plot(g.index,g.values,marker="o",label=METHOD_LABELS[m])
    for c in data.loc[data.heldout,"cycle_length"].unique():
        if not (data.loc[data.cycle_length==c,"heldout"]==True).all():continue
        ax.axvline(c,alpha=.2,color="#6b7280",linestyle="--")
        ax.text(c,.02,"held out",ha="center",color="#6b7280",fontsize=9)
    ax.set_ylim(-.02,1.04);ax.set_xlabel("Requested cycle length")
    ax.set_ylabel("Exact parameter-class frequency")
    ax.set_xticks(sorted(data.cycle_length.unique()));ax.grid(alpha=.2)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False,fontsize=9)
    return fig


def plot_parameter_classes(rows,study):
    data=rows[rows.study==study];methods=_methods(data)
    classes=sorted(data.condition_key.unique())
    rates=data.groupby(["condition_key","method"]).exact_class.mean().unstack().reindex(index=classes,columns=methods)
    fig,ax=plt.subplots(figsize=(max(8,1.4*len(methods)),max(4,.30*len(classes)+1)),layout="constrained")
    im=ax.imshow(rates.values,aspect="auto",vmin=0,vmax=1,cmap="YlGnBu")
    for i,c in enumerate(classes):
        for j,m in enumerate(methods):
            value=rates.iloc[i,j];ax.text(j,i,f"{value:.0%}",ha="center",va="center",fontsize=8,color="white" if value>.65 else "#283445")
    held={r.condition_key for r in data.itertuples() if r.heldout}
    ax.set_yticks(range(len(classes)),[f"{a}/{b}/{r}/{l}"+(" *" if (a,b,r,l) in held else "") for a,b,r,l in classes])
    ax.set_xticks(range(len(methods)),[METHOD_LABELS[m] for m in methods],rotation=40,ha="right")
    ax.set_ylabel("Cycle / path / rays / ray length (* held out)")
    fig.colorbar(im,ax=ax,shrink=.8,label="Exact-class frequency")
    ax.set_title(f"{study}: requested parameter classes, not merely graph size")
    return fig


def _draw(ax,g,title,valid=None,seed=15):
    ax.set_axis_off()
    color="#16704d" if valid is True else "#b54727" if valid is False else "#344257"
    ax.set_title(title,fontsize=10,color=color,pad=2)
    if g is None:
        ax.text(.5,.5,"No feasible graph",ha="center",va="center",transform=ax.transAxes,color="#b54727");return
    # Independent deterministic layout makes motifs visible without treating
    # the constructor's slot IDs as coordinates.
    pos=nx.spring_layout(g,seed=seed,iterations=120)
    def node_color(label):
        m=int(label)//3
        if m not in (0,1,2):return "#a3a3a3"
        intensity=(.45,.68,.9)[int(label)%3]
        c=np.asarray(to_rgba(MOTIF_COLORS[m])[:3])
        return tuple(1-(1-c)*intensity)
    nx.draw_networkx_edges(g,pos,ax=ax,edge_color=[
        MOTIF_COLORS[d["label"]] if d["label"] in (0,1,2) else "#777"
        for _,_,d in g.edges(data=True)],width=1.4,alpha=.8)
    nx.draw_networkx_nodes(g,pos,ax=ax,node_color=[node_color(d["label"]) for _,d in g.nodes(data=True)],
                           node_size=155,edgecolors="#435261",linewidths=.5)
    nx.draw_networkx_labels(g,pos,labels={v:d["label"] for v,d in g.nodes(data=True)},font_size=7,ax=ax)
    

def plot_training(metadata,study,max_classes=8):
    seed=min(s for k,s in metadata if k==study)
    m=metadata[(study,seed)]
    examples=m["training_examples"][:max_classes]
    cols=len(examples) if len(examples)<=5 else 4;fig,axes=plt.subplots(int(np.ceil(len(examples)/cols)),cols,figsize=(3*cols,2.8*np.ceil(len(examples)/cols)),squeeze=False,layout="constrained")
    for ax,row in zip(axes.ravel(),examples):
        c=row["condition"];_draw(ax,graph_from_row(row),f"Cycle {c[0]} · path {c[1]} · rays {c[2]}×{c[3]}")
    for ax in axes.ravel()[len(examples):]:ax.set_axis_off()
    fig.suptitle("Examples of the actual training grammar (red cycle, blue path, green star)")
    return fig


def plot_generated(rows,study,*,heldout_only=False,max_classes=8,methods=None):
    data=rows[rows.study==study];seed=min(data.seed);data=data[(data.seed==seed)&(data.draw==0)]
    if heldout_only:data=data[data.heldout]
    classes=sorted(data.condition_key.unique())[:max_classes]
    if methods is None:
        available=set(data.method)
        if "component_initial" in available:
            candidates=("initial","component_initial","component_feature","component_grammar","component_directed","adaptive_grammar","component_directed_balanced")
        elif "projected_directed" in available:
            candidates=("initial","projected_feature","projected_grammar","projected_directed")
        else:
            candidates=("initial","raw_feature","raw_grammar","projected_initial","projected_grammar")
        methods=[m for m in candidates if m in available]
    fig,axes=plt.subplots(len(classes),len(methods),figsize=(2.75*len(methods),2.4*len(classes)),squeeze=False,layout="constrained")
    for i,c in enumerate(classes):
        for j,m in enumerate(methods):
            row=data[(data.condition_key==c)&(data.method==m)].iloc[0]
            label=f"{METHOD_LABELS[m]}\nerror {row.error}"+(" · exact" if row.exact_class else "")
            if j==0:label=f"Request {c[0]}/{c[1]}/{c[2]}×{c[3]}"+(" *" if row.heldout else "")+"\n"+label
            _draw(axes[i,j],graph_from_row(row),label,bool(row.exact_class))
    fig.suptitle(f"{study}: first generated draw of each request (* held out)\nGreen title = exact grammar membership; orange = failure",fontsize=13)
    return fig


def matched_model_comparison(rows,metadata,whole="scaffold",motif="motif"):
    """Compare whole and motif-conditioned mixture models on matched model seeds.

    Different models emit different proposal draws; these are matched
    experimental requests, not identical generated node sets.
    """
    if not {whole,motif}<=set(rows.study):
        return pd.DataFrame()
    common=sorted(set(rows.loc[rows.study==whole,"seed"])&set(rows.loc[rows.study==motif,"seed"]))
    compatible=[]
    for seed in common:
        a=metadata[(whole,seed)];b=metadata[(motif,seed)]
        if all(a[k]==b[k] for k in ("protocol","classes","heldout","train_count","train_per_class",
                                    "epochs","proposal_steps","head_steps","draws","budget","methods")):
            compatible.append(seed)
    if not compatible:return pd.DataFrame()
    g=rows[rows.study.isin((whole,motif))&rows.seed.isin(compatible)]
    return g.groupby(["study","heldout","method"]).agg(
        samples=("sample","size"),exact_class=("exact_class","mean"),
        motif_counts=("motif_counts_correct","mean"),mean_error=("error","mean"),
        node_mse=("node_mse","mean"),median_seconds=("seconds","median")
    ).reset_index()


def plot_model_comparison(rows,metadata,whole="scaffold",motif="motif"):
    t=matched_model_comparison(rows,metadata,whole,motif)
    if t.empty:return None
    methods=[m for m in ("initial","projected_initial","projected_directed","component_directed","adaptive_grammar","component_directed_balanced") if m in set(t.method)]
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained",sharey=True)
    for ax,heldout in zip(axes,(False,True)):
        x=np.arange(len(methods))
        for i,(study,label,color) in enumerate(((whole,"Whole-graph proposal","#547CA8"),(motif,"Motif-conditioned proposal","#35A087"))):
            g=t[(t.study==study)&(t.heldout==heldout)].set_index("method").reindex(methods)
            ax.bar(x+(-.18 if i==0 else .18),g.exact_class,.36,label=label,color=color)
            for j,v in enumerate(g.exact_class):
                ax.text(j+(-.18 if i==0 else .18),v+.025,f"{v:.0%}",fontsize=8,ha="center")
        ax.set_xticks(x,[METHOD_LABELS[m] for m in methods],rotation=55,ha="right")
        ax.set_ylim(0,1.14);ax.set_title("Held-out conditions" if heldout else "Seen conditions")
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel("Exact-class frequency")
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Learned proposal factorization: matched training settings and condition requests")
    return fig


def plot_model_examples(rows, metadata,whole="scaffold",motif="motif"):
    table=matched_model_comparison(rows,metadata,whole,motif)
    if table.empty:return None
    common=sorted(set(rows.loc[rows.study==whole,"seed"])&set(rows.loc[rows.study==motif,"seed"]))
    seed=common[0]
    data=rows[(rows.study.isin((whole,motif)))&(rows.seed==seed)&(rows.draw==0)]
    classes=sorted(data.condition_key.unique())
    if len(classes)>8:
        held=sorted(data.loc[data.heldout,"condition_key"].unique())
        seen=sorted(data.loc[~data.heldout,"condition_key"].unique())
        classes=seen[:max(1,8-len(held))]+held[:7]
    methods=("initial",next(m for m in ("adaptive_grammar","component_directed","projected_initial") if m in set(data.method)))
    fig,axes=plt.subplots(len(classes),4,figsize=(12,2.5*len(classes)),squeeze=False,layout="constrained")
    arms=[(study,m) for m in methods for study in (whole,motif)]
    for i,c in enumerate(classes):
        for j,(study,m) in enumerate(arms):
            r=data[(data.study==study)&(data.method==m)&(data.condition_key==c)].iloc[0]
            title=("Whole" if study==whole else "Motif-conditioned")+" · "+("learned" if m=="initial" else "adaptive repair")
            if j==0:title=f"Request {c[0]}/{c[1]}/{c[2]}×{c[3]}"+(" *" if r.heldout else "")+"\n"+title
            title+=f"\nerror {r.error}"+(" · exact" if r.exact_class else "")
            _draw(axes[i,j],graph_from_row(r),title,bool(r.exact_class))
    fig.suptitle("First draws from matched whole-graph and motif-conditioned models\n(* held-out parameter class)")
    return fig


def write_figures(directory, studies=None):
    d=Path(directory);rows,metadata=load_results(d)
    result=validate(rows,metadata)
    (d/"validation.json").write_text(json.dumps(result,indent=2))
    summary(rows).to_csv(d/"summary.csv",index=False)
    per_condition(rows).to_csv(d/"per_condition.csv",index=False)
    classify_generated(rows,metadata).groupby(["study","heldout","method","classification"]).size().rename("count").reset_index().to_csv(d/"class_outcomes.csv",index=False)
    label_entropy(rows).to_csv(d/"label_entropy.csv",index=False)
    exact_graph_diversity(rows).to_csv(d/"exact_graph_diversity.csv",index=False)
    selected=sorted(rows.study.unique()) if studies is None else sorted(set(studies)&set(rows.study.unique()))
    for study in selected:
        figs={"success":plot_success(rows,study),"errors":plot_errors(rows,study),
              "parameter_classes":plot_parameter_classes(rows,study),
              "training":plot_training(metadata,study),
              "generated":plot_generated(rows,study),
              "heldout":plot_generated(rows,study,heldout_only=True)}
        if metadata[(study,min(rows.loc[rows.study==study,"seed"]))]["protocol"]=="simple":
            figs["cycle_sweep"]=plot_cycle_sweep(rows,study)
        for key,fig in figs.items():
            fig.savefig(d/f"{study}_{key}.png",dpi=112);plt.close(fig)
    for whole,motif,suffix in (("scaffold","motif",""),("grid-directed","grid-motif","_grid"),("grid-whole-small","grid-motif-small","_grid_small")):
        model=matched_model_comparison(rows,metadata,whole,motif)
        if not model.empty:
            model.to_csv(d/f"model_comparison{suffix}.csv",index=False)
            fig=plot_model_comparison(rows,metadata,whole,motif)
            fig.savefig(d/f"model_comparison{suffix}.png",dpi=112);plt.close(fig)
            fig=plot_model_examples(rows,metadata,whole,motif)
            fig.savefig(d/f"model_examples{suffix}.png",dpi=112);plt.close(fig)
    return rows,metadata
