"""Measure realized single-unit cycle/path/star parameters from generated graphs.

Parameters are identified from the topology induced by the visible motif labels,
not from the requested condition, graph metadata, or template matching. Wrong
typed edges/interfaces are assessed separately by the exact grammar checker.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.ticker import MaxNLocator

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from nodefield.experiments.artificial.artificial_grammar_plots import (
    graph_from_row,
    load_results,
    validate,
)

PARAMETERS = ("cycle_length", "path_length", "num_rays", "ray_length")
PARAMETER_NAMES = ("Cycle length", "Path length", "Number of arms", "Arm length")


def _is_path(graph):
    return (len(graph) > 0 and nx.is_tree(graph)
            and all(degree <= 2 for _, degree in graph.degree()))


def realized_parameters(graph):
    """Return independently measurable motif parameters, or None if undefined.

    Cycle/path lengths count vertices as in ArtificialCondition. The star is
    a tree with one identifiable hub and internally disjoint linear arms.
    For >=3 arms the unique branching vertex identifies the hub. For 1–2
    arms the unique external attachment identifies it; otherwise it is
    ambiguous. A single star vertex has zero arms and undefined arm length.
    For unequal linear arms, report every individual length and their mean;
    an average equal to the request does not imply exact arm-length control.
    """
    result = dict.fromkeys(PARAMETERS)
    result.update(arm_lengths=None, hub_source=None)
    if graph is None or not len(graph) or graph.is_directed() or graph.is_multigraph():
        return result
    motifs = [{v for v, data in graph.nodes(data=True)
               if data.get("label") in range(3*m,3*m+3)}
              for m in range(3)]
    cycle, path, star = map(graph.subgraph, motifs)
    if len(cycle) >= 3 and nx.is_connected(cycle) and all(d == 2 for _, d in cycle.degree()):
        result["cycle_length"] = len(cycle)
    if _is_path(path):
        result["path_length"] = len(path)
    if not len(star) or not nx.is_tree(star):
        return result
    junctions = [v for v, degree in star.degree() if degree > 2]
    attachments = {v for v in star if any(u not in motifs[2] for u in graph.neighbors(v))}
    if len(junctions) == 1:
        hub, source = junctions[0], "branching vertex"
    elif len(junctions) > 1:
        return result
    elif len(star) == 1:
        hub, source = next(iter(star)), "singleton"
    elif len(attachments) == 1:
        hub, source = next(iter(attachments)), "external attachment"
    else:
        return result
    lengths = []
    for component in nx.connected_components(star.subgraph(set(star) - {hub})):
        branch = star.subgraph(component)
        neighbors = set(star.neighbors(hub)) & component
        if (not _is_path(branch) or len(neighbors) != 1
                or branch.degree(next(iter(neighbors))) > 1):
            return result
        lengths.append(len(branch))
    result.update(num_rays=len(lengths), arm_lengths=tuple(sorted(lengths)), hub_source=source,
                  ray_length=float(np.mean(lengths)) if lengths else None)
    return result


def measure_rows(rows, archive):
    """One row per generated graph and requested parameter; all failures retained."""
    output = []
    for row in rows.to_dict("records"):
        # The archived protocols use one cycle and one iteration. Reject a
        # future multi-unit study instead of incorrectly applying this diagnostic.
        if tuple(row["condition"][4:]) not in ((), (1, 1)):
            raise ValueError("Parameter control currently supports single-unit grammars only")
        actual = realized_parameters(graph_from_row(row))
        for name, request in zip(PARAMETERS, row["condition"][:4]):
            value = actual[name]
            measured = value is not None
            lengths = actual["arm_lengths"] if name == "ray_length" else None
            if not measured:
                mae, exact = np.nan, False
            elif name == "ray_length":
                mae = float(np.mean([abs(length-request) for length in lengths]))
                exact = all(length == request for length in lengths)
            else:
                mae, exact = abs(value-request), value == request
            output.append(dict(archive=archive,study=row["study"],seed=row["seed"],
                               method=row["method"],heldout=row["heldout"],sample=row["sample"],
                               condition_key=str(tuple(row["condition"][:4])),parameter=name,
                               requested=request,realized=value,measurable=measured,
                               absolute_error=mae,exact=exact,
                               arm_lengths=json.dumps(lengths) if lengths is not None else "",
                               hub_source=actual["hub_source"] if name in ("num_rays","ray_length") else None,
                               exact_class=row["exact_class"]))
    measured = pd.DataFrame(output)
    # Independent semantic sanity check: an accepted full graph has all four
    # parameters measurable and exactly equal, including every individual arm.
    good = measured[measured.exact_class]
    assert good.measurable.all() and good.exact.all()
    return measured


def _corr(a,b,rank=False):
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    if rank:
        a,b = a.rank(method="average"),b.rank(method="average")
    return float(np.corrcoef(a.to_numpy(float),b.to_numpy(float))[0,1])


def parameter_summary(measured):
    """Correlations/MAE conditional on measurability; exact rate on all draws."""
    result=[]
    groups=["archive","study","method","parameter"]
    for split,frame in [("all",measured),("seen",measured[~measured.heldout]),
                        ("held out",measured[measured.heldout])]:
        for key,g in frame.groupby(groups,sort=False):
            v=g[g.measurable]
            result.append(dict(zip(groups,key),split=split,draws=len(g),
                               measurable=len(v),coverage=len(v)/len(g),
                               pearson=_corr(v.requested,v.realized),
                               spearman=_corr(v.requested,v.realized,rank=True),
                               mean_absolute_error=v.absolute_error.mean(),
                               mean_signed_error=(v.realized-v.requested).mean(),
                               exact_rate=float(g.exact.mean()),
                               exact_given_measurable=float(v.exact.mean()) if len(v) else np.nan,
                               requested_values=g.requested.nunique()))
    return pd.DataFrame(result)


def by_request(measured):
    result=[]
    keys=["archive","study","method","heldout","parameter","requested"]
    for key,g in measured.groupby(keys,sort=False):
        v=g[g.measurable]
        result.append(dict(zip(keys,key),draws=len(g),measurable=len(v),coverage=len(v)/len(g),
                           mean_realized=v.realized.mean(),std_realized=v.realized.std(),
                           mean_absolute_error=v.absolute_error.mean(),exact_rate=g.exact.mean()))
    return pd.DataFrame(result)


def plot_parameter_control(measured, summary, selections, title):
    """Four parameter rows, with a column per selected study/method.

    Bubble areas encode repeated (requested, realized) pairs; diagonal denotes
    perfect control. Missing observations are shown as coverage, not imputed.
    """
    fig, axes=plt.subplots(4,len(selections),figsize=(3.45*len(selections),10.5),
                          squeeze=False,layout="constrained")
    fig.suptitle(title,fontsize=15,fontweight="bold")
    # Share axes and a bubble scale within each parameter row, so comparisons
    # across methods are visually meaningful.
    selected = pd.concat([measured[(measured.archive==a)&(measured.study==s)&
                    (measured.method==m)] for a,s,m,_ in selections])
    scales = {}
    for param in PARAMETERS:
        g=selected[selected.parameter==param];valid=g[g.measurable]
        values=np.concatenate([g.requested.to_numpy(float),valid.realized.to_numpy(float)])
        lo,hi=values.min(),values.max()
        counts=valid.groupby(["archive","study","method","requested","realized"]).size()
        scales[param]=(lo,hi,max(1,int(counts.max())) if len(counts) else 1,sorted(g.requested.unique()))
    for j,(archive,study,method,label) in enumerate(selections):
        d=measured[(measured.archive==archive)&(measured.study==study)&(measured.method==method)]
        s=summary[(summary.archive==archive)&(summary.study==study)&(summary.method==method)&(summary.split=="all")]
        for i,(param,name) in enumerate(zip(PARAMETERS,PARAMETER_NAMES)):
            ax=axes[i,j]; g=d[d.parameter==param]; stat=s[s.parameter==param].iloc[0]
            valid=g[g.measurable]
            pairs=valid.groupby(["requested","realized"]).size().reset_index(name="count")
            lo,hi,max_count,ticks=scales[param]
            pad=max(.24,(hi-lo)*.06)
            ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],color="#b0b5bd",linestyle="--",lw=1,zorder=0)
            ax.scatter(pairs.requested,pairs.realized,s=14+65*np.sqrt(pairs["count"]/max_count),
                       c="#3378a8",alpha=.72,edgecolor="white",linewidth=.45)
            ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel="Requested" if i==3 else None,
                   ylabel=f"{name}\nActual" if j==0 else None)
            ax.set_xticks(ticks)
            if param != "ray_length": ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if i==0: ax.set_title(label,fontsize=10,fontweight="bold")
            r="n/a" if pd.isna(stat.pearson) else f"{stat.pearson:.2f}"
            e="n/a" if pd.isna(stat.mean_absolute_error) else f"{stat.mean_absolute_error:.2f}"
            ax.text(.02,.98,f"r={r} · MAE={e}\nmeas. {stat.coverage:.0%} · exact {stat.exact_rate:.0%}",
                    transform=ax.transAxes,ha="left",va="top",fontsize=7,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.87,pad=2))
            ax.grid(alpha=.17)
    return fig


PLOT_GROUPS={
    "simple":("Simple family: control across independent decoding seeds",[
        ("main","directed","initial","Native decoder"),
        ("main","directed","projected_feature","Embedding-only search"),
        ("main","directed","projected_directed","Grammar-directed search")]),
    "grid":("Four-parameter grid: learned versus structured search",[
        ("main","grid-directed","initial","Native decoder"),
        ("main","grid-directed","component_grammar","Ordinary grammar search"),
        ("main","grid-directed","component_directed","Grammar-directed search"),
        ("main","grid-directed","component_directed_balanced","Directed + ray balancing")]),
    "motif":("Simple family: matched learned proposal comparison",[
        ("main","scaffold","initial","Whole-graph proposal"),
        ("main","motif","initial","Motif-conditioned proposal"),
        ("main","motif","adaptive_grammar","Motif + adaptive gate")]),
    "grid_pilot":("Four-parameter grid: matched lower-budget proposal pilot",[
        ("pilot","grid-whole-small","initial","Whole-graph proposal"),
        ("pilot","grid-motif-small","initial","Motif-conditioned proposal"),
        ("pilot","grid-motif-small","projected_initial","Motif + count projection")]),
    "grid_replication":("Four-parameter grid: independent directed-search replication",[
        ("replication","grid-directed","initial","Native decoder"),
        ("replication","grid-directed","component_grammar","Ordinary grammar search"),
        ("replication","grid-directed","component_directed","Grammar-directed search")]),
}


def analyze_archive(archive_root, output):
    root=Path(archive_root); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    frames=[]
    for name,folder in (("main","artificial_grammar"),("pilot","artificial_grammar_pilot"),
                        ("replication","artificial_grammar_replication")):
        rows,_=load_results(root/folder)
        frames.append(measure_rows(rows,name))
    measured=pd.concat(frames,ignore_index=True)
    summary=parameter_summary(measured)
    measured.to_csv(output/"per_graph_parameters.csv.gz",index=False,
                    compression={"method":"gzip","mtime":0})
    # Keep local plain CSVs for inspection, and versionable compressed tables
    # for checkouts whose repository policy ignores PNG/CSV files.
    def write_table(table,name):
        table.to_csv(output/f"{name}.csv",index=False)
        table.to_csv(output/f"{name}.csv.gz",index=False,
                     compression={"method":"gzip","mtime":0})
    write_table(summary,"summary")
    write_table(by_request(measured),"by_requested_value")
    # Seeds 101 and 103 share the same grid-direct protocol and method budget.
    # Pool only the common native and directed methods, not post-hoc repairs.
    combined=measured[(measured.study=="grid-directed") &
                      measured.archive.isin(["main","replication"]) &
                      measured.method.isin(["initial","component_directed"])].assign(archive="combined")
    combined_summary=parameter_summary(combined)
    write_table(combined_summary,"matched_grid_two_seed")
    fig=plot_parameter_control(combined,combined_summary,[
        ("combined","grid-directed","initial","Native decoder"),
        ("combined","grid-directed","component_directed","Grammar-directed search")],
        "Four-parameter grid: matched two-seed control")
    fig.savefig(output/"grid_two_seed.png",dpi=140);plt.close(fig)
    for key,(title,selections) in PLOT_GROUPS.items():
        fig=plot_parameter_control(measured,summary,selections,title)
        fig.savefig(output/f"{key}.png",dpi=140);plt.close(fig)
    return measured,summary


def analyze_wide_archive(directory, output=None):
    """Re-score complete wide-grid runs, retaining four levels per parameter."""
    root=Path(directory)
    output=Path(output) if output is not None else root
    output.mkdir(parents=True,exist_ok=True)
    rows,metadata=load_results(root)
    validation=validate(rows,metadata)
    measured=measure_rows(rows,"wide")
    stats=parameter_summary(measured)
    tables={"parameter_summary":stats,"by_requested_value":by_request(measured),
            "per_graph_parameters":measured}
    for name,table in tables.items():
        table.to_csv(output/f"{name}.csv",index=False)
        table.to_csv(output/f"{name}.csv.gz",index=False,
                     compression={"method":"gzip","mtime":0})
    (output/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    selections=[]
    for study,method,label in [
        ("whole","initial","Whole-graph proposal"),
        ("motif","initial","Motif-conditioned proposal"),
        ("motif","projected_initial","Motif + count projection"),
        ("motif","component_directed","Motif + directed search"),
    ]:
        if ((measured.study==study)&(measured.method==method)).any():
            selections.append(("wide",study,method,label))
    if selections:
        fig=plot_parameter_control(measured,stats,selections,
            "Wide grid: four values for each structural parameter")
        fig.savefig(output/"wide_parameter_control.png",dpi=140)
        plt.close(fig)
    return rows,metadata,measured,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root",type=Path,default=Path("docs/experiments/artificial"))
    parser.add_argument("--output",type=Path,default=Path("docs/experiments/artificial/artificial_parameter_control"))
    args=parser.parse_args()
    measured,summary=analyze_archive(args.archive_root,args.output)
    print(f"Scored {len(measured)//4} graphs, {len(measured)} parameter requests, {len(summary)} summary rows.")


if __name__=="__main__":
    main()
