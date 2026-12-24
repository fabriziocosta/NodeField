"""Verify and compare actual artificial generation records across learned arms."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_plots import graph_from_row
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph,flatten_parameter_records


def verify(path):
    d=json.loads((path/"generation.json").read_text());m=d["metadata"];rows=d["rows"]
    assert len({(r["sample"],r["method"]) for r in rows})==len(rows)
    checked=[]
    for r in rows:
        g=graph_from_row(r);s=score_graph(r["condition"],g)
        assert s["exact_class"]==r["exact_class"] and s["grammar_error"]==r["error"]
        assert s["graph_errors"]==r["errors"] and r["evaluated"]<=m["budget"]
        assert r["valid_graph"]
        checked.append(dict(r,parameters=s["parameters"],archive=path.name))
    flat,params=flatten_parameter_records(checked)
    flat.to_csv(path/"parameter_verified.csv",index=False);params.to_csv(path/"parameter_verified_summary.csv",index=False)
    report=dict(rows=len(rows),methods=m["methods"],exact_grammar_recomputed=True,
                all_evaluation_caps_respected=True,all_valid_exact_N_E=bool(all(r["valid_graph"] for r in rows)))
    (path/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(path.name,report,flush=True)
    frame=pd.DataFrame(rows);return frame.assign(experiment=path.name),params


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(".artifacts/artificial_joint_set/wide"))
    args=ap.parse_args();r=args.root
    tables=[];params=[]
    for path in sorted(r.glob("reconstruction*")):
        if (path/"generation.json").exists() and "smoke" not in path.name:
            a,b=verify(path);tables.append(a);params.append(b)
    df=pd.concat(tables,ignore_index=True)
    summary=df.groupby(["experiment","heldout","method"],sort=False).agg(
        draws=("sample","size"),valid=("valid_graph","mean"),exact=("exact_class","mean"),error=("error","mean"),
        motif_counts_correct=("motif_counts_correct","mean"),node_mse=("node_mse","mean"),median_seconds=("seconds","median"),
        mean_evaluated=("evaluated","mean")).reset_index()
    summary.to_csv(r/"reconstruction_comparison.csv",index=False)
    pd.concat(params,ignore_index=True).to_csv(r/"reconstruction_parameters_verified.csv",index=False)
    # Legacy archive comparators are the actual old measured held-out graphs,
    # not a reimplementation or equal-model architectural ablation.
    old=[]
    for study in ("whole","motif"):
        d=json.loads(Path(f".artifacts/artificial_grammar_wide/{study}/wide-211.json").read_text())
        rows=pd.DataFrame(d["rows"]);rows=rows[rows.heldout]
        s=rows.groupby("method",sort=False).agg(draws=("sample","size"),exact=("exact_class","mean"),error=("error","mean"),
                                                motif_counts_correct=("motif_counts_correct","mean")).reset_index()
        s["study"]=study;s["training"]=d["metadata"]["train_count"];s["uses_grammar_repair"]=s.method.str.contains("directed|grammar")
        old.append(s)
    pd.concat(old,ignore_index=True).to_csv(r/"legacy_comparison.csv",index=False)
    # Render the same eight held-out samples for key native and learned-guidance
    # arms, with no handpicked success-only gallery.
    import networkx as nx
    import matplotlib.pyplot as plt
    methods=[
        ("reconstruction","joint_matched_initial","Matched initializer"),
        ("reconstruction","joint_matched_node_search","Node only"),
        ("reconstruction_regularized","joint_matched_learned_prior0.005_node_search","Node + learned head .005"),
        ("reconstruction","joint_realizable_initial","Realization initializer"),
        ("reconstruction_matched_adapted","joint_matched_adapted_head_initial","Matching + adapted head"),
        ("reconstruction_adapted","joint_realizable_adapted_head_learned_prior0.02_node_search","Realization + adapted head prior"),
    ]
    if "reconstruction_critic" in set(df.experiment):
        methods.extend([("reconstruction_critic","joint_matched_critic0.01_node_search","Node + condition critic .01"),
                        ("reconstruction_critic","joint_realizable_critic0.01_node_search","Realization + critic .01")])
    if "reconstruction_onpolicy_combined_screen" in set(df.experiment):
        methods.append(("reconstruction_onpolicy_combined_screen","joint_matched_adapted_head_learned_prior0.005_critic0.03_screen4_node_search","On-policy + head + screened"))
    if "reconstruction_known_checker96" in set(df.experiment):
        methods.extend([("reconstruction_known_checker96","joint_matched_adapted_head_known_checker0.1_node_search","Known checker 96 (oracle)"),
                        ("reconstruction_known_checker256","joint_matched_adapted_head_known_checker0.1_node_search","Known checker 256 (oracle)")])
    samples=sorted(set(df[(df.experiment=="reconstruction") & df.heldout]["sample"]))
    samples=samples[::max(1,len(samples)//8)][:8]
    fig,ax=plt.subplots(len(methods),len(samples),figsize=(2.7*len(samples),2.3*len(methods)),squeeze=False)
    colors=["#d95b59","#397bb9","#389a72"]
    for i,(exp,m,label) in enumerate(methods):
        for j,sample in enumerate(samples):
            a=ax[i,j];a.axis("off");sel=df[(df.experiment==exp)&(df.method==m)&(df["sample"]==sample)]
            if not len(sel):continue
            q=sel.iloc[0].to_dict();g=graph_from_row(q);nx.draw_networkx(g,nx.spring_layout(g,seed=914),
                node_color=[colors[d["label"]//3] for _,d in g.nodes(data=True)],node_size=55,width=.7,with_labels=False,ax=a)
            if i==0:a.set_title(str(tuple(q["condition"][:4])),fontsize=9)
            a.text(.5,-.07,f"error {q['error']:.0f}"+(" ✓" if q['exact_class'] else ""),transform=a.transAxes,ha="center",fontsize=9)
            if j==0:a.text(-.06,.5,label,transform=a.transAxes,rotation=90,ha="right",va="center",fontsize=9)
    fig.tight_layout();fig.savefig(r/"comparison_gallery.png",dpi=145);plt.close(fig)
    print(summary.to_string(index=False),flush=True)

if __name__=="__main__":main()
