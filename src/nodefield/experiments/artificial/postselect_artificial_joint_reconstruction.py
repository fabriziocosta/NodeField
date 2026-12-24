"""Cheap learned condition-critic selection of already-generated candidates.

No actual grammar error participates in selection. The original initial
candidate is retained on exact predicted-score ties. One-search selection
still spends 96 node encodes even when it returns the initializer; a two-search
portfolio spends 192. The independent checker is evaluated only afterward.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from conditional_node_field_graph_generator.experiments.artificial_joint_critic import load_critic
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_plots import graph_from_row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(".artifacts/artificial_joint_set/wide"))
    a=ap.parse_args();r=a.root
    out=r/"reconstruction_postselection";out.mkdir(exist_ok=True)
    critic=load_critic(r/"critic_onpolicy.pkl")
    def records(exp,method):
        d=json.loads((r/exp/"generation.json").read_text())
        return {v["sample"]:v for v in d["rows"] if v["method"]==method}
    prefix="joint_matched_adapted_head"
    initial=records("reconstruction_onpolicy",prefix+"_initial")
    sources={
        "onpolicy_prior96":records("reconstruction_onpolicy",prefix+"_learned_prior0.005_critic0.03_node_search"),
        "onpolicy_screen496":records("reconstruction_onpolicy_screen",prefix+"_critic0.1_screen4_node_search")
    }
    if (r/"reconstruction_onpolicy_combined_screen/generation.json").exists():
        name=prefix+"_learned_prior0.005_critic0.03_screen4_node_search"
        sources["combined_screen96"]=records("reconstruction_onpolicy_combined_screen",name)
    policies={k:[k] for k in sources}
    policies["portfolio192"]=["onpolicy_prior96","onpolicy_screen496"]
    rows=[]
    # Batch critic predictions for all candidate alternatives once, then select.
    for name,arms in policies.items():
        for sample,init in initial.items():
            candidates=[init]+[sources[k][sample] for k in arms]
            assert all(z["condition"]==init["condition"] and z["draw"]==init["draw"] for z in candidates)
            predicted=critic.predict_graphs([graph_from_row(x) for x in candidates],np.asarray(init["condition"][:4],float))
            chosen=int(np.argmin(predicted)) # initial first: tie retains initial
            c=candidates[chosen];s=score_graph(c["condition"],graph_from_row(c))
            assert s["grammar_error"]==c["error"] and s["exact_class"]==c["exact_class"]
            # Actual spent budget is the sum of all candidate searches, not
            # the encoder count associated only with the selected output.
            spent=sum(x["evaluated"] for x in candidates[1:])
            row=dict(c,method="learned_postselect_"+name,selected_arm=(["initial"]+arms)[chosen],
                     predicted_errors={k:float(v) for k,v in zip(["initial"]+arms,predicted)},
                     evaluated=spent,physical_encodes=spent,seconds=init["seconds"]+sum(max(0,x["seconds"]-init["seconds"]) for x in candidates[1:]),
                     cheap_scorer_calls=sum(x.get("cheap_scorer_calls",0) for x in candidates[1:])+len(candidates))
            rows.append(row)
    meta=dict(seed=914,protocol="wide",draws=2,budget=192,classes=sorted({tuple(v["condition"][:4]) for v in initial.values()}),
              methods=sorted({x["method"] for x in rows}),learned_selection=True,source="frozen onpolicy critic only, initial tie")
    (out/"generation.json").write_text(json.dumps(dict(metadata=meta,rows=rows),allow_nan=False))
    frame=pd.DataFrame(rows)
    summary=frame.groupby("method").agg(draws=("sample","size"),valid=("valid_graph","mean"),exact=("exact_class","mean"),
        mean_error=("error","mean"),evaluated=("evaluated","mean"),selected_initial=("selected_arm",lambda x:(x=="initial").mean()),
        median_seconds=("seconds","median"),cheap_scored=("cheap_scorer_calls","mean")).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    frame.groupby(["method","selected_arm"]).size().rename("draws").reset_index().to_csv(out/"selected_fractions.csv",index=False)
    print(summary.to_string(index=False),flush=True)
    print(frame.groupby(["method","selected_arm"]).size().to_string(),flush=True)
if __name__=="__main__":main()
