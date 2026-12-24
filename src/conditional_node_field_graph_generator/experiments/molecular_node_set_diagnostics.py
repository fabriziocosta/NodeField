"""Post-generation diagnostic: generated node sets vs held-out node sets.

This uses target molecular graphs ONLY after proposal generation and never
feeds their node vectors back into inference. Unordered-set Hungarian
matching in the fitted node coordinate system separates latent proposal
quality from graph decoding/re-embedding quality; exact graph descriptor
conditioning can admit multiple legitimate inverses.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz

def run(root,dest,local_dim=32):
    root,dest=Path(root),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    with (root/"proposal-packets.pkl").open("rb") as f:data=load_trusted_artifact(f)
    with (root/"evaluation-model.pkl").open("rb") as f:ev=load_trusted_artifact(f)
    records=[];targets={}
    for proposal,target,req in data["tasks"]:
        i=req["target_id"]
        if i not in targets:
            targets[i]=ev.encode_batch(target.atoms,[target.adjacency],graph=False)[0][0]
        true=targets[i];pred=np.asarray(proposal["z"]);nt,npred=len(true),len(pred)
        if not npred:continue
        cost=((pred[:,None]-true[None,:])**2).mean(-1)
        a,b=linear_sum_assignment(cost)
        diff=pred[a]-true[b]
        rec=dict(variant=req["variant"],target_id=i,draw=req["draw"],target_n=nt,predicted_n=npred,
                 target_set_rmse=float(np.sqrt(np.mean(diff**2))),
                 target_local_rmse=float(np.sqrt(np.mean(diff[:,:min(local_dim,diff.shape[-1])]**2))),
                 target_additive_rmse=float(np.sqrt(np.mean(diff[:,local_dim:]**2))) if diff.shape[-1]>local_dim else None,
                 matched_atom_fraction=float((np.asarray(proposal["atoms"])[a]==target.atoms[b]).mean()),
                 size_error=npred-nt)
        records.append(rec)
    frame=pd.DataFrame(records);frame.to_csv(dest/"node_set_diagnostic.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    stats=frame.groupby("variant").agg(target_set_rmse=("target_set_rmse","mean"),target_local_rmse=("target_local_rmse","mean"),
        target_additive_rmse=("target_additive_rmse","mean"),matched_atom_fraction=("matched_atom_fraction","mean"),
        requests=("target_set_rmse","count")).reset_index()
    fielddata=read_json_gz(root/f"field-{data['size']}.json.gz")
    r=pd.DataFrame(fielddata["rows"]);s=r[r.method=="graph_raw_only_feasibility"].groupby("variant").agg(
         actual_reembedding_rmse=("node_rmse","mean"),all_graph_cosine=("graph_cosine",lambda x:x.fillna(0).mean())).reset_index()
    stats=stats.merge(s,on="variant",how="left")
    stats.to_csv(dest/"node_set_summary.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(stats.round(4).to_string(index=False),flush=True)
    return stats

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--local-dim",type=int,default=32)
    a=p.parse_args();run(a.source,a.dest,a.local_dim)
