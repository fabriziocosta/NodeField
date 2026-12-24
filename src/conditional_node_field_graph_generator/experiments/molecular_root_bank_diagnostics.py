"""Diagnose whether empirical root matching is limited by dictionary coverage."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz

def bounds(bank):
    q=np.asarray(bank["q"],float);B=bank["bank"];labels=bank["labels"]
    lo=np.zeros_like(q);hi=np.zeros_like(q)
    for t,count in enumerate(bank["atom_counts"]):
        if not count:continue
        rows=B[labels==t]
        if rows.shape[0]==0:raise ValueError("Empty requested atom class.")
        lo+=count*np.asarray(rows.min(axis=0).toarray()).ravel()
        hi+=count*np.asarray(rows.max(axis=0).toarray()).ravel()
    distance=np.maximum(lo-q,0)+np.maximum(q-hi,0)
    lower=float(np.linalg.norm(distance)/np.linalg.norm(q))
    missing=float(np.linalg.norm(q[hi==0])/np.linalg.norm(q))
    return lower,missing

def run(source,dest):
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    with (source/"root-banks.pkl").open("rb") as f:d=load_trusted_artifact(f)
    data=read_json_gz(source/"challenge.json.gz");rows=pd.DataFrame(data["rows"])
    out=[]
    for i,b in d["banks"].items():
        lower,missing=bounds(b)
        r=rows[(rows.target_id==i)&(rows.method=="initial")&(rows.variant=="root_sum")]
        # The interval bound is necessary but not sufficient: satisfying
        # every coordinate interval separately ignores coupled root choices.
        out.append(dict(target_id=i,interval_lower_bound=lower,uncovered_feature_lower_bound=missing,
                        root_sum_relative_l2=r.root_sum_l2.mean(),candidate_roots=len(b["labels"])))
    s=pd.DataFrame(out);s.to_csv(dest/"root_bank_diagnostics.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summary=s.mean(numeric_only=True)
    (dest/"ROOT_BANK_DIAGNOSTIC.md").write_text("# Root dictionary coverage\n\n"
        "Coordinate-wise minimum/maximum possible raw counts under the inferred atom inventory yield a conservative lower bound. This ignores coupled root choices, so it cannot certify realizability.\n\n"
        f"Mean raw root-sum residual: {summary.root_sum_relative_l2:.4f}.\n"
        f"Mean coordinate interval lower bound: {summary.interval_lower_bound:.4f}.\n"
        f"Mean uncovered-feature lower bound: {summary.uncovered_feature_lower_bound:.4f}.\n")
    print(summary.to_string(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--dest",type=Path,required=True)
    a=p.parse_args();run(a.source,a.dest)
