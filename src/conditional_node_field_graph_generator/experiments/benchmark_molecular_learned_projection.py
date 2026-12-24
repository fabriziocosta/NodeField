"""Learned reverse law vs analytic affine projection on identical proposals.

Perturb actual *generated* held-out node sets away from their exact sum,
without reference graphs. Both correction methods receive the same requested
condition and starting rows. The learned map was trained from actual node
sets, with no known additive-coordinate indices or sum formula.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_reverse_condition import OUT,load_reverse
from conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition import QUERY
from conditional_node_field_graph_generator.condition_projection import project_set_condition
from conditional_node_field_graph_generator.joint_set import project_root_sum

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--query",type=Path,default=QUERY)
    p.add_argument("--map",type=Path,default=OUT/"reverse_projected.pt")
    p.add_argument("--output",type=Path,default=OUT/"learned_projection_benchmark")
    p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=815)
    p.add_argument("--perturbation",type=float,default=.1);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    d=load_trusted_artifact(open(a.query/"proposal-packets.pkl","rb"));ev=load_trusted_artifact(open(a.query/"evaluation-model.pkl","rb"))
    model=load_reverse(a.map);specs=d["tasks"];n=np.asarray([len(x[0]["atoms"]) for x in specs])
    q=np.stack([x[0]["q"] for x in specs]);goal=(ev.raw.node_kernel.graph_projection(q)-n[:,None]*ev.node_scaler.mean_[32:])/ev.node_scaler.scale_[32:]
    rows=[]
    for size in np.unique(n):
        ix=np.flatnonzero(n==size);x=torch.as_tensor(np.stack([specs[j][0]["z"] for j in ix]),dtype=torch.float32)
        g=torch.as_tensor(goal[ix],dtype=torch.float32);mask=torch.ones(x.shape[:2],dtype=torch.bool)
        # Same generic noise plus per-graph translational mismatch, no target graph.
        noise=a.perturbation*(torch.randn_like(x)+torch.randn(len(x),1,x.shape[-1]))
        start=x+noise
        t=time.perf_counter();analytic=project_root_sum(start,mask,g,32);analytic_s=time.perf_counter()-t
        t=time.perf_counter();learned=project_set_condition(model,start,mask,g/size,steps=1,damping=0.,max_rmse=None,
          backtracking_steps=0,tolerance=1e-8);learned_s=time.perf_counter()-t
        for j,k in enumerate(ix):
            err=learned.nodes[j]-analytic[j]
            rows.append(dict(target_id=int(specs[k][2]["target_id"]),n=int(size),
                before_known_relative=float((start[j,:,32:].sum(0)-g[j]).norm()/g[j].norm().clamp_min(1e-8)),
                analytic_known_relative=float((analytic[j,:,32:].sum(0)-g[j]).norm()/g[j].norm().clamp_min(1e-8)),
                learned_known_relative=float((learned.nodes[j,:,32:].sum(0)-g[j]).norm()/g[j].norm().clamp_min(1e-8)),
                learned_condition_before=float(learned.before[j]),learned_condition_after=float(learned.after[j]),
                projection_delta_rmse=float(err.square().mean().sqrt()),projection_delta_max=float(err.abs().max()),
                analytic_displacement=float((analytic[j]-start[j]).square().mean().sqrt()),
                learned_displacement=float(learned.displacement_rmse[j]),analytic_s=analytic_s/len(ix),learned_s=learned_s/len(ix)))
    df=pd.DataFrame(rows);df.to_csv(a.output/"measurements.csv",index=False)
    report=dict(requests=len(df),perturbation=a.perturbation,before_mean=float(df.before_known_relative.mean()),
                learned_after_mean=float(df.learned_known_relative.mean()),analytic_after_mean=float(df.analytic_known_relative.mean()),
                mean_projection_rmse=float(df.projection_delta_rmse.mean()),max_projection_abs=float(df.projection_delta_max.max()),
                mean_analytic_ms=float(df.analytic_s.mean()*1000),mean_learned_ms=float(df.learned_s.mean()*1000),
                max_rmse_difference=float(np.max(np.abs(df.analytic_displacement-df.learned_displacement))))
    (a.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n");print(report,flush=True)

if __name__=="__main__":main()
