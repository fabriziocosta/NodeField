"""Diagnostic upper bound: reconstruct from known held-out node embeddings.

Never present these as generation from a graph-level vector only. The true
held-out node vectors are deliberately supplied to the decoder as an oracle
to isolate reconstruction error from proposal error. Type inventory and all
edge/atom assignment constraints remain the same inferred ones.
"""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_full_field
from conditional_node_field_graph_generator.experiments.run_molecular_nodefield_conditioning import METHODS,evaluate_field_request
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import write_json_gz,typed_graph,read_json_gz

def run(source,scalers,output,cohort,base,workers):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    path=source/"evaluation-model.pkl"
    if not path.exists():path=source/".field_eval.pkl"
    with path.open("rb") as f:ev=load_trusted_artifact(f)
    with (source/"proposal-packets.pkl").open("rb") as f:packet=load_trusted_artifact(f)
    with Path(scalers).open("rb") as f:xs,ys,signature=load_trusted_artifact(f)
    # Verify the same training coordinates against the proposal-aware field.
    sd=torch.load(source/"proposal_aware.pt",map_location="cpu",weights_only=True)
    if bytes(signature)!=bytes(sd["proposal_scaler_signature"]):raise ValueError("Unverified scaler.")
    torch.set_num_threads(1)
    sd=torch.load(source/"typed_proposal.pt",map_location="cpu",weights_only=True)
    decoder=TypedGraphHead(sd["node.weight"].shape[1],sd["condition.0.weight"].shape[1])
    decoder.load_state_dict(sd,strict=True);decoder.eval()
    qmax=np.maximum(np.abs(ys.data_max_[:-2]),np.abs(ys.data_min_[:-2]))
    qmax=np.where(qmax>0,qmax,1)
    tasks=[]
    for p,t,r in packet["tasks"]:
        if r["variant"]!=base or r["draw"]!=0:continue
        raw=ev.raw.node_kernel.transform([typed_graph(t.atoms,t.adjacency)])[0].toarray().astype(float)
        n=len(raw)
        if int(p["active_n"])!=n:raise ValueError("Oracle versus generated population mismatch")
        x=torch.as_tensor(xs.transform(raw)[None],dtype=torch.float32)
        q=torch.as_tensor(np.asarray(p["q"])[None]/qmax,dtype=torch.float32)
        m=torch.ones((1,n),dtype=torch.bool)
        ap,d,b=decoder.predict(x,q,m)
        ap,d,b=(a.detach().numpy()[0] for a in (ap,d,b))
        desired=np.repeat(np.arange(ap.shape[1]),p["atom_inventory"])
        ii,jj=linear_sum_assignment(-np.log(np.maximum(ap[:,desired],1e-8)))
        atoms=np.empty(n,int);atoms[ii]=desired[jj]
        u,v=np.triu_indices(n,1)
        new=dict(p,atoms=atoms,z=ev.node_scaler.transform(raw).astype(np.float32),atom_prob=ap,
                 prob=b[u,v],degree=d)
        tasks.append((new,t,dict(r,variant="oracle_nodes_typed_decoder")))
    if len(tasks)!=len(packet["targets"]):raise ValueError("Missing oracle requests")
    rows=[];start=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,initializer=initialize_model,initargs=(str(path.resolve()),),
            batch_size=1,return_as="generator_unordered")(delayed(evaluate_full_field)(p,t,r,packet["budget"],
            packet["seed"]+r["target_id"]*packet["draws"]) for p,t,r in tasks)
        for i,res in enumerate(stream,1):
            rows.extend(res)
            if i%8==0:print(f"Oracle nodes {i}/{len(tasks)} {time.perf_counter()-start:.1f}s",flush=True)
    meta=dict(train_size=packet["size"],targets=packet["targets"],draws=1,variants=["oracle_nodes_typed_decoder"],
              methods=METHODS,budget=packet["budget"],oracle_nodes=True,
              exclusion_targets=read_json_gz(cohort).get("exclusion_targets",[]))
    write_json_gz(output/"challenge.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE {len(rows)} oracle diagnostic outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",required=True,type=Path)
    p.add_argument("--scalers",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cohort",required=True,type=Path);p.add_argument("--base",default="typed_proposal_additive_proposal_aware_5_exact_rank")
    p.add_argument("--workers",type=int,default=4);a=p.parse_args();run(a.source,a.scalers,a.output,a.cohort,a.base,a.workers)
