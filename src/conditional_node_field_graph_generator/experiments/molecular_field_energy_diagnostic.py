"""Does the learned conditional energy actually rank graph reconstructions?

Reconstruct MinMax coordinates from the original *training* cohort and
fitted root kernel, checking the refiner's saved scaler signature. Then
re-embed valid decoded candidates and compare their energy to their raw
NSPPK error at a fixed condition. This is a post-generation diagnostic,
not a target-graph oracle or a trained-on-test ranker.
"""
from __future__ import annotations
import argparse,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.sparse import vstack
from sklearn.preprocessing import MinMaxScaler
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,parse_case,typed_graph
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import CombinedRootNodeKernel

def block_extrema(kernel,smiles):
    cases=[parse_case(s) for s in smiles]
    graphs=[typed_graph(c.atoms,c.adjacency) for c in cases]
    roots=kernel.root_kernel.transform(graphs)
    local=kernel.local_kernel.transform(graphs)
    x=vstack([kernel.project(a,b) for a,b in zip(local,roots)]).toarray().astype(float)
    q=np.stack([np.asarray(r.sum(axis=0)).ravel() for r in roots]).astype(float)
    y=np.c_[q,[len(c.atoms) for c in cases],[int(np.count_nonzero(np.triu(c.adjacency,1))) for c in cases]]
    # Training uses zero-padded rows.
    return np.minimum(0,x.min(0)),np.maximum(0,x.max(0)),y.min(0),y.max(0)

def calibration(kernel,smiles,workers,capacity,input_dim,condition_dim,signature):
    if not isinstance(kernel,CombinedRootNodeKernel):raise ValueError("Requires additive root kernel")
    chunks=[smiles[i:i+64] for i in range(0,len(smiles),64)]
    t=time.perf_counter()
    results=[]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as="generator_unordered",batch_size=1)(
           delayed(block_extrema)(kernel,c) for c in chunks)
        for i,b in enumerate(stream,1):
            results.append(b)
            if i%20==0:print(f"Calibration {i}/{len(chunks)} {time.perf_counter()-t:.1f}s",flush=True)
    xmin=np.min([r[0] for r in results],0);xmax=np.max([r[1] for r in results],0)
    ymin=np.min([r[2] for r in results],0);ymax=np.max([r[3] for r in results],0)
    xs=MinMaxScaler().fit(np.stack([xmin,xmax]));ys=MinMaxScaler().fit(np.stack([ymin,ymax]))
    digest=hashlib.sha256()
    digest.update(str((capacity,input_dim,condition_dim)).encode())
    for scaler in (xs,ys):
        for value in (scaler.scale_,scaler.min_):
            value=np.asarray(value,dtype="<f8")
            digest.update(str(value.shape).encode());digest.update(value.tobytes())
    if bytes(signature)!=digest.digest():
        raise ValueError("Recovered coordinates do not match trained field scaler signature; refuse evaluation.")
    print("Exact training scaler signature verified",flush=True)
    return xs,ys

def batch_energy(model,xs,ys,ev,rows,conditions,bs=32):
    import torch
    capacity=model.number_of_rows_per_example
    all_e=[]
    for i in range(0,len(rows),bs):
        block=rows[i:i+bs];z=[];mask=[];q=[]
        for target,atoms,adj in block:
            g=typed_graph(np.asarray(atoms),np.asarray(adj))
            raw=ev.raw.node_kernel.transform([g])[0].toarray().astype(float)
            n=len(raw);p=np.zeros((capacity,raw.shape[1]),np.float32)
            p[:n]=xs.transform(raw);z.append(p)
            mask.append(np.arange(capacity)<n);q.append(conditions[int(target)])
        x=torch.as_tensor(np.asarray(z),dtype=torch.float32)
        m=torch.as_tensor(np.asarray(mask),dtype=torch.bool)
        c=torch.as_tensor(ys.transform(np.asarray(q)),dtype=torch.float32)
        with torch.no_grad():
            tok=model._encode_with_condition(x,c,node_mask=m)
            phi=(model.potential_head(tok).squeeze(-1)*m).sum(1)/m.sum(1)
        all_e.extend(phi.numpy())
    return np.asarray(all_e)

def run(source,cohort,results,dest,workers):
    import torch
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    torch.set_num_threads(1)
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    path=source/"evaluation-model.pkl"
    if not path.exists():path=source/".field_eval.pkl"
    with path.open("rb") as f:ev=load_trusted_artifact(f)
    with (source/"proposal-packets.pkl").open("rb") as f:pack=load_trusted_artifact(f)
    ckpt=next((source/"field").glob("**/last.ckpt"))
    base=torch.load(ckpt,map_location="cpu",weights_only=False)
    sd=torch.load(source/"proposal_aware.pt",map_location="cpu",weights_only=True)
    config=dict(base["hyper_parameters"]);config["normalize_node_inputs"]=False
    model=ConditionalNodeFieldModule(**config)
    signature=sd.pop("proposal_scaler_signature")
    model.load_state_dict(sd,strict=True);model.eval()
    train=read_json_gz(cohort)["train"][:pack["size"]]
    cp=dest/"scalers.pkl"
    if cp.exists():
        with cp.open("rb") as f:xs,ys,stored=load_trusted_artifact(f)
        if bytes(stored)!=bytes(signature):raise ValueError("Scaler cache mismatch")
    else:
        xs,ys=calibration(ev.raw.node_kernel,train,workers,model.number_of_rows_per_example,
                           model.input_feature_dimension,model.condition_feature_dimension,signature)
        with cp.open("wb") as f:cloudpickle.dump((xs,ys,signature),f)
    if not results:
        print("Calibration completed; supply --results for ranking",flush=True);return
    condition={}
    for p,t,r in pack["tasks"]:
        if int(r["target_id"]) not in condition:
            q=np.asarray(p["q"],float)
            condition[int(r["target_id"])]=np.r_[q,q[0],q[1]/2]
    data=read_json_gz(results);df=pd.DataFrame(data["rows"])
    # Compare equal-sized candidates, all actual graphs; each request has
    # exactly the original raw conditioning. Deduplicate molecule identities
    # within each target so timing or method counts cannot bias rank.
    df=df[df.valid & df.realized_n.eq(df.target_n)].drop_duplicates(["target_id","smiles"]).copy()
    df["field_energy"]=batch_energy(model,xs,ys,ev,[(r.target_id,r.atoms,r.adjacency) for r in df.itertuples()],condition)
    df.to_csv(dest/"candidate_energy.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    logs=[]
    for i,g in df.groupby("target_id"):
        if len(g)<2:continue
        low=g.sort_values(["field_energy","smiles"]).iloc[0]
        raw=g.sort_values(["raw_relative_l2","smiles"]).iloc[0]
        logs.append(dict(target_id=i,candidates=len(g),spearman_energy_error=g.field_energy.corr(g.raw_relative_l2,method="spearman"),
                         energy_selected_l2=low.raw_relative_l2,energy_selected_cos=low.graph_cosine,
                         raw_selected_l2=raw.raw_relative_l2,raw_selected_cos=raw.graph_cosine,
                         mean_candidate_l2=g.raw_relative_l2.mean(),mean_candidate_cos=g.graph_cosine.mean()))
    detail=pd.DataFrame(logs);detail.to_csv(dest/"energy_ranking.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(detail.mean(numeric_only=True).round(4).to_string(),flush=True)
    print(f"Evaluated {len(df)} distinct valid candidates for {len(detail)} conditions",flush=True)
    d=detail.mean(numeric_only=True)
    (dest/"README.md").write_text("# Conditional NodeField energy diagnostic\n\n"
        f"Exact training scaler signature verified. {len(df)} distinct valid candidates on {len(detail)} conditions. Lower conditional energy should imply lower actual descriptor error.\n\n"
        f"Mean within-condition Spearman energy vs relative descriptor error: {d.spearman_energy_error:.4f}.\n"
        f"Lowest energy candidate: raw L2 {d.energy_selected_l2:.4f}, cosine {d.energy_selected_cos:.4f}.\n"
        f"Raw-descriptor-best candidate: raw L2 {d.raw_selected_l2:.4f}, cosine {d.raw_selected_cos:.4f}.\n"
        f"Mean candidate: raw L2 {d.mean_candidate_l2:.4f}, cosine {d.mean_candidate_cos:.4f}.\n"
        "The diagnostic does not train a ranker on these held-out conditions. Energy is only compared within each conditioning vector.\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--results",type=Path);p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();run(a.source,a.cohort,a.results,a.dest,a.workers)
