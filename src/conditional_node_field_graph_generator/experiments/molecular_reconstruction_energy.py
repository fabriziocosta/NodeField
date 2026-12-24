"""Train a reconstruction-aware conditional NodeField energy.

Denoising score matching learns gradients around node sets, but does not
explicitly rank graph realizations by their agreement with the query. Fit
a separate copy of the learned field using pairs of *real training graph*
node sets at the same inferred N/E, ordered by actual NSPPK relative error.
No held-out condition, graph or evaluation candidate participates in fit.
The original generation field is unchanged.
"""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.sparse import vstack
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case,typed_graph,read_json_gz
from conditional_node_field_graph_generator.experiments.molecular_field_energy_diagnostic import batch_energy
from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule

def graph_block(kernel,smiles,xs,cap):
    cases=[parse_case(s) for s in smiles]
    graphs=[typed_graph(c.atoms,c.adjacency) for c in cases]
    roots=kernel.root_kernel.transform(graphs);local=kernel.local_kernel.transform(graphs)
    x=np.zeros((len(cases),cap,len(xs.scale_)),np.float32);p=np.zeros((len(cases),cap),bool)
    for i,(a,b) in enumerate(zip(local,roots)):
        raw=kernel.project(a,b).toarray().astype(float);n=len(raw)
        x[i,:n]=xs.transform(raw);p[i,:n]=True
    q=np.stack([np.asarray(r.sum(axis=0)).ravel() for r in roots]).astype(np.float32)
    return x,p,q

def fit_candidates(q,seed=17,count=32):
    """Exact same-N/E nearest-neighbor negatives and random negatives."""
    rng=np.random.default_rng(seed);near=np.tile(np.arange(len(q))[:,None],(1,count*2));dist=np.zeros_like(near,dtype=np.float32)
    keys=q[:,:2].astype(int);usable=[]
    for pair in np.unique(keys,axis=0):
        ix=np.flatnonzero(np.all(keys==pair,axis=1))
        if len(ix)<2:continue
        r=q[ix];norm=np.linalg.norm(r,axis=1).clip(1e-12)
        d2=np.maximum(0,(norm[:,None]**2+norm[None,:]**2-2*r@r.T))/norm[:,None]**2
        np.fill_diagonal(d2,np.inf)
        for j,i in enumerate(ix):
            d=d2[j];order=np.argsort(d)[:min(count,len(ix)-1)]
            hard=rng.choice(order,count,replace=True);random=rng.choice(np.flatnonzero(np.isfinite(d)),count,replace=True)
            choice=np.r_[hard,random]
            near[i]=ix[choice];dist[i]=np.sqrt(d[choice]);usable.append(i)
    return near,dist,np.asarray(usable,int)

def energy(model,x,c,m):
    h=model._encode_with_condition(x,c,node_mask=m)
    return (model.potential_head(h).squeeze(-1)*m).sum(1)/m.sum(1)

def run(source,cohort,scalers,output,results,train_size,steps,workers,seed):
    torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    path=source/"evaluation-model.pkl"
    if not path.exists():path=source/".field_eval.pkl"
    with path.open("rb") as f:ev=load_trusted_artifact(f)
    with Path(scalers).open("rb") as f:xs,ys,signature=load_trusted_artifact(f)
    base=torch.load(next((source/"field").glob("**/last.ckpt")),map_location="cpu",weights_only=False)
    state=torch.load(source/"proposal_aware.pt",map_location="cpu",weights_only=True)
    if bytes(signature)!=bytes(state.pop("proposal_scaler_signature")):raise ValueError("Scaler schema mismatch.")
    config=dict(base["hyper_parameters"]);config["normalize_node_inputs"]=False
    model=ConditionalNodeFieldModule(**config);model.load_state_dict(state,strict=True)
    corpus=read_json_gz(cohort)["train"][:train_size]
    cache=output/"train_arrays.npz"
    if cache.exists():
        z=np.load(cache);x,p,q=z["x"],z["p"],z["q"]
    else:
        now=time.perf_counter()
        with parallel_config(backend="loky",inner_max_num_threads=1):
            stream=Parallel(n_jobs=workers,return_as="generator",batch_size=1)(delayed(graph_block)(
                ev.raw.node_kernel,corpus[i:i+64],xs,model.number_of_rows_per_example) for i in range(0,len(corpus),64))
            out=[]
            for i,b in enumerate(stream,1):
                out.append(b)
                if i%16==0:print(f"Critic training encodes {min(i*64,len(corpus))}/{len(corpus)} in {time.perf_counter()-now:.1f}s",flush=True)
        x,p,q=(np.concatenate([b[j] for b in out]) for j in range(3))
        np.savez_compressed(cache,x=x,p=p,q=q)
    c=ys.transform(np.c_[q,q[:,0],q[:,1]/2]).astype(np.float32)
    near,dist,usable=fit_candidates(q,seed)
    print(f"Energy calibration {len(usable)}/{len(q)} training graphs have N/E-matched negatives",flush=True)
    # Deterministic training-development split, query indices only.
    perm=rng.permutation(usable);dev=perm[:max(1,len(perm)//10)];train=perm[max(1,len(perm)//10):]
    X,P,C=torch.as_tensor(x),torch.as_tensor(p),torch.as_tensor(c)
    def sample(indices,b):
        i=rng.choice(indices,b,replace=True)
        j,k=rng.integers(0,near.shape[1],size=(2,b))
        a,bidx=near[i,j].copy(),near[i,k].copy();da,db=dist[i,j].copy(),dist[i,k].copy()
        exact=rng.random(len(i))<.35;a[exact]=i[exact];da[exact]=0
        return i,a,bidx,torch.as_tensor(db-da,dtype=torch.float32)
    fixed=sample(dev,min(512,len(dev)))
    def metrics():
        model.eval()
        errs=[];acc=[]
        with torch.no_grad():
            for start in range(0,len(fixed[0]),64):
                i,a,b,d=[v[start:start+64] for v in fixed]
                delta=energy(model,X[b],C[i],P[b])-energy(model,X[a],C[i],P[a])
                not_tie=d.abs()>1e-5
                errs.extend((delta-4*d).abs().tolist());acc.extend((delta[not_tie]*d[not_tie]>0).tolist())
        return dict(mae=float(np.mean(errs)),pair_accuracy=float(np.mean(acc)))
    before=metrics();print("Before:",before,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);model.train();now=time.perf_counter()
    for step in range(steps):
        i,a,b,d=sample(train,32)
        delta=energy(model,X[b],C[i],P[b])-energy(model,X[a],C[i],P[a])
        loss=F.smooth_l1_loss(delta,4*d)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if (step+1)%200==0:print(f"Critic {step+1}/{steps}, loss {loss.item():.4f} in {time.perf_counter()-now:.1f}s",flush=True)
    after=metrics();print("After:",after,flush=True)
    torch.save({**{k:v.detach().cpu() for k,v in model.state_dict().items()},"proposal_scaler_signature":signature},output/"reconstruction_energy.pt")
    # A separate fixed fresh test of existing candidate rankings, not
    # additional training. Compare the actual raw-error rank.
    import pandas as pd,json
    with (source/"proposal-packets.pkl").open("rb") as f:packet=load_trusted_artifact(f)
    cond={}
    for proposal,target,r in packet["tasks"]:
        v=np.asarray(proposal["q"],float);cond[int(r["target_id"])]=np.r_[v,v[0],v[1]/2]
    df=pd.DataFrame(read_json_gz(results)["rows"])
    df=df[df.valid & df.realized_n.eq(df.target_n)].drop_duplicates(["target_id","smiles"]).copy()
    df["energy_calibrated"]=batch_energy(model,xs,ys,ev,[(r.target_id,r.atoms,r.adjacency) for r in df.itertuples()],cond)
    log=[]
    for i,g in df.groupby("target_id"):
        if len(g)<2:continue
        lo=g.sort_values(["energy_calibrated","smiles"]).iloc[0];raw=g.sort_values(["raw_relative_l2","smiles"]).iloc[0]
        log.append(dict(target_id=i,candidates=len(g),spearman=g.energy_calibrated.corr(g.raw_relative_l2,method="spearman"),
             energy_cosine=lo.graph_cosine,energy_l2=lo.raw_relative_l2,raw_cosine=raw.graph_cosine,raw_l2=raw.raw_relative_l2,
             mean_cosine=g.graph_cosine.mean(),mean_l2=g.raw_relative_l2.mean()))
    d=pd.DataFrame(log);d.to_csv(output/"ranking.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    m=d.mean(numeric_only=True).to_dict()
    result=dict(training_graphs=len(corpus),dev_before=before,dev_after=after,candidates=len(df),conditions=len(d),test=m)
    (output/"diagnostic.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["source","cohort","scalers","output","results"]:p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--train-size",type=int,default=6000);p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--workers",type=int,default=3);p.add_argument("--seed",type=int,default=914)
    a=p.parse_args();run(a.source,a.cohort,a.scalers,a.output,a.results,a.train_size,a.steps,a.workers,a.seed)
