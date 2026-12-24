"""Train a joint typed decoder for empirical additive-root proposals.

Replay exactly the same selected rooted node vectors through a transformer
decoder conditioned on the full original NSPPK vector. Train on all known
training graphs, perturbing each node with a nearby *real* same-atom,
same-degree root from another training graph to approximate dictionary
proposal errors. No test node representations are used for fitting.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import vstack
from sklearn.preprocessing import MaxAbsScaler
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,parse_case,executor_map,solve_typed_graph
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,ELEMENTS
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import fit_typed_decoder
from conditional_node_field_graph_generator.experiments.replay_molecular_root_neighbors import find_bank_rows
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model
from scipy.sparse import csr_matrix

def encode_training_chunk(cases,kernel):
    graphs=[typed_graph(a,b) for a,b in cases]
    locals_=kernel.local_kernel.transform(graphs);roots=kernel.root_kernel.transform(graphs)
    rows=[kernel.project(a,b) for a,b in zip(locals_,roots)]
    q=[csr_matrix(r.sum(0)) for r in roots]
    return rows,q

def empirical_corruption(flat,labels,degrees,owners,seed=914,candidates=32):
    rng=np.random.default_rng(seed);out=flat.copy()
    for a in np.unique(labels):
        for d in np.unique(degrees[labels==a]):
            ids=np.flatnonzero((labels==a)&(degrees==d))
            if len(ids)<2:continue
            for start in range(0,len(ids),256):
                ix=ids[start:start+256];bank=ids[rng.integers(len(ids),size=(len(ix),candidates))]
                cost=((flat[bank]-flat[ix,None,:])**2).mean(-1)
                cost[owners[bank]==owners[ix,None]]=np.inf
                order=np.argmin(cost,axis=1);valid=np.isfinite(cost[np.arange(len(ix)),order])
                out[ix[valid]]=flat[bank[np.arange(len(ix))[valid],order[valid]]]
    return out

def make_training(gen,train,workers,seed):
    chunks=[train[i:i+64] for i in range(0,len(train),64)];now=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        data=Parallel(n_jobs=workers,batch_size=1)(delayed(encode_training_chunk)(
              [(c.atoms,c.adjacency) for c in chunk],gen.raw.node_kernel) for chunk in chunks)
    node=[];qs=[]
    for a,b in data:node.extend(a);qs.extend(b)
    q=vstack(qs).tocsr();qscale=MaxAbsScaler().fit(q);qq=qscale.transform(q).toarray().astype(np.float32)
    ns=np.array([len(c.atoms) for c in train]);cap=int(ns.max());off=np.r_[0,np.cumsum(ns)]
    flat=gen.node_scale.transform(vstack(node).toarray()).astype(np.float32)
    atom=np.concatenate([c.atoms for c in train]);degree=np.concatenate([(c.adjacency>0).sum(1) for c in train]);owner=np.repeat(np.arange(len(train)),ns)
    proposed=empirical_corruption(flat,atom,degree,owner,seed)
    x=np.zeros((len(train),cap,flat.shape[-1]),np.float32);z=np.zeros_like(x)
    labels=np.zeros((len(train),cap),np.int64);adj=np.zeros((len(train),cap,cap),np.int64);mask=np.arange(cap)[None]<ns[:,None]
    for i,c in enumerate(train):
        x[i,:ns[i]]=flat[off[i]:off[i+1]];z[i,:ns[i]]=proposed[off[i]:off[i+1]]
        labels[i,:ns[i]]=c.atoms;adj[i,:ns[i],:ns[i]]=c.adjacency
    print(f"Prepared {len(train):,} empirical-corruption training graphs in {time.perf_counter()-now:.1f}s",flush=True)
    return tuple(torch.as_tensor(t) for t in (x,z,qq,mask,labels,adj)),qscale

def evaluate(gen,p,target,req,budget,seed):
    q,atoms,z,deg,bonds,edges,pair_probs,neighbors=p
    t=time.perf_counter()
    _,a=solve_typed_graph(atoms,pair_probs,deg,edges,bond_count_prior=bonds,required_edge_count=edges,
                          neighbor_inventory=neighbors,neighbor_inventory_weight=.8,time_limit=6.)
    rows=[gen.score(atoms,a,z,q,target,"initial",time.perf_counter()-t,0,req)]
    for method in ("graph_raw_plus_feasibility","graph_raw_only_feasibility"):
        t=time.perf_counter();b,e=(None,0) if a is None else gen.refine(atoms,a,z,q,method,budget,seed)
        rows.append(gen.score(atoms,b,z,q,target,method,time.perf_counter()-t,e,req))
    return rows

def run(source,cohort,out,workers,steps,budget,variants,seed):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    with (source/"root-banks.pkl").open("rb") as f:d=load_trusted_artifact(f)
    modelpath=source/"evaluation-model.pkl"
    with modelpath.open("rb") as f:gen=load_trusted_artifact(f)
    m=read_json_gz(cohort);train=executor_map(parse_case,m["train"][:d["size"]],workers)
    assert {c.smiles for c in train}==gen.train_smiles
    training,qscale=make_training(gen,train,workers,seed)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    decoder,loss=fit_typed_decoder(training,device=device,steps=steps,batch_size=64,seed=seed,proposal_fraction=.75)
    del training,train
    torch.save(dict(state={k:v.detach().cpu() for k,v in decoder.state_dict().items()}),out/"root_typed_decoder.pt")
    tasks=[];new_variants=[]
    for base in variants:
        for use_neighbors in (False,True):
            name=base+("_typed_neighbors" if use_neighbors else "_typed")
            new_variants.append(name)
            for p,t,r in d["tasks"]:
                if r["variant"]!=base:continue
                q,a,z,deg,bonds,edges,a0,*_=p
                if a0 is not None:raise ValueError("Typed replay expects selected root nodes.")
                qq=qscale.transform(q[None]).astype(np.float32)
                x=torch.as_tensor(z[None],device=device);mask=torch.ones((1,len(z)),dtype=torch.bool,device=device)
                ap,dd,pair=decoder.predict(x,torch.as_tensor(qq,device=device),mask)
                u,v=np.triu_indices(len(z),1);probs=pair[0,u,v].detach().cpu().numpy()
                degrees=dd[0].detach().cpu().numpy()
                bank=d["banks"][r["target_id"]];neigh=None
                if use_neighbors:
                    selected=find_bank_rows(z,bank,a,deg);neigh=bank["neighbors"][selected]
                tasks.append(((q,a,z,degrees,bonds,edges,probs,neigh),t,dict(r,variant=name)))
    print("Typed root replay: prepared",len(tasks),"requests",flush=True)
    del decoder,d
    import gc,psutil;gc.collect()
    if device=="mps":torch.mps.empty_cache()
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(500*1024**2+2*modelpath.stat().st_size))))
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import evaluate_typed_root_replay
    print(f"Typed root replay in {w} CPU processes",flush=True)
    result=[];now=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        if w==1:stream=(evaluate(gen,p,t,r,budget,seed+r["target_id"]*2+r["draw"]) for p,t,r in tasks)
        else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(modelpath.resolve()),),
             batch_size=1,return_as="generator_unordered")(delayed(evaluate_typed_root_replay)(p,t,r,budget,seed+r["target_id"]*2+r["draw"]) for p,t,r in tasks)
        for i,x in enumerate(stream,1):
            result.extend(x)
            if i%8==0 or i==len(tasks):print(f"Typed root replay {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    source_meta=read_json_gz(source/"challenge.json.gz")["metadata"]
    meta=dict(train_size=source_meta["train_size"],targets=source_meta["targets"],draws=source_meta["draws"],variants=new_variants,
              methods=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility"),budget=budget,
              decoder_steps=steps,training_loss_first=float(np.mean(loss[:100])),training_loss_last=float(np.mean(loss[-100:])))
    if "exclusion_targets" in source_meta:meta["exclusion_targets"]=source_meta["exclusion_targets"]
    write_json_gz(out/"challenge.json.gz",dict(metadata=meta,rows=result))
    print(f"COMPLETE typed root replay {len(result)} outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=8)
    p.add_argument("--steps",type=int,default=3000);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--variants",nargs="+",default=["root_sum"]);p.add_argument("--seed",type=int,default=914)
    a=p.parse_args();run(a.source,a.cohort,a.output,a.workers,a.steps,a.budget,a.variants,a.seed)
