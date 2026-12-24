"""Decode the same selected root-node sets with typed neighborhood constraints.

A controlled replay of selected empirical node roots: recover their exact
training-bank metadata and add soft local typed-neighborhood demands to the
decoder. The chosen root vectors, raw query, exact N/E and search budget
are unchanged. Optionally compare a hard degree profile when compatible.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import write_json_gz,read_json_gz
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import eval_root_dictionary,handshake_violation
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_root_dictionary

def find_bank_rows(embeddings,bank,labels,degrees):
    b=bank["embeddings"];a=bank["labels"];d=np.asarray(bank["bank"][:,1].toarray()).ravel()
    result=[]
    for z,label,degree in zip(embeddings,labels,degrees):
        ids=np.flatnonzero((a==label)&(d==degree))
        if not len(ids):raise ValueError("Selected root vector has no matching training bank label/degree.")
        error=((b[ids]-z)**2).mean(-1);i=int(ids[np.argmin(error)])
        if error.min()>1e-8:raise ValueError("Selected root vector not found in its saved training bank.")
        result.append(i)
    return np.asarray(result)

def run(source,out,variants,budget,workers,max_draws):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    with (source/"root-banks.pkl").open("rb") as f:d=load_trusted_artifact(f)
    path=source/"evaluation-model.pkl"
    tasks=[];new_variants=[]
    for base in variants:
        name=base+"_neighbor_replay";new_variants.append(name)
        for p,t,r in d["tasks"]:
            if r["variant"]!=base or r["draw"]>=max_draws:continue
            q,atoms,z,deg,bonds,edges,a0,*_=p
            if a0 is not None:raise ValueError("Expected selected root nodes, not a retrieved graph.")
            bank=d["banks"][r["target_id"]];sel=find_bank_rows(z,bank,atoms,deg)
            neigh=bank["neighbors"][sel]
            if neigh is None:raise ValueError("Root-bank typed metadata missing.")
            imbalance=float(handshake_violation(bank["balance"][sel].sum(0),bank["same"][sel].sum(0),
                                                 bank["stubs"][sel].sum(0),bonds))
            tasks.append(((q,atoms,z,deg,bonds,edges,None,neigh,False),t,
                         dict(r,variant=name,handshake_violation=imbalance)))
    import psutil
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    print(f"Neighborhood decoder replay {len(tasks)} identical selected sets / {w} workers",flush=True)
    rows=[];now=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        if w==1:
            with path.open("rb") as f:gen=load_trusted_artifact(f)
            stream=(eval_root_dictionary(gen,p,t,r,budget,d["seed"]+r["target_id"]*d["draws"]+r["draw"]) for p,t,r in tasks)
        else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as="generator_unordered")(
            delayed(evaluate_root_dictionary)(p,t,r,budget,d["seed"]+r["target_id"]*d["draws"]+r["draw"]) for p,t,r in tasks)
        for i,x in enumerate(stream,1):
            rows.extend(x)
            if i%8==0 or i==len(tasks):print(f"Neighbor replay {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    rows.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    meta=dict(train_size=d["size"],targets=d["targets"],draws=min(d["draws"],max_draws),variants=new_variants,
              methods=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility"),budget=budget,seed=d["seed"])
    source_meta=read_json_gz(source/"challenge.json.gz")["metadata"]
    if "exclusion_targets" in source_meta:meta["exclusion_targets"]=source_meta["exclusion_targets"]
    write_json_gz(out/"challenge.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE {len(rows)} outcomes",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--variants",nargs="+",default=["root_sum"]);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--workers",type=int,default=8);p.add_argument("--draws",type=int,default=2)
    a=p.parse_args();run(a.source,a.output,a.variants,a.budget,a.workers,a.draws)
