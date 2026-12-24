"""Matched fixed-edge versus variable-edge NSPPK-guided refinement.

Start every arm from the identical archived initial graph. The request is
the original graph NSPPK vector; the hidden molecular graph is used only to
score outputs. A learned cycle rank is an optional soft preference, not a
true count supplied to generation. Chemistry validity and feasibility
remain unchanged across all arms.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
from scipy.sparse import vstack
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from rdkit import Chem
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,
    GRAPH_KERNEL,GRAPH_WEIGHT,FEASIBILITY_WEIGHT,molecule,fingerprint_similarity)
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,encode_graph_chunk
from conditional_node_field_graph_generator.experiments.molecular_cycle_rank import CycleRankHead,cycle_rank
from conditional_node_field_graph_generator.reencoding import reencode_adjacency
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_cycle_repair

METHODS=("initial","fixed_edges","variable_edges","variable_edges_rank")
def refine(gen,atoms,a,q,budget,seed,*,variable=False,rank=None):
    kernel,fe,_=gen;norm=float(np.linalg.norm(q))
    use_rank=rank is not None
    target=np.r_[q/norm,0.] if not use_rank else np.r_[q/norm,0.,rank]
    weights=np.r_[np.full(len(q),GRAPH_WEIGHT*.5),FEASIBILITY_WEIGHT]
    if use_rank:weights=np.r_[weights,.15]
    def encode(batch):
        graphs=[typed_graph(atoms,b) for b in batch]
        v=kernel.transform(graphs).toarray()/norm
        violations=np.asarray(fe.number_of_violations(graphs),float)
        v=np.c_[v,np.sqrt(violations/len(atoms))]
        if use_rank:v=np.c_[v,np.count_nonzero(np.triu(batch,1),axis=(1,2))-len(atoms)+1]
        return np.zeros((len(batch),len(atoms),1),np.float32),v
    result=reencode_adjacency(a,np.zeros((len(atoms),1)),encode,
        condition_target=target,condition_weight=float(weights.sum()),condition_feature_weights=weights,
        preserve_edge_labels=False,edge_label_values=[1,2,3],preserve_edge_count=not variable,
        validity=lambda b:molecule(atoms,b) is not None,
        max_evaluations=budget,max_iterations=30,beam_width=2,batch_size=32,neighbors_per_state=32,seed=seed)
    return result.adjacency,result.evaluated

def score(gen,atoms,a,q,target,req,method,elapsed,evaluated):
    kernel,fe,train=gen
    row=dict(req,method=method,valid=False,seconds=elapsed,evaluated=evaluated,
             realized_n=None,realized_edges=None,graph_cosine=None,raw_relative_l2=None,violations=None,
             smiles=None,novel=None,morgan_similarity=None,atoms=None,adjacency=None,
             target_cycle_rank=cycle_rank(target),realized_cycle_rank=None)
    mol=molecule(atoms,a) if a is not None else None
    if mol is None:return row
    g=typed_graph(atoms,a);v=kernel.transform([g]).toarray()[0];s=Chem.MolToSmiles(mol,isomericSmiles=False)
    e=int(np.count_nonzero(np.triu(a,1)))
    row.update(valid=True,realized_n=len(atoms),realized_edges=e,realized_cycle_rank=e-len(atoms)+1,
        graph_cosine=float(v@q/(np.linalg.norm(v)*np.linalg.norm(q))),raw_relative_l2=float(np.linalg.norm(v-q)/np.linalg.norm(q)),
        violations=int(fe.number_of_violations([g])[0]),smiles=s,novel=s not in train,
        morgan_similarity=fingerprint_similarity(mol,Chem.MolFromSmiles(target.smiles)),atoms=atoms.tolist(),adjacency=a.tolist())
    return row

def evaluate(gen,req,target,q,rank,budget,seed):
    atoms=np.asarray(req["atoms"],int) if req["valid"] else np.array([],int)
    a=np.asarray(req["adjacency"],np.int8) if req["valid"] else None
    req={k:req[k] for k in ("train_size","target_id","target_smiles","target_n","predicted_n","draw","variant")}
    req["predicted_cycle_rank"]=int(rank)
    rows=[score(gen,atoms,a,q,target,req,"initial",0.,0)]
    for method in METHODS[1:]:
        t=time.perf_counter()
        b,e=(None,0) if a is None else refine(gen,atoms,a,q,budget,seed,variable=method!="fixed_edges",rank=rank if method=="variable_edges_rank" else None)
        rows.append(score(gen,atoms,b,q,target,req,method,time.perf_counter()-t,e))
    return rows

def run(cohort,source,rank_result,output,workers,budget,seed,variants):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    m=read_json_gz(cohort);data=read_json_gz(source);meta=data["metadata"];size=meta["train_size"]
    rows=[r for r in data["rows"] if r["method"]=="initial" and r["variant"] in variants]
    train=executor_map(parse_case,m["train"][:size],workers);targets=executor_map(parse_case,meta["targets"],workers)
    assert not set(executor_map(scaffold_group,train,workers))&set(executor_map(scaffold_group,targets,workers))
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(train[0].atoms,train[0].adjacency)])
    chunks=[train[i:i+128] for i in range(0,len(train),128)]
    model=read_json_gz(rank_result)["metadata"]["selected"] if Path(rank_result).exists() else "raw_ridge"
    with parallel_config(backend="loky",inner_max_num_threads=1):
        qtrain=vstack(Parallel(n_jobs=workers,batch_size=1)(delayed(encode_graph_chunk)(
          [(c.atoms,c.adjacency) for c in chunk],kernel) for chunk in chunks)).tocsr()
    head=CycleRankHead(model,seed,workers).fit(qtrain,np.array([cycle_rank(c) for c in train]))
    qs=kernel.transform([typed_graph(c.atoms,c.adjacency) for c in targets]).toarray()
    ranks=head.predict(qs)
    from conditional_node_field_graph_generator.extensions.demo.pipeline import build_graph_generator
    fe=build_graph_generator(maximum_epochs=1,feasibility_parallel=True,feasibility_backend="loky",
      feasibility_n_jobs=workers,decoder_n_jobs=1,verbose=0).feasibility_estimator
    with parallel_config(backend="loky",inner_max_num_threads=1):fe.fit([typed_graph(c.atoms,c.adjacency) for c in train])
    fe.set_parallel(False)
    for estimator in fe.feasibility_estimators:
        if hasattr(estimator,"n_jobs"):estimator.n_jobs=1
        if hasattr(estimator,"backend"):estimator.backend="threading"
    gen=(kernel,fe,{c.smiles for c in train})
    snapshot=out/".cycle_eval.pkl"
    with snapshot.open("wb") as f:cloudpickle.dump(gen,f)
    import psutil
    w=max(1,min(workers,len(rows),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*snapshot.stat().st_size))))
    tasks=[(r,targets[r["target_id"]],qs[r["target_id"]],ranks[r["target_id"]],budget,seed+r["target_id"]*meta["draws"]+r["draw"]) for r in rows]
    print(f"Cycle repair: {len(tasks)} matched requests, {w} processes, rank head {model}",flush=True)
    result=[];start=time.perf_counter()
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if w==1:stream=(evaluate(gen,*args) for args in tasks)
            else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(snapshot.resolve()),),
                return_as="generator_unordered",batch_size=1)(delayed(evaluate_cycle_repair)(*args) for args in tasks)
            for i,x in enumerate(stream,1):
                result.extend(x)
                if i%16==0 or i==len(tasks):print(f"Cycle repair {i}/{len(tasks)} in {time.perf_counter()-start:.1f}s",flush=True)
    finally:snapshot.unlink(missing_ok=True)
    result.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    assert len(result)==len(tasks)*len(METHODS)
    write_json_gz(out/"cycle-repair.json.gz",dict(metadata=dict(train_size=size,targets=meta["targets"],draws=meta["draws"],
      methods=METHODS,variants=variants,rank_head=model,budget=budget,seed=seed),rows=result))
    print(f"COMPLETE {len(result)} outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--source",type=Path,default=Path(".artifacts/molecular_nsppk_ablations/challenge.json.gz"))
    p.add_argument("--rank-result",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cycle-rank.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_cycle_repair"))
    p.add_argument("--workers",type=int,default=os.cpu_count() or 1);p.add_argument("--budget",type=int,default=128)
    p.add_argument("--seed",type=int,default=914);p.add_argument("--variants",nargs="+",default=["raw_baseline","retrieval_seed"])
    a=p.parse_args();run(a.cohort,a.source,a.rank_result,a.output,a.workers,a.budget,a.seed,a.variants)
