"""Matched nearest-training-graph baselines on a fresh molecular challenge.

Select training graphs using only the raw NSPPK condition, optionally
requiring exact descriptor-encoded N/E or inferred typed inventory.
Re-encode graph edits at the same evaluation budget as learned generators.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import vstack
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    read_json_gz,write_json_gz,parse_case,executor_map,scaffold_group,GRAPH_KERNEL,
    VectorOnlyGenerator,molecule,fingerprint_similarity,GRAPH_WEIGHT,FEASIBILITY_WEIGHT)
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,encode_graph_chunk,ELEMENTS
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import CountHead,project_integer_counts
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import exact_graph_counts
from conditional_node_field_graph_generator.experiments.molecular_cycle_rank import cycle_rank
from conditional_node_field_graph_generator.reencoding import reencode_adjacency
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model
from rdkit import Chem

class GraphOnlyEvaluation:
    def __init__(self,kernel,fe,train):self.raw=SimpleNamespace(graph_kernel=kernel);self.feasibility=fe;self.train_smiles=train
    violations=VectorOnlyGenerator.violations

def refine(gen,atoms,a,q,budget,seed):
    norm=float(np.linalg.norm(q));weights=np.r_[np.full(len(q),.5*GRAPH_WEIGHT),FEASIBILITY_WEIGHT]
    def encode(batch):
        graphs=[typed_graph(atoms,x) for x in batch]
        v=gen.raw.graph_kernel.transform(graphs).toarray()/norm
        v=np.c_[v,np.sqrt(gen.violations(atoms,batch)/len(atoms))]
        return np.zeros((len(batch),len(atoms),1),np.float32),v
    r=reencode_adjacency(a,np.zeros((len(atoms),1)),encode,condition_target=np.r_[q/norm,0.],
       condition_weight=float(weights.sum()),condition_feature_weights=weights,validity=lambda x:molecule(atoms,x) is not None,
       preserve_edge_labels=False,edge_label_values=[1,2,3],max_evaluations=budget,max_iterations=20,
       beam_width=2,batch_size=32,neighbors_per_state=32,seed=seed)
    return r.adjacency,r.evaluated

def score(gen,atoms,a,q,target,req,method,elapsed,evaluated):
    mol=molecule(atoms,a)
    assert mol is not None
    sm=Chem.MolToSmiles(mol,isomericSmiles=False);v=gen.raw.graph_kernel.transform([typed_graph(atoms,a)]).toarray()[0]
    return dict(req,method=method,valid=True,seconds=elapsed,evaluated=evaluated,
        realized_n=len(atoms),realized_edges=int(np.count_nonzero(np.triu(a,1))),graph_cosine=float(v@q/(np.linalg.norm(v)*np.linalg.norm(q))),
        raw_relative_l2=float(np.linalg.norm(v-q)/np.linalg.norm(q)),violations=int(gen.violations(atoms,[a])[0]),node_rmse=None,
        smiles=sm,novel=sm not in gen.train_smiles,exact_identity=sm==target.smiles,
        morgan_similarity=fingerprint_similarity(mol,Chem.MolFromSmiles(target.smiles)),atoms=atoms.tolist(),adjacency=a.tolist())

def evaluate(gen,case,q,target,req,budget,seed):
    atoms,a=case.atoms,case.adjacency
    r=[score(gen,atoms,a,q,target,req,"initial",0.,0)]
    t=time.perf_counter();b,e=refine(gen,atoms,a,q,budget,seed)
    r.append(score(gen,atoms,b,q,target,req,"graph_raw_only_feasibility",time.perf_counter()-t,e))
    return r

def run(cohort,output,size,workers,draws,budget,seed):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);m=read_json_gz(cohort)
    train=executor_map(parse_case,m["train"][:size],workers);query=executor_map(parse_case,m["targets"],workers)
    assert not set(executor_map(scaffold_group,train,workers))&set(executor_map(scaffold_group,query,workers))
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(train[0].atoms,train[0].adjacency)])
    chunks=[train[i:i+128] for i in range(0,len(train),128)]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        qtrain=vstack(Parallel(n_jobs=workers,batch_size=1)(delayed(encode_graph_chunk)(
            [(c.atoms,c.adjacency) for c in chunk],kernel) for chunk in chunks)).tocsr()
    qtest=kernel.transform([typed_graph(c.atoms,c.adjacency) for c in query]).toarray()
    ns,es,ranks=exact_graph_counts(qtest);tn,te,tr=exact_graph_counts(qtrain)
    inventories=np.stack([inventory(c) for c in train])
    head=CountHead(1.).fit(qtrain,np.stack([np.r_[a,cycle_rank(c)] for a,c in zip(inventories,train)]))
    preds=head.predict(qtest);norms=np.asarray(qtrain.multiply(qtrain).sum(1)).ravel()
    from conditional_node_field_graph_generator.extensions.demo.pipeline import build_graph_generator
    fe=build_graph_generator(maximum_epochs=1,feasibility_parallel=True,feasibility_backend="loky",feasibility_n_jobs=workers,decoder_n_jobs=1,verbose=0).feasibility_estimator
    with parallel_config(backend="loky",inner_max_num_threads=1):fe.fit([typed_graph(c.atoms,c.adjacency) for c in train])
    fe.set_parallel(False)
    for est in fe.feasibility_estimators:
        if hasattr(est,"n_jobs"):est.n_jobs=1
        if hasattr(est,"backend"):est.backend="threading"
    gen=GraphOnlyEvaluation(kernel,fe,{c.smiles for c in train})
    path=out/".retrieval_eval.pkl"
    with path.open("wb") as f:cloudpickle.dump(gen,f)
    variants=("retrieval_seed","retrieval_count_seed","retrieval_inventory_seed")
    tasks=[]
    for i,q in enumerate(qtest):
        dist=norms+q@q-2*np.asarray(qtrain@q).ravel();near=np.argsort(dist)
        same=near[(tn[near]==ns[i])&(te[near]==es[i])]
        a=project_integer_counts(preds[i,1:1+len(ELEMENTS)],ns[i]);b=project_integer_counts(preds[i,1+len(ELEMENTS):-1],es[i])
        matches=same[np.all(inventories[same,1:1+len(ELEMENTS)]==a,axis=1)&np.all(inventories[same,1+len(ELEMENTS):]==b,axis=1)]
        for mode,pool in zip(variants,(near,same,matches)):
            p=pool if len(pool) else same if len(same) else near
            for draw in range(draws):
                j=int(p[draw%len(p)]);case=train[j]
                req=dict(train_size=size,variant=mode,target_id=i,draw=draw,target_smiles=query[i].smiles,target_n=len(query[i].atoms),
                         predicted_n=len(case.atoms),predicted_cycle_rank=int(ranks[i]),
                         count_match=bool(tn[j]==ns[i] and te[j]==es[i]),inventory_match=bool(mode=="retrieval_inventory_seed" and len(pool)>0))
                tasks.append((case,q,query[i],req,budget,seed+i*draws+draw))
    import psutil
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import evaluate_retrieval_baseline
    print(f"Retrieval baseline {len(tasks)} matched requests / {w} workers",flush=True)
    rows=[];start=time.perf_counter()
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if w==1:stream=(evaluate(gen,*a) for a in tasks)
            else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,
               return_as="generator_unordered")(delayed(evaluate_retrieval_baseline)(*a) for a in tasks)
            for i,r in enumerate(stream,1):
                rows.extend(r)
                if i%16==0 or i==len(tasks):print(f"Retrieval {i}/{len(tasks)} in {time.perf_counter()-start:.1f}s",flush=True)
    finally:path.unlink(missing_ok=True)
    rows.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    meta=dict(train_size=size,targets=m["targets"],draws=draws,variants=variants,methods=("initial","graph_raw_only_feasibility"),budget=budget,seed=seed)
    if "exclusion_targets" in m:meta["exclusion_targets"]=m["exclusion_targets"]
    write_json_gz(out/"challenge.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE retrieval baseline {len(rows)} outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_fresh_challenge_48.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_retrieval_fresh_16k"))
    p.add_argument("--size",type=int,default=16000);p.add_argument("--workers",type=int,default=8)
    p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=64);p.add_argument("--seed",type=int,default=914)
    a=p.parse_args();run(a.cohort,a.output,a.size,a.workers,a.draws,a.budget,a.seed)
