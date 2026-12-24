"""Learned inventory and local realizable-embedding proposals from NSPPK only.

All interventions are derived from the target vector and training molecules,
never the held-out target graph. A fresh scaffold-heldout challenge set avoids
reusing the 16 development queries in the learning curve.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import os
import time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    parse_case,read_json_gz,write_json_gz,RawFeatures,executor_map,scaffold_group,
    ELEMENTS,GRAPH_KERNEL,
)
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import RawAugmentedRepresentations,RawAugmentedGenerator
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import InventoryHead,inventory,discrete_inventory
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_ablation

VARIANTS=("raw_baseline","learned_inventory","local_support","inventory_support",
          "joint_size_inventory_support","retrieval_seed")
METHODS=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility")


def choose_challenge(manifest,targets,seed,workers):
    original=set(manifest["targets"])
    excluded=set(executor_map(scaffold_group,executor_map(parse_case,original,workers),workers))
    candidates=executor_map(parse_case,[s for s in manifest["heldout"] if s not in original],workers)
    keys=executor_map(scaffold_group,candidates,workers)
    rng=np.random.default_rng(seed);order=rng.permutation(len(candidates));seen=set(excluded)
    bins=[[] for _ in range(4)]
    for i in order:
        c,k=candidates[i],keys[i]
        if k in seen:continue
        seen.add(k);bins[min(3,(len(c.atoms)-6)//4)].append(c)
    selected=[]
    while len(selected)<targets:
        for b in bins:
            if b and len(selected)<targets:selected.append(b.pop())
        if not any(bins) and len(selected)<targets:raise ValueError("Insufficient fresh scaffold groups")
    assert not original&{c.smiles for c in selected}
    return selected


def assign_predicted_inventory(reps,z,counts):
    slots=np.repeat(np.arange(len(ELEMENTS)),np.asarray(counts,int))
    if len(slots)!=len(z):raise ValueError("Predicted inventory size mismatch")
    raw=reps.atom.predict_proba(z);p=np.full((len(z),len(ELEMENTS)),1e-8)
    p[:,reps.atom.classes_.astype(int)]=raw
    rows,columns=linear_sum_assignment(-np.log(np.maximum(p[:,slots],1e-8)))
    atoms=np.empty(len(z),int);atoms[rows]=slots[columns]
    return atoms


def project_nodes(z,bank):
    """Assign to distinct real training node slots in a local conditioning bank."""
    if len(bank)<len(z):raise ValueError("Insufficient empirical support")
    # Distinct slots avoid deliberately duplicating one single node embedding.
    cost=np.maximum(0,(z*z).sum(1)[:,None]+(bank*bank).sum(1)[None,:]-2*z@bank.T)
    row,col=linear_sum_assignment(cost)
    result=np.empty_like(z);result[row]=bank[col]
    return result,float(np.mean((z-result)**2))


def evaluate_ablation_request(gen,proposal,target,request,budget,seed):
    q,c,z,atom_override,bond_prior,retrieval=proposal
    t=time.perf_counter()
    if retrieval is None:
        atoms,a=gen.decode(q,c,z,atom_override=atom_override,bond_count_prior=bond_prior)
    else:atoms,a=retrieval
    records=[gen.score(atoms,a,z,q,target,"initial",time.perf_counter()-t,0,request)]
    for method in METHODS[1:]:
        now=time.perf_counter()
        if a is None:refined,evaluated=None,0
        else:refined,evaluated=gen.refine(atoms,a,z,q,method,budget,seed)
        records.append(gen.score(atoms,refined,z,q,target,method,time.perf_counter()-now,evaluated,request))
    return records


def run(cohort,output,inventory_result,*,train_size,targets,draws,budget,steps,workers,seed,challenge_seed,device):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_json_gz(cohort)
    train=executor_map(parse_case,manifest["train"][:train_size],workers)
    if len(train)!=train_size:raise ValueError("Insufficient train pool")
    query=choose_challenge(manifest,targets,challenge_seed,workers)
    train_groups=set(executor_map(scaffold_group,train,workers))
    assert not train_groups&set(executor_map(scaffold_group,query,workers))
    print(f"Fresh scaffold challenge: {len(query)} targets, {len(train):,} training molecules",flush=True)
    raw=RawFeatures(train[0],workers);raw.ensure(train+query)
    reps=RawAugmentedRepresentations(raw,train,seed,workers)
    gen=RawAugmentedGenerator(train,reps,seed,workers,steps,device=device)
    gen.fit_feasibility()
    print("Raw-conditioned proposal and feasibility fitted",flush=True)
    bank_q=raw.graph_rows(train);y=np.stack([inventory(c) for c in train])
    selected="raw_forest"
    if inventory_result and Path(inventory_result).exists():
        selected=read_json_gz(inventory_result)["metadata"]["selected_on_development"].get(str(train_size),selected)
    head=InventoryHead(selected,workers,seed).fit(bank_q,y)
    qs=raw.graph_rows(query).toarray().astype(np.float32)
    predictions=head.predict(qs)
    inputs=[q for q in qs for _ in range(draws)]
    base=gen.propose(inputs,seed+100)
    # New size forecast also uses only q. Same proposal and decoding architecture.
    joint_n=np.array([discrete_inventory(predictions[i//draws])[0] for i in range(len(inputs))])
    joint_c=torch.as_tensor(np.stack([p[1] for p in base]),device=device)
    joint_z=gen.proposal.sample(joint_c,torch.as_tensor(joint_n,device=device),
        generator=torch.Generator().manual_seed(seed+901)).embeddings.detach().cpu().numpy()
    norm2=np.asarray(bank_q.multiply(bank_q).sum(axis=1)).ravel()
    qbank=[];nearest=[]
    for q in qs:
        d=np.maximum(0,norm2+float(q@q)-2*np.asarray(bank_q@q).ravel())
        ids=np.argsort(d)[:128]
        nearest.append(ids)
        qbank.append(np.concatenate([reps.train_embeddings[j] for j in ids]))
    tasks=[]
    for k,(q,c,z) in enumerate(base):
        tid=k//draws;draw=k%draws
        pred=predictions[tid]
        zs,displacement=project_nodes(z,qbank[tid])
        n,counts,bonds=discrete_inventory(pred,n=len(z))
        joint=joint_z[k,:joint_n[k]]
        joint_s,joint_displacement=project_nodes(joint,qbank[tid])
        _,joint_counts,joint_bonds=discrete_inventory(pred,n=len(joint))
        ret_index=int(nearest[tid][draw])
        seed_graph=train[ret_index];seed_z=reps.train_embeddings[ret_index]
        variants=[
            ("raw_baseline",z,None,None,None,0.),
            ("learned_inventory",z,assign_predicted_inventory(reps,z,counts),bonds,None,0.),
            ("local_support",zs,None,None,None,displacement),
            ("inventory_support",zs,assign_predicted_inventory(reps,zs,counts),bonds,None,displacement),
            ("joint_size_inventory_support",joint_s,assign_predicted_inventory(reps,joint_s,joint_counts),joint_bonds,None,joint_displacement),
            ("retrieval_seed",seed_z,None,None,(seed_graph.atoms,seed_graph.adjacency),0.),
        ]
        for variant,emb,atoms,bond_prior,retrieval,disp in variants:
            req=dict(train_size=train_size,target_id=tid,target_smiles=query[tid].smiles,target_n=len(query[tid].atoms),
                     predicted_n=len(emb),draw=draw,task="fresh_challenge",variant=variant,projection_mse=disp,
                     predicted_atom_inventory=None if atoms is None else np.bincount(atoms,minlength=len(ELEMENTS)).tolist(),
                     predicted_bond_inventory=None if bond_prior is None else bond_prior.tolist(),
                     inventory_head=selected)
            tasks.append(((q,c,emb,atoms,bond_prior,retrieval),query[tid],req))
    # Release MPS/large fitting state before independent CPU processes start.
    for est in (reps.atom,reps.degree,gen.pair):est.n_jobs=1
    light=copy(gen);light.r=copy(gen.r);light.r.raw=copy(gen.r.raw)
    light.r.raw.cache={};light.r.q_train=light.r.c_train=light.r.train_embeddings=None
    light.proposal=light.train=light.size=None
    snapshot=Path(output)/".evaluation.pkl"
    with snapshot.open("wb") as f:cloudpickle.dump(light,f)
    del light,gen,reps,raw,head,bank_q,qbank,base,joint_z,train
    import gc;gc.collect()
    if device=="mps":torch.mps.empty_cache()
    try:
        import psutil
        available=psutil.virtual_memory().available
        eval_workers=max(1,min(workers,len(tasks),int(max(1,available-2*1024**3)//(450*1024**2+2*snapshot.stat().st_size))))
    except ImportError:eval_workers=min(workers,len(tasks),8)
    print(f"Inventory/manifold ablations: {len(tasks)} paired proposal variants, {eval_workers} processes",flush=True)
    now=time.perf_counter();rows=[]
    metadata=dict(train_size=train_size,targets=[c.smiles for c in query],draws=draws,
        variants=VARIANTS,methods=METHODS,budget=budget,steps=steps,seed=seed,challenge_seed=challenge_seed,
        inventory_head_selected_on_training_dev=selected,device=device,workers=workers,evaluation_workers=eval_workers,
        raw_target_only=True)
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if eval_workers==1:
                with snapshot.open("rb") as f:single=load_trusted_artifact(f)
                stream=(evaluate_ablation_request(single,p,t,req,budget,seed*10000+k) for k,(p,t,req) in enumerate(tasks))
            else:
                stream=Parallel(n_jobs=eval_workers,initializer=initialize_model,initargs=(str(snapshot.resolve()),),
                            return_as="generator_unordered",batch_size=1)(
                    delayed(evaluate_ablation)(p,t,req,budget,seed*10000+k)
                    for k,(p,t,req) in enumerate(tasks))
            for done,result in enumerate(stream,1):
                rows.extend(result)
                if done%16==0 or done==len(tasks):
                    print(f"ablation {done}/{len(tasks)} requests, {time.perf_counter()-now:.1f}s",flush=True)
                    write_json_gz(output/"partial.json.gz",dict(metadata=metadata,rows=rows))
    finally:snapshot.unlink(missing_ok=True)
    rows.sort(key=lambda r:(r["target_id"],r["draw"],r["variant"],r["method"]))
    assert len(rows)==len(tasks)*len(METHODS)
    write_json_gz(output/"challenge.json.gz",dict(metadata=metadata,rows=rows))
    print(f"COMPLETE ablations {len(rows):,} measured outputs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--inventory-result",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/inventory-prediction.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_ablations"))
    p.add_argument("--train-size",type=int,default=16000);p.add_argument("--targets",type=int,default=32)
    p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--steps",type=int,default=None);p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    p.add_argument("--seed",type=int,default=914);p.add_argument("--challenge-seed",type=int,default=20261224)
    p.add_argument("--device",choices=["mps","cpu"],default="mps" if torch.backends.mps.is_available() else "cpu")
    args=p.parse_args();torch.set_num_threads(args.workers)
    run(args.cohort,args.output,args.inventory_result,train_size=args.train_size,targets=args.targets,
        draws=args.draws,budget=args.budget,steps=args.steps or max(400,int(np.ceil(args.train_size/64))*20),
        workers=args.workers,seed=args.seed,challenge_seed=args.challenge_seed,device=args.device)
