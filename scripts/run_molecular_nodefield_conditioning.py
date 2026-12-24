"""Maintained NodeField score field versus mixture on molecular vector-only requests.

The actual field receives its normal graph-conditioning batch, but node and
edge counts are predictions from a train-only raw NSPPK inventory head. The
target graph is never supplied. All generators share the same chemistry-
constrained typed initializer and learned feasibility-aware raw-NSPPK search.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
import numpy as np
import torch
from scipy.sparse import vstack
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle

from scripts.run_molecular_nsppk_conditioning import (
    RawFeatures,VectorOnlyGenerator,read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,
    solve_typed_graph,typed_graph,ELEMENTS,GRAPH_KERNEL,score_candidate,
)
from scripts.molecular_inventory_prediction import InventoryHead,inventory,discrete_inventory,round_count_distribution
from scripts.molecular_cycle_rank import CycleRankHead,cycle_rank
from scripts.molecular_nsppk_raw_condition import RawAugmentedGenerator
from conditional_node_field_graph_generator.conditional_node_field_generator import (
    ConditionalNodeFieldGenerator,GraphConditioningBatch,
)
from conditional_node_field_graph_generator.conditional_node_field_graph_generator import ConditionalNodeFieldGraphGenerator
from conditional_node_field_graph_generator.conditional_node_field_graph_decoder import ConditionalNodeFieldGraphDecoder
from scripts.molecular_nsppk_worker import initialize_model,evaluate_full_field

VARIANTS=("score_field","direct_mixture_head","mixture_warm_start")
METHODS=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility")
BOND_MAP={"single":1,"double":2,"triple":3}


class CachedKernel:
    """Use the precomputed actual NSPPK rows for training, not as model inputs."""
    def __init__(self,raw,kind):
        self.raw=raw;self.kind=kind
        self.kernel=raw.graph_kernel if kind=="graph" else raw.node_kernel
    def fit(self,graphs,targets=None):return self
    def transform(self,graphs):
        gs=list(graphs)
        rows=[]
        for g in gs:
            key=g.graph.get("nsppk_cache_key")
            if key in self.raw.cache and list(g)==list(range(len(g))):
                rows.append(self.raw.cache[key][0 if self.kind=="graph" else 1])
            else:rows.append(self.kernel.transform([g])[0])
        return vstack(rows) if self.kind=="graph" else rows


class FieldEvaluation:
    """CPU-only fitted encoders and feasibility; no field/target graph state."""
    def __init__(self,raw,node_svd,node_scaler,feasibility,train_smiles):
        self.raw=SimpleNamespace(graph_kernel=raw.graph_kernel,node_kernel=raw.node_kernel)
        self.node_svd=node_svd;self.node_scaler=node_scaler
        self.feasibility=feasibility;self.train_smiles=train_smiles;self.r=self
    def encode_batch(self,atoms,batch,*,graph=True):
        gs=[typed_graph(atoms,a) for a in batch]
        nr=self.raw.node_kernel.transform(gs)
        x=vstack(nr)
        if self.node_svd is not None:x=self.node_svd.transform(x)
        elif hasattr(x,"toarray"):x=x.toarray()
        z=self.node_scaler.transform(x).astype(np.float32).reshape(len(batch),len(atoms),-1)
        if graph:
            q=self.raw.graph_kernel.transform(gs).toarray()
            q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        else:q=None
        return z,q
    violations=VectorOnlyGenerator.violations
    score=RawAugmentedGenerator.score
    refine=RawAugmentedGenerator.refine


def package_prediction(batch,field,k,q,prediction,node_standardizer,rank_target=None):
    """Activate predicted slots and assign *learned* inventory to label scores."""
    mask=np.asarray(batch.node_presence_mask[k],bool);active=np.flatnonzero(mask)
    n=len(active)
    if n<2:
        return dict(atoms=np.array([],int),z=np.zeros((0,32)),q=q,prob=np.zeros((0,4)),
                    degree=np.zeros(0),edge_target=0,bonds=np.zeros(3),active_n=n)
    z=node_standardizer.transform(np.asarray(batch.node_embeddings_list[k])).astype(np.float32)
    if len(z)!=n:raise ValueError("NodeField embedding/mask alignment")
    _,counts,bonds=discrete_inventory(prediction,n)
    if rank_target is not None:
        bonds=round_count_distribution(prediction[1+len(ELEMENTS):],min(n*(n-1)//2,n-1+int(rank_target)))
    p=np.full((n,len(ELEMENTS)),1e-8)
    classes=list(field.node_label_classes_)
    for i,name in enumerate(classes):
        if str(name) in ELEMENTS:p[:,ELEMENTS.index(str(name))]=np.asarray(batch.node_label_probabilities[k])[active,i]
    desired=np.repeat(np.arange(len(ELEMENTS)),counts)
    ii,jj=linear_sum_assignment(-np.log(np.maximum(p[:,desired],1e-8)))
    atoms=np.empty(n,int);atoms[ii]=desired[jj]
    u,v=np.triu_indices(n,1);su,sv=active[u],active[v]
    exist=batch.edge_probability_matrices[k] if batch.edge_existence_probabilities is None else batch.edge_existence_probabilities[k]
    exist=np.clip(np.asarray(exist)[su,sv],1e-6,1-1e-6)
    prob=np.full((len(u),4),1e-8);prob[:,0]=1-exist
    edge_prob=np.asarray(batch.edge_label_probabilities[k])
    for i,label in enumerate(field.edge_label_classes_):
        if str(label) in BOND_MAP:prob[:,BOND_MAP[str(label)]]=exist*edge_prob[su,sv,i]
    degrees=np.asarray(batch.node_degree_predictions[k])[active]
    return dict(atoms=atoms,z=z,q=q,prob=prob,degree=degrees,
                edge_target=int(bonds.sum()),bonds=bonds,active_n=n)


def evaluate_field_request(ev,proposal,target,request,budget,seed):
    atoms,z,q=proposal["atoms"],proposal["z"],proposal["q"]
    started=time.perf_counter()
    atoms,a=solve_typed_graph(atoms,proposal["prob"],proposal["degree"],proposal["edge_target"],
                            bond_count_prior=proposal["bonds"],required_edge_count=proposal.get("required_edges"),time_limit=4.)
    records=[ev.score(atoms,a,z,q,target,"initial",time.perf_counter()-started,0,request)]
    for method in METHODS[1:]:
        now=time.perf_counter()
        if a is None:b,e=None,0
        else:b,e=ev.refine(atoms,a,z,q,method,budget,seed)
        records.append(ev.score(atoms,b,z,q,target,method,time.perf_counter()-now,e,request))
    return records


def run(cohort,output,*,size,targets,draws,budget,epochs,proposal_steps,head_steps,sampling_steps,workers,seed,warm_steps=(20,),mask_sweep=False,fixed_head_sweep=False,graph_dim=64,node_dim=32,field_sigma=.2,checkpoint=None,fixed_head_only=False,normalize_node_inputs=True,
        inventory_mode="raw_ridge",cycle_mode=None,rank_decoder_sweep=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_json_gz(cohort);train=executor_map(parse_case,manifest["train"][:size],workers)
    query=executor_map(parse_case,manifest["targets"][:targets],workers)
    assert len(train)==size and len(query)==targets
    assert not set(executor_map(scaffold_group,train,workers))&set(executor_map(scaffold_group,query,workers))
    raw=RawFeatures(train[0],workers);raw.ensure(train+query)
    train_graphs=[typed_graph(c.atoms,c.adjacency) for c in train]
    for c,g in zip(train,train_graphs):g.graph["nsppk_cache_key"]=c.smiles
    field=ConditionalNodeFieldGenerator(latent_embedding_dimension=64,number_of_transformer_layers=2,
        transformer_attention_head_count=4,transformer_dropout=.05,maximum_epochs=epochs,batch_size=64,
        train_on_all_examples=True,enable_early_stopping=False,restore_best_checkpoint=False,
        sampling_steps=sampling_steps,training_num_workers=0,node_field_mode="baseline",
        node_field_sigma=field_sigma,normalize_node_inputs=normalize_node_inputs,
        sampling_step_size=.05*(field_sigma/.2)**2,
        artifact_root_dir=str(output/"field"),verbose=False)
    generator=ConditionalNodeFieldGraphGenerator(graph_vectorizer=CachedKernel(raw,"graph"),
        node_graph_vectorizer=CachedKernel(raw,"node"),conditional_node_generator_model=field,
        graph_decoder=ConditionalNodeFieldGraphDecoder(verbose=False,n_jobs=1,adjacency_time_limit_seconds=4),
        node_embedding_svd_dimension=node_dim,graph_embedding_svd_dimension=graph_dim,use_embedding_svd=True,
        use_feasibility_filtering=False,verbose=False)
    torch.manual_seed(seed);np.random.seed(seed)
    t=time.perf_counter();generator.fit(train_graphs,ckpt_path=str(checkpoint) if checkpoint else None)
    print(f"NodeField fit {size:,} graphs {time.perf_counter()-t:.1f}s",flush=True)
    proposal,_=generator.fit_mixture_proposals(train_graphs,components=64,hidden_dim=64,layers=2,
              heads=4,steps=proposal_steps,batch_size=64,seed=seed+3)
    print("Maintained conditional mixture fitted",flush=True)
    head,_,_=generator.fit_proposal_reconstruction(train_graphs,proposal,hidden_dim=64,layers=2,
              heads=4,steps=head_steps,batch_size=64,seed=seed+4)
    print("Maintained proposal topology/semantic head fitted",flush=True)
    # Learn inventory solely from the training graph descriptors. All query
    # counts/atom quotas are predictions, not the actual target inventory.
    qraw=raw.graph_rows(query).toarray().astype(np.float32)
    inv_head=InventoryHead(inventory_mode,workers,seed).fit(raw.graph_rows(train),np.stack([inventory(c) for c in train]))
    predictions=inv_head.predict(qraw)
    pred_counts=[discrete_inventory(p) for p in predictions]
    ranks=None
    if cycle_mode is not None:
        ranks=CycleRankHead(cycle_mode,seed,workers).fit(raw.graph_rows(train),np.array([cycle_rank(c) for c in train])).predict(qraw)
        pred_counts=[(n,atoms,round_count_distribution(p[1+len(ELEMENTS):],min(n*(n-1)//2,n-1+int(rank))))
                     for (n,atoms,bonds),p,rank in zip(pred_counts,predictions,ranks)]
    if rank_decoder_sweep and ranks is None:
        raise ValueError("Rank decoder sweep requires an independently learned cycle rank.")
    q_repeat=np.repeat(qraw,draws,axis=0);inv_repeat=np.repeat(predictions,draws,axis=0)
    ns=np.repeat([x[0] for x in pred_counts],draws)
    es=np.repeat([int(x[2].sum()) for x in pred_counts],draws)
    conditions=GraphConditioningBatch(graph_embeddings=generator._compress_graph_embeddings(q_repeat),
                                      node_counts=ns,edge_counts=es)
    train_node,_=generator.encode(train_graphs)
    standardizer=StandardScaler().fit(np.concatenate(train_node))
    standardizer.scale_=np.maximum(standardizer.scale_,.05)
    # Real deployed generation API, with only a vector and inferred counts.
    batches={} if fixed_head_only else {
        "score_field":field.predict(conditions),
        "direct_mixture_head":field.predict_with_mixture_proposals(conditions,proposal,
             reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5)),
    }
    # Hold the proposal and semantic heads fixed across warm-start steps.
    # Same seed makes the sequentially sampled starting embeddings identical.
    if fixed_head_sweep or mask_sweep:
        batches["score_field_masked"]=field.predict(conditions,preserve_conditioned_population=True)
    joint_modes=[]
    for step in (() if fixed_head_only else warm_steps):
        name=f"mixture_joint_{step}"
        batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,generator=torch.Generator().manual_seed(seed+5))
        joint_modes.append(name)
        print(f"Field sampler warm-start {step} refinement steps generated",flush=True)
    if mask_sweep and not fixed_head_only:
        for step,eta in [(0,.05),(5,.05),(20,.05),(50,.05),(20,.01),(50,.01)]:
            name=f"mixture_masked_{step}"+("_eta001" if eta==.01 else "")
            batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,refinement_step_size=eta*(field_sigma/.2)**2,preserve_proposal_mask=True,
                generator=torch.Generator().manual_seed(seed+5))
            joint_modes.append(name)
            print(f"Masked conditional warm-start: {step} steps, eta={eta}",flush=True)
    if fixed_head_sweep:
        for step,eta in [(0,.05),(1,.04),(5,.01),(20,.01),(50,.01)]:
            name=f"mixture_fixed_head_{step}"
            batches[name]=field.predict_with_mixture_proposals(conditions,proposal,
                refinement_steps=step,refinement_step_size=eta*(field_sigma/.2)**2,preserve_proposal_mask=True,
                reconstruction_head=head,generator=torch.Generator().manual_seed(seed+5))
            joint_modes.append(name)
            print(f"Same topology head, masked warm-start: {step} steps, eta={eta}",flush=True)
    baseline_z=None;masked_baseline_z=None;fixed_head_baseline=None
    if "mixture_joint_0" in batches:
        baseline_z=[standardizer.transform(z) for z in batches["mixture_joint_0"].node_embeddings_list]
    if "mixture_masked_0" in batches:
        masked_baseline_z=[standardizer.transform(z) for z in batches["mixture_masked_0"].node_embeddings_list]
    if "mixture_fixed_head_0" in batches:
        fixed_head_baseline=[standardizer.transform(z) for z in batches["mixture_fixed_head_0"].node_embeddings_list]
    tasks=[]
    variant_names=[]
    for variant,batch in batches.items():
        variant_names.append(variant)
        hard_rank=rank_decoder_sweep and (variant.startswith("mixture_fixed_head") or variant=="score_field_masked")
        if hard_rank:variant_names.append(variant+"_exact_rank")
        for k in range(len(q_repeat)):
            i=k//draws
            packed=package_prediction(batch,field,k,q_repeat[k],inv_repeat[k],standardizer,
                                      None if ranks is None else ranks[i])
            displacement=None
            reference=(fixed_head_baseline if variant.startswith("mixture_fixed_head")
                       else masked_baseline_z if variant.startswith("mixture_masked") else baseline_z)
            if reference is not None and variant in joint_modes and len(packed["z"])==len(reference[k]) and len(packed["z"]):
                cost=((packed["z"][:,None]-reference[k][None,:])**2).mean(-1)
                a,b=linear_sum_assignment(cost);displacement=float(cost[a,b].mean())
            req=dict(train_size=size,target_id=i,draw=k%draws,variant=variant,task="nodefield_vector_only",
                target_smiles=query[i].smiles,target_n=len(query[i].atoms),predicted_n=int(ns[k]),
                predicted_edges=int(es[k]),active_n=int(packed["active_n"]),warm_displacement_mse=displacement,
                predicted_cycle_rank=None if ranks is None else int(ranks[i]))
            tasks.append((packed,query[i],req))
            if hard_rank:
                exact=dict(packed,required_edges=packed["edge_target"])
                tasks.append((exact,query[i],dict(req,variant=variant+"_exact_rank")))
    # Same fitted feasibility stack as in the direct-proposal benchmark.
    from conditional_node_field_graph_generator.extensions.demo.pipeline import build_graph_generator
    fe=build_graph_generator(maximum_epochs=1,feasibility_parallel=True,
        feasibility_backend="loky",feasibility_n_jobs=workers,decoder_n_jobs=1,verbose=0).feasibility_estimator
    if fe is None:raise RuntimeError("Existing feasibility stack unavailable")
    with parallel_config(backend="loky",inner_max_num_threads=1):fe.fit(train_graphs)
    fe.set_parallel(False)
    for estimator in fe.feasibility_estimators:
        if hasattr(estimator,"n_jobs"):estimator.n_jobs=1
        if hasattr(estimator,"backend"):estimator.backend="threading"
    ev=FieldEvaluation(raw,generator.node_embedding_svd_,standardizer,fe,{c.smiles for c in train})
    variant_names=tuple(variant_names)
    del batches,field,generator,head,proposal,raw,train_node,train_graphs,train
    import gc;gc.collect()
    if torch.backends.mps.is_available():torch.mps.empty_cache()
    path=output/".field_eval.pkl"
    with path.open("wb") as f:cloudpickle.dump(ev,f)
    import psutil
    eval_workers=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    print(f"Actual NodeField evaluation: {len(tasks)} requests in {eval_workers} processes",flush=True)
    rows=[];now=time.perf_counter()
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if eval_workers==1:stream=(evaluate_field_request(ev,p,t,r,budget,seed+r["target_id"]*draws+r["draw"]) for k,(p,t,r) in enumerate(tasks))
            else:stream=Parallel(n_jobs=eval_workers,batch_size=1,return_as="generator_unordered",
                      initializer=initialize_model,initargs=(str(path.resolve()),))(
                delayed(evaluate_full_field)(p,t,r,budget,seed+r["target_id"]*draws+r["draw"]) for k,(p,t,r) in enumerate(tasks))
            for done,result in enumerate(stream,1):
                rows.extend(result)
                if done%8==0 or done==len(tasks):print(f"field {done}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    finally:path.unlink(missing_ok=True)
    rows.sort(key=lambda r:(r["target_id"],r["draw"],r["variant"],r["method"]))
    meta=dict(train_size=size,epochs=epochs,proposal_steps=proposal_steps,head_steps=head_steps,sampling_steps=sampling_steps,
              targets=[x.smiles for x in query],draws=draws,variants=variant_names,methods=METHODS,seed=seed,warm_steps=list(warm_steps),mask_sweep=mask_sweep,
              budget=budget,workers=workers,evaluation_workers=eval_workers,inventory_head=inventory_mode,cycle_rank_head=cycle_mode,rank_decoder_sweep=rank_decoder_sweep,
              fixed_head_sweep=fixed_head_sweep,fixed_head_only=fixed_head_only,graph_dim=graph_dim,node_dim=node_dim,field_sigma=field_sigma,
              checkpoint_name=Path(checkpoint).name if checkpoint else None,paired_decoder_seed=True,
              normalize_node_inputs=normalize_node_inputs,
              field_mode="baseline",user_condition="raw NSPPK descriptor only")
    assert len(rows)==len(tasks)*len(METHODS)
    write_json_gz(output/f"field-{size}.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE NodeField {size:,} training: {len(rows)} measured outputs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_full_field"))
    p.add_argument("--size",type=int,default=4000);p.add_argument("--targets",type=int,default=16)
    p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--epochs",type=int,default=16);p.add_argument("--proposal-steps",type=int,default=1200)
    p.add_argument("--head-steps",type=int,default=700);p.add_argument("--sampling-steps",type=int,default=75)
    p.add_argument("--workers",type=int,default=os.cpu_count() or 1);p.add_argument("--seed",type=int,default=914)
    p.add_argument("--warm-steps",type=int,nargs="+",default=[0,5,20,50])
    p.add_argument("--mask-sweep",action="store_true")
    p.add_argument("--fixed-head-sweep",action="store_true")
    p.add_argument("--fixed-head-only",action="store_true")
    p.add_argument("--checkpoint",type=Path,default=None)
    p.add_argument("--graph-dim",type=int,default=64)
    p.add_argument("--node-dim",type=int,default=32)
    p.add_argument("--field-sigma",type=float,default=.2)
    p.add_argument("--no-node-input-normalization",action="store_true")
    p.add_argument("--inventory-mode",choices=["raw_ridge","absolute_ridge"],default="raw_ridge")
    p.add_argument("--cycle-mode",choices=["direction_ridge","raw_ridge","raw_logistic","raw_forest"],default=None)
    p.add_argument("--rank-decoder-sweep",action="store_true")
    a=p.parse_args();torch.set_num_threads(a.workers)
    run(a.cohort,a.output,size=a.size,targets=a.targets,draws=a.draws,budget=a.budget,epochs=a.epochs,
        proposal_steps=a.proposal_steps,head_steps=a.head_steps,sampling_steps=a.sampling_steps,workers=a.workers,seed=a.seed,warm_steps=a.warm_steps,mask_sweep=a.mask_sweep,
        fixed_head_sweep=a.fixed_head_sweep or a.fixed_head_only,graph_dim=a.graph_dim,node_dim=a.node_dim,field_sigma=a.field_sigma,
        checkpoint=a.checkpoint,fixed_head_only=a.fixed_head_only,
        normalize_node_inputs=not a.no_node_input_normalization,inventory_mode=a.inventory_mode,
        cycle_mode=a.cycle_mode,rank_decoder_sweep=a.rank_decoder_sweep)
