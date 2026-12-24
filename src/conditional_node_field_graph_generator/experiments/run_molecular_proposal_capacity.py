"""Compare actual sequential node-vector proposal expressiveness on new held-out molecules."""
from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path
import os
import time
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact


from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    RawFeatures,read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,
)
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import RawAugmentedRepresentations,RawAugmentedGenerator
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import InventoryHead,inventory,discrete_inventory
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_ablations import (
    choose_challenge,assign_predicted_inventory,project_nodes,evaluate_ablation_request,METHODS,
)
from conditional_node_field_graph_generator.experiments.molecular_empirical_proposal import EmpiricalProposal,empirical_codebook,fit_empirical
from conditional_node_field_graph_generator.conditional_mixture_proposal import (
    ConditionalMixtureProposal,fit_mixture_proposal,
)
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_ablation

VARIANTS=("mixture_64","mixture_256","empirical_codebook","conditional_codebook","retrieval_seed")


def run(cohort,previous_challenge,output,*,size,targets,draws,budget,steps,workers,seed,challenge_seed,device):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_json_gz(cohort)
    exclusion=read_json_gz(previous_challenge)["metadata"]["targets"]
    design={**manifest,"targets":manifest["targets"]+exclusion}
    query=choose_challenge(design,targets,challenge_seed,workers)
    train=executor_map(parse_case,manifest["train"][:size],workers)
    assert not set(executor_map(scaffold_group,train,workers))&set(executor_map(scaffold_group,query,workers))
    print(f"New capacity challenge: {len(query)} queries, {size:,} training",flush=True)
    raw=RawFeatures(train[0],workers);raw.ensure(train+query)
    r=RawAugmentedRepresentations(raw,train,seed,workers)
    gen=RawAugmentedGenerator(train,r,seed,workers,steps,device=device)
    gen.fit_feasibility()
    print("Shared mixture64, encoder, decoder and feasibility fitted",flush=True)
    bank_q=raw.graph_rows(train)
    inv=InventoryHead("raw_ridge",workers,seed).fit(bank_q,np.stack([inventory(c) for c in train]))
    qs=raw.graph_rows(query).toarray().astype(np.float32)
    prediction=inv.predict(qs);learned_counts=[discrete_inventory(p) for p in prediction]
    pairs=[r.transform_q(q) for q in qs];cs=np.stack([p[1] for p in pairs])
    ns=np.repeat([x[0] for x in learned_counts],draws)
    c_repeat=torch.as_tensor(np.repeat(cs,draws,axis=0),device=device)
    counts=torch.as_tensor(ns,device=device)
    # Same learned sizes and inventory across proposals. Fit targets/condition
    # are identical to the baseline, with only proposal expressiveness changed.
    sizes=[len(z) for z in r.train_embeddings];capacity=max(sizes);dim=r.train_embeddings[0].shape[-1]
    z=np.zeros((len(train),capacity,dim),np.float32);p=np.zeros((len(train),capacity),bool)
    for i,v in enumerate(r.train_embeddings):z[i,:len(v)]=v;p[i,:len(v)]=True
    zt=torch.as_tensor(z,device=device);ct=torch.as_tensor(r.c_train,device=device);pt=torch.as_tensor(p,device=device)
    torch.manual_seed(seed+4)
    big=ConditionalMixtureProposal(dim,cs.shape[-1],components=256,hidden_dim=128,layers=3,heads=8,min_scale=.055).to(device)
    start=time.perf_counter()
    bigloss=fit_mixture_proposal(big,zt,ct,pt,steps=steps,batch_size=64,learning_rate=.002,seed=seed+4)
    print(f"Mixture256 fitted in {time.perf_counter()-start:.1f}s",flush=True)
    start=time.perf_counter();codebook,codes=empirical_codebook(z,p,512,seed)
    torch.manual_seed(seed+4)
    empirical=EmpiricalProposal(codebook,cs.shape[-1],128,3,8).to(device)
    code_loss=fit_empirical(empirical,torch.as_tensor(codes,device=device),ct,pt,steps,seed+4)
    print(f"Empirical512 fitted in {time.perf_counter()-start:.1f}s",flush=True)
    norms=np.asarray(bank_q.multiply(bank_q).sum(1)).ravel()
    local_banks=[];nearest=[];local_priors=[]
    for q in qs:
        d=np.maximum(0,norms+float(q@q)-2*np.asarray(bank_q@q).ravel())
        ids=np.argsort(d)[:128];nearest.append(ids)
        local_banks.append(np.concatenate([r.train_embeddings[i] for i in ids]))
        c=np.concatenate([codes[i,p[i]] for i in ids])
        freq=np.bincount(c,minlength=len(codebook)).astype(float)+1.
        local_priors.append(np.log(freq/freq.sum()))
    prior=torch.as_tensor(np.repeat(np.stack(local_priors),draws,axis=0),dtype=torch.float32,device=device)
    generated={}
    for name,model,kwargs in [
       ("mixture_64",gen.proposal,{}),("mixture_256",big,{}),("empirical_codebook",empirical,{}),
       ("conditional_codebook",empirical,{"log_prior":prior,"prior_weight":.5})]:
        result=model.sample(c_repeat,counts,generator=torch.Generator().manual_seed(seed+123),**kwargs)
        generated[name]=result.embeddings.detach().cpu().numpy()
    tasks=[]
    for k,n in enumerate(ns):
        i=k//draws;draw=k%draws;q,c=pairs[i]
        _,counts_a,bond_prior=learned_counts[i]
        for name,v in generated.items():
            emb=v[k,:n]
            _,disp=project_nodes(emb,local_banks[i])
            atoms=assign_predicted_inventory(r,emb,counts_a)
            req=dict(train_size=size,target_id=i,target_smiles=query[i].smiles,target_n=len(query[i].atoms),
                     predicted_n=int(n),draw=draw,task="proposal_challenge",variant=name,projection_mse=disp,
                     predicted_atom_inventory=counts_a.tolist(),predicted_bond_inventory=bond_prior.tolist())
            tasks.append(((q,c,emb,atoms,bond_prior,None),query[i],req))
        j=int(nearest[i][draw]);case=train[j];emb=r.train_embeddings[j]
        req=dict(train_size=size,target_id=i,target_smiles=query[i].smiles,target_n=len(query[i].atoms),
                 predicted_n=len(emb),draw=draw,task="proposal_challenge",variant="retrieval_seed",
                 projection_mse=0.,predicted_atom_inventory=None,predicted_bond_inventory=None)
        tasks.append(((q,c,emb,None,None,(case.atoms,case.adjacency)),query[i],req))
    # Keep fitted proposal state locally for later experiments; no large
    # unrequested model files are put in the repository.
    torch.save({"config":big.get_config(),"state_dict":{k:v.detach().cpu() for k,v in big.state_dict().items()}},
               output/"mixture256.pt")
    torch.save({"config":empirical.get_config(),"state_dict":{k:v.detach().cpu() for k,v in empirical.state_dict().items()},
                "codebook":codebook},output/"empirical512.pt")
    for est in (r.atom,r.degree,gen.pair):est.n_jobs=1
    light=copy(gen);light.r=copy(r);light.r.raw=copy(raw)
    light.r.raw.cache={};light.r.q_train=light.r.c_train=light.r.train_embeddings=None
    light.proposal=light.train=light.size=None
    snapshot=output/".evaluation.pkl"
    with snapshot.open("wb") as f:cloudpickle.dump(light,f)
    del light,gen,r,raw,train,inv,bank_q,z,p,zt,ct,pt,big,empirical,generated,local_banks
    import gc;gc.collect()
    if device=="mps":torch.mps.empty_cache()
    import psutil
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*snapshot.stat().st_size))))
    meta=dict(train_size=size,targets=[q.smiles for q in query],draws=draws,variants=VARIANTS,methods=METHODS,
              seed=seed,challenge_seed=challenge_seed,budget=budget,steps=steps,workers=workers,evaluation_workers=w,
              exclusion_targets=design["targets"],proposal_losses={"mixture256_nll_first":bigloss[0],
                 "mixture256_nll_last":bigloss[-1],"empirical512_ce_first":code_loss[0],"empirical512_ce_last":code_loss[-1]},
              inventory_head="raw_ridge",raw_target_only=True)
    rows=[];now=time.perf_counter();print(f"Capacity comparison {len(tasks)} requests / {w} processes",flush=True)
    try:
        with parallel_config(backend="loky",inner_max_num_threads=1):
            if w==1:
                with snapshot.open("rb") as f:single=load_trusted_artifact(f)
                stream=(evaluate_ablation_request(single,p,t,r,budget,seed*10000+k) for k,(p,t,r) in enumerate(tasks))
            else:
                stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(snapshot.resolve()),),
                                return_as="generator_unordered",batch_size=1)(
                    delayed(evaluate_ablation)(p,t,r,budget,seed*10000+k) for k,(p,t,r) in enumerate(tasks))
            for done,result in enumerate(stream,1):
                rows.extend(result)
                if done%16==0 or done==len(tasks):
                    print(f"proposal capacity {done}/{len(tasks)} requests in {time.perf_counter()-now:.1f}s",flush=True)
                    write_json_gz(output/"partial.json.gz",dict(metadata=meta,rows=rows))
    finally:snapshot.unlink(missing_ok=True)
    rows.sort(key=lambda r:(r["target_id"],r["draw"],r["variant"],r["method"]))
    assert len(rows)==len(tasks)*len(METHODS)
    write_json_gz(output/"proposal-challenge.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE proposal capacity {len(rows)} measured outputs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--previous-challenge",type=Path,default=Path(".artifacts/molecular_nsppk_ablations/challenge.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_proposals"))
    p.add_argument("--size",type=int,default=16000);p.add_argument("--targets",type=int,default=24)
    p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--steps",type=int,default=5000);p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    p.add_argument("--seed",type=int,default=914);p.add_argument("--challenge-seed",type=int,default=20261225)
    p.add_argument("--device",choices=["mps","cpu"],default="mps" if torch.backends.mps.is_available() else "cpu")
    a=p.parse_args();torch.set_num_threads(a.workers)
    run(a.cohort,a.previous_challenge,a.output,size=a.size,targets=a.targets,draws=a.draws,budget=a.budget,
        steps=a.steps,workers=a.workers,seed=a.seed,challenge_seed=a.challenge_seed,device=a.device)
