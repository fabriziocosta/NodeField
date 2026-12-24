"""Collect real graph-reconstruction feedback for sampled joint node sets.

Train-only graph queries. Sample vectors from a learned set generator with
sum-preserving exploration noise, reconstruct chemically valid graphs using
the same frozen typed decoder, and evaluate their *actual* raw NSPPK vectors.
This supplies a non-differentiable reward and realized node representations
for later reward-weighted learning. No held-out feedback is used in fit.
"""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,slot_labels,project_root_sum
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph,typed_graph,molecule
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model
from conditional_node_field_graph_generator.experiments.evaluate_molecular_joint_set import packet

def evaluate(i,k,p,capacity,limit):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import _EVAL_MODEL as ev
    atoms,z,q=p['atoms'],p['z'],p['q'];n=len(atoms)
    a,b=solve_typed_graph(atoms,p['prob'],p['degree'],p['edge_target'],
               bond_count_prior=p['bonds'],required_edge_count=p['required_edges'],time_limit=limit)
    valid=b is not None and molecule(a,b) is not None
    pred=np.zeros((capacity,z.shape[-1]),np.float32);pred[:n]=z
    realized=np.zeros_like(pred);error=np.inf;cosine=0.;violations=np.nan
    if valid:
        v=ev.raw.graph_kernel.transform([typed_graph(a,b)]).toarray()[0]
        error=float(np.linalg.norm(v-q)/np.linalg.norm(q))
        cosine=float(v@q/(np.linalg.norm(v)*np.linalg.norm(q)))
        realized[:n]=ev.encode_batch(a,[b],graph=False)[0][0]
        violations=float(ev.violations(a,[b])[0])
    return i,k,pred,realized,bool(valid),error,cosine,violations

def collect(source,scalers,model_dir,training,out,model_name,count,draws,workers,seed,limit):
    source,model_dir,training,out=map(Path,(source,model_dir,training,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    decoder,xs,ys,scale,bias=load_frozen(source,scalers,ev,torch.device('cpu'))
    chk=torch.load(model_dir/f'{model_name}.pt',map_location='cpu',weights_only=True)
    if chk['training_signature']!=sig:raise ValueError("Model signature mismatch")
    net=ConditionalJointSet(**chk['config']);net.load_state_dict(chk['state'],strict=True);net.train()
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    # Exclude the training-development queries used for model selection.
    split=np.random.default_rng(914).permutation(len(d['q']))[1000:]
    selected=np.random.default_rng(seed).choice(split,count,replace=False)
    q=d['q'][selected];n=d['n'][selected].astype(int);e=np.rint(q[:,1]/2).astype(int)
    pp=head.predict(q)
    ac=np.stack([project_integer_counts(p[1:1+len(ELEMENTS)],int(k)) for p,k in zip(pp,n)])
    bc=np.stack([project_integer_counts(p[1+len(ELEMENTS):-1],int(k)) for p,k in zip(pp,e)])
    nl=ev.raw.node_kernel.local_svd.components_.shape[0]
    goal=(ev.raw.node_kernel.graph_projection(q)-n[:,None]*ev.node_scaler.mean_[nl:])/ev.node_scaler.scale_[nl:]
    qmax=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));qmax=np.where(qmax>0,qmax,1.)
    # Pre-specified exploration noise amplitudes, paired with shared random seed.
    sigmas=np.linspace(0.,.36,num=draws)
    tasks=[];start=time.perf_counter()
    for i,qq in enumerate(q):
        case=dict(q=qq,n=int(n[i]),e=int(e[i]),counts=ac[i],bonds=bc[i])
        qc=torch.as_tensor(qq[None]/qmax,dtype=torch.float32);gg=torch.as_tensor(goal[i:i+1],dtype=torch.float32)
        nt=torch.as_tensor(n[i:i+1]);et=torch.as_tensor(e[i:i+1],dtype=torch.float32)
        ct=torch.as_tensor(ac[i:i+1],dtype=torch.float32);st=torch.as_tensor(slot_labels(ac[i:i+1],20))
        for k,sigma in enumerate(sigmas):
            torch.manual_seed(seed+i*draws+k)
            with torch.no_grad():
                z,m=net(qc,gg,nt,et,ct,st)
                if sigma:z=project_root_sum(z+float(sigma)*torch.randn_like(z),m,gg,nl)
                p=packet(z,case,decoder,qc,scale,bias,20)
            tasks.append((i,k,p,20,limit))
        if (i+1)%128==0:print(f'Feedback proposals {i+1}/{count}',flush=True)
    print(f'Prepared {len(tasks)} proposals in {time.perf_counter()-start:.1f}s',flush=True)
    shape=(count,draws,20,96)
    pred=np.zeros(shape,np.float32);actual=np.zeros(shape,np.float32);valid=np.zeros((count,draws),bool)
    errors=np.full((count,draws),np.inf,np.float32);cos=np.zeros((count,draws),np.float32);violations=np.full((count,draws),np.nan,np.float32)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator_unordered',batch_size=1,initializer=initialize_model,
                        initargs=(str((source/'evaluation-model.pkl').resolve()),))(delayed(evaluate)(*r) for r in tasks)
        for k,(i,j,p,a,v,l2,cc,viol) in enumerate(stream,1):
            pred[i,j]=p;actual[i,j]=a;valid[i,j]=v;errors[i,j]=l2;cos[i,j]=cc;violations[i,j]=viol
            if k%64==0 or k==len(tasks):print(f'Actual reconstruction {k}/{len(tasks)} in {time.perf_counter()-start:.1f}s',flush=True)
    # Reward selection uses actual re-embedding error only, never true graph identity.
    np.savez_compressed(out/'feedback.npz',indices=selected,pred=pred,realized=actual,valid=valid,
                        error=errors,cosine=cos,violations=violations,model_name=model_name,
                        training_signature=sig,seed=seed,sigmas=sigmas,atom_counts=ac,bond_counts=bc)
    any_valid=valid.any(1);best=np.argmin(errors,1)
    print(f'COMPLETE {valid.sum()}/{valid.size} valid, {any_valid.sum()}/{count} with valid candidate')
    print('First mean raw L2',float(errors[:,0][valid[:,0]].mean()),'best',float(errors[np.arange(count),best][any_valid].mean()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','scalers','model-dir','training','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model-name',default='joint_set_realizable');p.add_argument('--count',type=int,default=512)
    p.add_argument('--draws',type=int,default=4);p.add_argument('--workers',type=int,default=8);p.add_argument('--seed',type=int,default=8292);p.add_argument('--limit',type=float,default=2.)
    a=p.parse_args();collect(a.source,a.scalers,a.model_dir,a.training,a.out,a.model_name,a.count,a.draws,a.workers,a.seed,a.limit)
