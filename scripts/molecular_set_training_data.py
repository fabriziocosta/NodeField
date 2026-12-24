"""Prepare graph-balanced supervised node sets in the fitted NSPPK coordinates."""
from __future__ import annotations
import argparse,hashlib,time
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from scripts.run_molecular_nsppk_conditioning import parse_case,typed_graph,read_json_gz

def encode_block(kernel,node_scaler,smiles,capacity):
    cases=[parse_case(s) for s in smiles]
    gs=[typed_graph(c.atoms,c.adjacency) for c in cases]
    roots=kernel.root_kernel.transform(gs);local=kernel.local_kernel.transform(gs)
    dim=len(node_scaler.scale_)
    x=np.zeros((len(cases),capacity,dim),np.float32)
    labels=np.zeros((len(cases),capacity),np.int16);adj=np.zeros((len(cases),capacity,capacity),np.int8);ns=[]
    for i,(c,a,b) in enumerate(zip(cases,local,roots)):
        v=kernel.project(a,b).toarray();n=len(c.atoms);ns.append(n)
        x[i,:n]=node_scaler.transform(v)
        labels[i,:n]=c.atoms;adj[i,:n,:n]=c.adjacency
    q=np.stack([np.asarray(r.sum(axis=0)).ravel() for r in roots]).astype(np.float32)
    return x,q,labels,adj,np.asarray(ns,np.int16)

def prepare(source,cohort,out,size,workers,capacity=20):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=read_json_gz(cohort);smiles=raw['train'][:size];assert len(smiles)==size
    sig=hashlib.sha256('\n'.join(smiles).encode()).hexdigest()
    with (source/'evaluation-model.pkl').open('rb') as f:ev=cloudpickle.load(f)
    now=time.perf_counter();rows=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator',batch_size=1)(delayed(encode_block)(
            ev.raw.node_kernel,ev.node_scaler,smiles[i:i+64],capacity) for i in range(0,size,64))
        for i,r in enumerate(stream,1):
            rows.append(r)
            if i%16==0 or i*64>=size:print(f'Encoded {min(i*64,size)}/{size} molecule node sets in {time.perf_counter()-now:.1f}s',flush=True)
    x,q,labels,adj,ns=(np.concatenate([r[i] for r in rows]) for i in range(5))
    assert len(x)==size and np.array_equal(q[:,0],ns) and np.array_equal(q[:,1],(adj>0).sum((1,2)))
    # Before training, verify the sum in standardized root coordinates.
    nlocal=ev.raw.node_kernel.local_svd.components_.shape[0]
    goal=(ev.raw.node_kernel.graph_projection(q)-ns[:,None]*ev.node_scaler.mean_[nlocal:])/ev.node_scaler.scale_[nlocal:]
    actual=x[:,:,nlocal:].sum(1);err=np.max(np.abs(goal-actual))
    print(f'Root sum max absolute error: {err:.3g}',flush=True)
    if err>0.005:raise ValueError('Additive projection inconsistent')
    np.savez(out/'training.npz',x=x,q=q,labels=labels,adj=adj,n=ns,signature=sig,train_size=size)
    print('COMPLETE training data',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','cohort','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--size',type=int,default=16000);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();prepare(a.source,a.cohort,a.out,a.size,a.workers)
