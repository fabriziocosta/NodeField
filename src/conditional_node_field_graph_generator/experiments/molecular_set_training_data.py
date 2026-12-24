"""Prepare graph-balanced supervised node sets in the fitted NSPPK coordinates."""
from __future__ import annotations
import argparse,hashlib,time,json
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case,typed_graph,read_json_gz

def encode_block(kernel,node_scaler,smiles,capacity,reference=False):
    if capacity>20:
        from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
        cases=[parse_large(s,max_size=capacity) for s in smiles]
    else:cases=[parse_case(s) for s in smiles]
    if any(c is None or len(c.atoms)>capacity for c in cases):
        raise ValueError("Molecule invalid or outside requested training capacity")
    gs=[typed_graph(c.atoms,c.adjacency) for c in cases]
    if reference:
        local=kernel.local_kernel.transform(gs)
        root_ref=getattr(kernel.root_kernel,"reference_transform",kernel.root_kernel.transform)
        roots=root_ref(gs)
    else:local,roots=kernel.raw_local_and_root_rows(gs)
    dim=len(node_scaler.scale_)
    x=np.zeros((len(cases),capacity,dim),np.float32)
    labels=np.zeros((len(cases),capacity),np.int16);adj=np.zeros((len(cases),capacity,capacity),np.int8);ns=[]
    for i,(c,a,b) in enumerate(zip(cases,local,roots)):
        v=kernel.project(a,b).toarray();n=len(c.atoms);ns.append(n)
        x[i,:n]=node_scaler.transform(v)
        labels[i,:n]=c.atoms;adj[i,:n,:n]=c.adjacency
    q=np.stack([np.asarray(r.sum(axis=0)).ravel() for r in roots]).astype(np.float32)
    return x,q,labels,adj,np.asarray(ns,np.int16)

def prepare(source,cohort,out,size,workers,capacity=20,*,reference=False,save=True,verify_against=None):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=read_json_gz(cohort);smiles=raw['train'][:size];assert len(smiles)==size
    sig=hashlib.sha256('\n'.join(smiles).encode()).hexdigest()
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    now=time.perf_counter();rows=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator',batch_size=1)(delayed(encode_block)(
            ev.raw.node_kernel,ev.node_scaler,smiles[i:i+64],capacity,reference) for i in range(0,size,64))
        for i,r in enumerate(stream,1):
            rows.append(r)
            if i%16==0 or i*64>=size:print(f'Encoded {min(i*64,size)}/{size} molecule node sets in {time.perf_counter()-now:.1f}s',flush=True)
    encode_elapsed=time.perf_counter()-now
    x,q,labels,adj,ns=(np.concatenate([r[i] for r in rows]) for i in range(5))
    assert len(x)==size and np.array_equal(q[:,0],ns) and np.array_equal(q[:,1],(adj>0).sum((1,2)))
    # Before training, verify the sum in standardized root coordinates.
    nlocal=ev.raw.node_kernel.local_svd.components_.shape[0]
    goal=(ev.raw.node_kernel.graph_projection(q)-ns[:,None]*ev.node_scaler.mean_[nlocal:])/ev.node_scaler.scale_[nlocal:]
    actual=x[:,:,nlocal:].sum(1);err=np.max(np.abs(goal-actual))
    print(f'Root sum max absolute error: {err:.3g}',flush=True)
    if err>0.005:raise ValueError('Additive projection inconsistent')
    arrays=dict(x=x,q=q,labels=labels,adj=adj,n=ns,signature=sig,train_size=size)
    exact=None
    if verify_against is not None:
        with np.load(verify_against) as ref:
            exact={k:bool(np.array_equal(v,ref[k])) for k,v in arrays.items()}
        if not all(exact.values()):raise AssertionError(f'Feature output differs from reference: {exact}')
    if save:np.savez(out/'training.npz',**arrays)
    summary=dict(size=size,capacity=capacity,workers=workers,reference=reference,encoding_seconds=encode_elapsed,total_seconds=time.perf_counter()-now,graphs_per_second=size/encode_elapsed,root_sum_max_abs_error=float(err),exact_arrays=exact)
    (out/'preparation-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('COMPLETE training data',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','cohort','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--size',type=int,default=16000);p.add_argument('--workers',type=int,default=6);p.add_argument('--capacity',type=int,default=20);p.add_argument('--reference',action='store_true');p.add_argument('--no-save',action='store_true');p.add_argument('--verify-against',type=Path)
    a=p.parse_args();prepare(a.source,a.cohort,a.out,a.size,a.workers,a.capacity,reference=a.reference,save=not a.no_save,verify_against=a.verify_against)
