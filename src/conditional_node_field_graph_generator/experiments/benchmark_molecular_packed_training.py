"""Isolate host memory/loading and active-batch tensors for dense vs packed data."""
from __future__ import annotations
import argparse,json,resource,time,sys
from pathlib import Path
import numpy as np
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import fitted_inputs,crop_training_batch
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import SOURCE,SCALERS,ROOT

def rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss/2**20
    except ImportError:return None

def bench(mode,out,repeats=100,batch_size=64):
    torch.set_num_threads(2);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (SOURCE/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with SCALERS.open('rb') as f:xs,ys,_=load_trusted_artifact(f)
    with (ROOT/'expanded_model/inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    start=time.perf_counter();before=rss()
    if mode=='dense':
        with np.load(ROOT/'expanded_model/training.npz') as d:
            assert sig==str(d['signature']);data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,head).items()}
        n=data['n'].numpy();batch=lambda ix:crop_training_batch(data,ix,torch.device('cpu'))
    else:
        packed=PackedMolecularDataset(ROOT/'packed_16k_data');assert sig==packed.signature;n=np.asarray(packed.n);packed.prepare_conditions(ev,ys,head)
        batch=lambda ix:packed.batch(ix,torch.device('cpu'),crop=True)
    prep=time.perf_counter()-start;after=rss();rng=np.random.default_rng(914);size_choices,counts=np.unique(n,return_counts=True);weights=counts/counts.sum();samples=[];timing=[]
    for step in range(repeats+5):
        k=rng.choice(size_choices,p=weights);choices=np.flatnonzero(n==k);ix=rng.choice(choices,batch_size,replace=len(choices)<batch_size)
        t=time.perf_counter();b=batch(ix);dt=1000*(time.perf_counter()-t)
        if step>=5:timing.append(dt)
        if step<25:samples.append({key:v.numpy().copy() for key,v in b.items()})
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
    summary=dict(mode=mode,graphs=len(n),repeats=repeats,batch_size=batch_size,input_preparation_seconds=prep,rss_before_mib=before,rss_after_input_mib=after,process_peak_rss_mib=peak,median_batch_ms=float(np.median(timing)),p90_batch_ms=float(np.quantile(timing,.9)))
    (out/(mode+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    with (out/(mode+'_batches.pkl')).open('wb') as f:cloudpickle.dump(samples,f)
    print(summary,flush=True)

def compare(out):
    out=Path(out)
    with (out/'dense_batches.pkl').open('rb') as f:a=load_trusted_artifact(f)
    with (out/'packed_batches.pkl').open('rb') as f:b=load_trusted_artifact(f)
    diff={k:0. for k in a[0]};exact={k:True for k in a[0]}
    for x,y in zip(a,b):
        for k in x:
            diff[k]=max(diff[k],float(np.max(np.abs(x[k]-y[k]))));exact[k]&=bool(np.array_equal(x[k],y[k]));assert np.allclose(x[k],y[k],atol=2e-5,rtol=2e-5),k
    result=dict(batches=len(a),max_absolute_delta=diff,bitwise_equal=exact);(out/'batch_equivalence.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['dense','packed','compare'],required=True);p.add_argument('--out',type=Path,default=ROOT/'packed_batch_benchmark');a=p.parse_args();compare(a.out) if a.mode=='compare' else bench(a.mode,a.out)
