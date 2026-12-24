"""Timing the 30k architecture's training path as graph size grows.

Controlled synthetic tensors test the same dimensions and operations beyond
its trained 20-node capacity; no generated-graph quality is implied. Seeded
real training subsets benchmark fixed capacity versus cropping on the same
molecules. Stage timings synchronize MPS, while complete optimizer steps are
also measured without stage synchronization. Use --mode and --device to
interleave benchmarks without competing for the same accelerator.
"""
from __future__ import annotations
import argparse,csv,gc,json,resource,time
from pathlib import Path
import numpy as np
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,assignment,graph_balanced_mse,crop_training_batch,fitted_inputs,load_frozen
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead,typed_loss,typed_loss_dense
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS


def synchronize(device):
    if device.type=='mps':torch.mps.synchronize()
    elif device.type=='cuda':torch.cuda.synchronize(device)


def memory(device):
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    # macOS ru_maxrss is bytes; Linux is KB. Here report actual process HWM.
    if __import__('sys').platform!='darwin':rss*=1024
    return rss,torch.mps.current_allocated_memory()/2**20 if device.type=='mps' else None


def synthetic(n,b,cap,device,seed=914):
    gen=torch.Generator().manual_seed(seed+n)
    q=torch.rand((b,2048),generator=gen);goal=torch.randn(b,64,generator=gen)
    x=torch.randn(b,cap,96,generator=gen);x[:,n:]=0
    sizes=torch.full((b,),n,dtype=torch.long);e=torch.full((b,),float(n-1))
    labels=torch.randint(0,len(ELEMENTS),(b,cap),generator=gen);labels[:,n:]=0
    counts=torch.stack([torch.bincount(l[:n],minlength=len(ELEMENTS)) for l in labels]).float()
    slots=torch.zeros_like(labels)
    for i,c in enumerate(counts):slots[i,:n]=torch.repeat_interleave(torch.arange(len(c)),c.long())
    # Realistic sparse connected graph topology for loss; targets are generic
    # path-like adjacency, not claims of chemical validity or training labels.
    adj=torch.zeros((b,cap,cap),dtype=torch.long);u=torch.arange(n-1);adj[:,u,u+1]=adj[:,u+1,u]=1
    d=dict(q=q,goal=goal,n=sizes,e=e,counts=counts,slots=slots,x=x,labels=labels,adj=adj)
    return d


def load_real(args):
    """Use real 30k train examples; select a fixed seeded batch per size."""
    out=args.output/'real_batch_cache.npz';args.output.mkdir(parents=True,exist_ok=True)
    dataset=Path(args.dataset)
    if out.exists():
        cached=np.load(out);signature=str(cached['signature']);n=cached['n'];cache_batch=int(cached['batch_size']);cache_seed=int(cached['seed'])
        if signature==str(np.load(dataset)['signature']) and cache_batch==args.batch and cache_seed==args.seed and set(args.sizes)<=set(n.tolist()):
            return {k:torch.as_tensor(cached[k]) for k in ('q','goal','n','e','counts','slots','x','labels','adj')}
    with (Path(args.source)/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (Path(args.model_dir)/'inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    _,xs,ys,_,_=load_frozen(args.source,args.scalers,ev,torch.device('cpu'))
    data=np.load(dataset);n=data['n'];rng=np.random.default_rng(args.seed)
    assert str(data['signature'])==sig
    rows=[]
    for size in args.sizes:
        ix=np.flatnonzero(n==size)
        if not len(ix):continue
        rows.extend(rng.choice(ix,args.batch,replace=len(ix)<args.batch).tolist())
    ids=np.asarray(rows);subset={k:data[k][ids] for k in ('q','n','x','labels','adj')}
    raw=fitted_inputs(subset,ev,xs,ys,head)
    np.savez_compressed(out,**raw,signature=sig,batch_size=args.batch,seed=args.seed,indices=ids)
    return {k:torch.as_tensor(v) for k,v in raw.items()}


def benchmark(net,decoder,b,device,upper,reps,warm,scale,bias,batched_assignment,graph_weight=.2,factor_sum=False,pair_chunk_size=None):
    opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    if upper:lossf=lambda *a:typed_loss(*a,factor_sum=factor_sum,pair_chunk_size=pair_chunk_size)
    else:lossf=typed_loss_dense
    net.train();decoder.eval();decoder.requires_grad_(False)
    def step(split=False):
        stage={};sync=lambda:synchronize(device)
        opt.zero_grad(set_to_none=True);sync();t=time.perf_counter();t0=t
        z,mask=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
        if split:
            sync();t1=time.perf_counter();stage['node_forward_ms']=1000*(t1-t);t=t1
            if device.type=='mps':stage['mps_after_node_mb']=torch.mps.current_allocated_memory()/2**20
        x,labels,adj=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'],batched_cost=batched_assignment)
        if split:sync();t1=time.perf_counter();stage['matching_ms']=1000*(t1-t);t=t1
        nl=graph_balanced_mse(z,x,mask);gl=lossf(decoder,z*scale+bias,b['q'],mask,labels,adj) if graph_weight else nl.new_zeros(())
        loss=nl+graph_weight*gl
        if split:
            sync();t1=time.perf_counter();stage['realization_forward_ms']=1000*(t1-t);t=t1
            if device.type=='mps':stage['mps_after_realization_mb']=torch.mps.current_allocated_memory()/2**20
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        if split:
            sync();t1=time.perf_counter();stage['backward_ms']=1000*(t1-t);t=t1
            if device.type=='mps':stage['mps_after_backward_mb']=torch.mps.current_allocated_memory()/2**20
        opt.step();sync();t1=time.perf_counter();stage['optimizer_ms']=1000*(t1-t)
        stage['step_ms']=1000*(t1-t0)
        if not torch.isfinite(loss):raise ValueError('Nonfinite optimization step')
        return stage
    sync=lambda:synchronize(device)
    for _ in range(warm):step()
    times=[step() for _ in range(reps)]
    breakdown=[step(True) for _ in range(max(2,reps//2))]
    row={k:float(np.median([v[k] for v in breakdown])) for k in breakdown[0] if k!='step_ms'}
    row.update(step_ms=float(np.median([v['step_ms'] for v in times])),step_min_ms=float(min(v['step_ms'] for v in times)),step_max_ms=float(max(v['step_ms'] for v in times)),reps=reps)
    row['peak_process_rss_mb'],row['mps_live_after_mb']=memory(device)
    return row


def run(args):
    device=torch.device(args.device);torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.mode=='real':
        data=load_real(args)
        with (Path(args.source)/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
        decoder,xs,ys,scale,bias=load_frozen(args.source,args.scalers,ev,device)
        ck=torch.load(Path(args.model_dir)/f'{args.model_name}.pt',map_location='cpu',weights_only=True);config=ck['config'];state=ck['state'];cap=config['capacity']
    else:
        # Identical width/layers/heads/dimensions to the best learned model;
        # larger learned slot tables are fresh random stress-test parameters.
        cap=max(args.sizes);config=dict(q_dim=2048,node_dim=96,local_dim=32,capacity=cap,width=256,layers=4,heads=8)
        init=ConditionalJointSet(**config);state=init.state_dict();del init
        decoder=TypedGraphHead(96,2048,hidden_dim=96,layers=3,heads=4).to(device)
        scale=torch.ones(96,device=device);bias=torch.zeros(96,device=device)
    rows=[]
    variants=args.variants or (['dense_full','upper_full','dense_crop','upper_crop'] if args.mode=='real' else ['dense_crop','upper_crop','node_only'])
    destination=args.output/f'{args.mode}_{args.device}_b{args.batch}{args.label}.csv'
    for n in args.sizes:
        if args.mode=='real':
            ix=np.flatnonzero(data['n'].numpy()==n)
            if not len(ix):continue
            if len(ix)>args.batch:ix=ix[:args.batch]
            d={k:v[ix] for k,v in data.items()}
        else:d=synthetic(n,args.batch,n,'cpu',args.seed)
        for variant in variants:
            if args.mode=='synthetic' and variant.endswith('_full'):continue
            torch.manual_seed(args.seed);net=ConditionalJointSet(**config);net.load_state_dict(state);net=net.to(device)
            b=(crop_training_batch(d,np.arange(len(d['n'])),device) if not variant.endswith('_full') else {k:v.to(device) for k,v in d.items()})
            t=b['x'].shape[1];B=len(b['n']);upper=variant.startswith('upper');weight=0 if variant=='node_only' else .2
            factor='factored' in variant;chunk=args.chunk if 'checkpoint' in variant else None
            pair_count=t*(t-1)//2 if upper else t*t
            feature_len=384 if factor else 576
            feature_elements=B*(min(chunk,pair_count) if chunk else pair_count)*feature_len if weight else 0
            row=dict(mode=args.mode,device=args.device,variant=variant,n=n,batch=B,padded_width=t,width=config['width'],layers=config['layers'],threads=args.threads,
                     factor_sum=factor,pair_chunk_size=chunk,pair_feature_elements=feature_elements,pair_feature_mb=feature_elements*4/2**20)
            try:row.update(benchmark(net,decoder,b,device,upper,args.reps,args.warm,scale,bias,upper,weight,factor,chunk));row['status']='ok'
            except RuntimeError as err:row['status']=str(err)[:250]
            rows.append(row);print(json.dumps(row),flush=True)
            fields=list(dict.fromkeys(k for r in rows for k in r));
            with destination.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            del net,b;gc.collect()
            if device.type=='mps':torch.mps.empty_cache()
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['real','synthetic'],default='synthetic');p.add_argument('--device',default='cpu')
    p.add_argument('--sizes',type=int,nargs='+',default=[8,16,32,64,96,128]);p.add_argument('--batch',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--reps',type=int,default=5);p.add_argument('--warm',type=int,default=2);p.add_argument('--seed',type=int,default=914)
    p.add_argument('--variants',nargs='+',choices=['dense_full','upper_full','dense_crop','upper_crop','node_only','upper_factored','upper_checkpoint','upper_factored_checkpoint'])
    p.add_argument('--chunk',type=int,default=2048);p.add_argument('--label',default='')
    p.add_argument('--source',default='.artifacts/molecular_nsppk_additive_fresh_16k');p.add_argument('--scalers',default='.artifacts/molecular_field_energy_16k/scalers.pkl');p.add_argument('--dataset',default='.artifacts/molecular_joint_set_30k/training.npz');p.add_argument('--model-dir',default='.artifacts/molecular_joint_set_30k');p.add_argument('--model-name',default='joint_set_realizable');p.add_argument('--output',type=Path,default=Path('.artifacts/molecular_size_scaling/training'))
    run(p.parse_args())
if __name__=='__main__':main()
