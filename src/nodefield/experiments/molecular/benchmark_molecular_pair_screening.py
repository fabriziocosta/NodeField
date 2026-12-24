"""Exact upper head vs optional low-rank screened head timing and coverage.

The actual held-out inputs are cached by train_molecular_pair_screening in
full precision. Synthetic large shapes test execution cost only. Screened
probabilities are exact for retained pairs but the candidate selection is
approximate and these timings do not include graph solving or fallback.
"""
from __future__ import annotations
import argparse,time,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from conditional_node_field_graph_generator.experiments.molecular_pair_screening import LowRankPairRanker,predict_screened,candidate_mask,valid_pairs
from conditional_node_field_graph_generator.experiments.train_molecular_pair_screening import frozen_models
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import ROOT,synchronize


def load_ranker(path,device,model_dir=None):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if model_dir is not None:
        for key,filename in [('decoder_sha256','typed_proposal_expanded.pt'),('generator_sha256','joint_set_realizable.pt')]:
            actual=hashlib.sha256((Path(model_dir)/filename).read_bytes()).hexdigest()
            if ck['signature'][key]!=actual:raise ValueError('Ranker belongs to different frozen context weights.')
    ranker=LowRankPairRanker(**ck['config']).to(device).eval();ranker.load_state_dict(ck['state']);return ranker


@torch.no_grad()
def time_head(decoder,ranker,x,q,mask,device,ks,reps,warm,spanning=True):
    dense=decoder.predict(x,q,mask);outputs={};times={k:[] for k in ['exact_upper',*ks]}
    functions={'exact_upper':lambda:decoder.predict(x,q,mask)}
    for k in ks:
        pred=predict_screened(decoder,ranker,x,q,mask,k,spanning=spanning);a,d,p,keep,s=pred
        err=max(float((a-dense[0]).abs().max()),float((d-dense[1]).abs().max()),float((p[keep]-dense[2][keep]).abs().max()))
        if err>2e-5:raise AssertionError(f'Screened pair probabilities differ on retained pairs: {err}')
        outputs[k]=dict(candidate_pairs=int(keep.sum().item()//2),retained_max_abs_error=err)
        functions[k]=lambda k=k:predict_screened(decoder,ranker,x,q,mask,k,spanning=spanning)
    for _ in range(warm):
        for fn in functions.values():fn()
        synchronize(device)
    rng=np.random.default_rng(914)
    names=['exact_upper',*ks]
    for r in range(reps):
        for i in rng.permutation(len(names)):
            k=names[i];synchronize(device);start=time.perf_counter();functions[k]();synchronize(device);times[k].append(1000*(time.perf_counter()-start))
    total=int(valid_pairs(mask).sum().item()//2);outputs['exact_upper']=dict(candidate_pairs=total,retained_max_abs_error=0.)
    return [dict(method='exact_upper' if k=='exact_upper' else 'screened',k=None if k=='exact_upper' else int(k),
                 n=int(mask.sum(1).max()),batch_size=len(mask),total_pairs=total,spanning=spanning,
                 median_ms=float(np.median(ts)),min_ms=float(min(ts)),max_ms=float(max(ts)),reps=reps,**outputs[k]) for k,ts in times.items()]


def run(args):
    device=torch.device(args.device);torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    _,_,_,_,decoder,_,_,_,_=frozen_models(args.model_dir,device);ranker=load_ranker(args.ranker,device,args.model_dir)
    rows=[];out=args.output/f'head_timing_{args.mode}_{args.device}{args.label}.csv';args.output.mkdir(parents=True,exist_ok=True)
    if args.mode=='synthetic':
        for n in args.sizes:
            for B in args.batches:
                x=torch.rand(B,n,decoder.node_dim,device=device);q=torch.rand(B,decoder.condition_dim,device=device)*.1;mask=torch.ones(B,n,dtype=torch.bool,device=device)
                r=time_head(decoder,ranker,x,q,mask,device,args.ks,args.reps,args.warm,False if args.no_spanning else ('connect' if args.connect_only else True))
                for v in r:v.update(mode='synthetic',kind='synthetic',index=-1,device=args.device,ranker=args.ranker.stem)
                rows.extend(r);print('synthetic',n,B,[(v['k'],round(v['median_ms'],3),v['candidate_pairs']) for v in r],flush=True);pd.DataFrame(rows).to_csv(out,index=False)
    else:
        cache=np.load(args.output/'heldout_context_cache.npz');ns=cache['n'];rng=np.random.default_rng(args.seed)
        bins=[(6,12),(13,16),(17,20),(21,24),(25,28),(29,32),(33,36),(37,38)];indices=[]
        for lo,hi in bins:
            ix=np.flatnonzero((ns>=lo)&(ns<=hi));indices.extend(rng.choice(ix,min(len(ix),args.per_bin),replace=False))
        for kind in ('generated','true'):
            for i in indices:
                n=int(ns[i]);x=torch.as_tensor(cache['x_'+kind][i:i+1,:n],dtype=torch.float32,device=device);q=torch.as_tensor(cache['qscaled'][i:i+1],dtype=torch.float32,device=device);mask=torch.ones((1,n),dtype=torch.bool,device=device)
                r=time_head(decoder,ranker,x,q,mask,device,args.ks,args.reps,args.warm,False if args.no_spanning else ('connect' if args.connect_only else True))
                for v in r:v.update(mode='real_heldout',kind=kind,index=int(i),device=args.device,ranker=args.ranker.stem)
                rows.extend(r)
            print('real heldout',kind,len(indices),'queries',flush=True);pd.DataFrame(rows).to_csv(out,index=False)
    print('COMPLETE',out,len(rows),'timings',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['synthetic','real'],default='synthetic');p.add_argument('--model-dir',type=Path,default=ROOT/'expanded_model');p.add_argument('--output',type=Path,default=ROOT/'pair_screening');p.add_argument('--ranker',type=Path,default=ROOT/'pair_screening/pair_ranker_truth0.7.pt');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=1);p.add_argument('--sizes',type=int,nargs='+',default=[38,64,128,192,256]);p.add_argument('--batches',type=int,nargs='+',default=[1,8]);p.add_argument('--ks',type=int,nargs='+',default=[4,6,8]);p.add_argument('--reps',type=int,default=7);p.add_argument('--warm',type=int,default=2);p.add_argument('--seed',type=int,default=914);p.add_argument('--per-bin',type=int,default=3);p.add_argument('--no-spanning',action='store_true');p.add_argument('--connect-only',action='store_true');p.add_argument('--label',default='');a=p.parse_args();run(a)
