"""Adapt the 20-atom typed head to real 6–38-atom generated node sets.

This is an exploratory quality control, separate from the exact efficiency
ablations. The expanded node generator and its inventory stay frozen;
training uses only its existing training data and Hungarian alignment.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import (ConditionalJointSet,load_frozen,fitted_inputs,assignment,crop_training_batch)
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import SOURCE,SCALERS,ROOT,synchronize

def train(model_dir,checkpoint,steps=1600,batch_size=64,device_name='mps',seed=914):
    model_dir=Path(model_dir);out=model_dir/'typed_proposal_expanded.pt';device=torch.device(device_name);torch.set_num_threads(2);torch.manual_seed(seed)
    with (SOURCE/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    with np.load(model_dir/'training.npz') as d:
        if sig!=str(d['signature']):raise ValueError('Wrong training data')
        decoder,xs,ys,scale,bias=load_frozen(SOURCE,SCALERS,ev,device)
        data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,inv).items()}
    ck=torch.load(model_dir/checkpoint,map_location='cpu',weights_only=True);assert ck['training_signature']==sig
    net=ConditionalJointSet(**ck['config']).to(device).eval();net.load_state_dict(ck['state']);
    for p in net.parameters():p.requires_grad_(False)
    for p in decoder.parameters():p.requires_grad_(True)
    rng=np.random.default_rng(seed);order=rng.permutation(len(data['n']));dev=order[:1000];train=order[1000:]
    sizes=data['n'].numpy();buckets=[train[sizes[train]==n] for n in np.unique(sizes[train])];weights=np.asarray([len(b) for b in buckets],float)/len(train)
    def batch(ix):return crop_training_batch(data,ix,device)
    @torch.no_grad()
    def proposals(b):
        z,m=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
        x,l,a=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'])
        return z,m,x,l,a
    @torch.no_grad()
    def measure():
        decoder.eval();loss=[];clean=[]
        for j in range(0,len(dev),batch_size):
            b=batch(dev[j:j+batch_size]);z,m,x,l,a=proposals(b)
            loss.append(float(typed_loss(decoder,z*scale+bias,b['q'],m,l,a).cpu()))
            clean.append(float(typed_loss(decoder,x*scale+bias,b['q'],m,l,a).cpu()))
        return dict(generated_loss=float(np.mean(loss)),true_node_loss=float(np.mean(clean)))
    before=measure();print('Initial',before,flush=True);optimizer=torch.optim.AdamW(decoder.parameters(),lr=.0007,weight_decay=.001);log=[];start=time.perf_counter();decoder.train()
    for step in range(steps):
        pool=buckets[rng.choice(len(buckets),p=weights)];ix=rng.choice(pool,batch_size,replace=len(pool)<batch_size);b=batch(ix);now=time.perf_counter();z,m,x,l,a=proposals(b)
        # Train mostly on predicted complete node sets, with occasional clean
        # and intermediate matched sets to preserve the original typed decoder.
        r=torch.rand((len(ix),1,1),device=device);mix=torch.where(r<.65,1.,torch.where(r<.85,torch.rand_like(r),0.))
        noisy=x+(z-x)*mix;loss=typed_loss(decoder,noisy*scale+bias,b['q'],m,l,a)
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.);optimizer.step();synchronize(device)
        log.append(dict(step=step+1,n=int(sizes[ix[0]]),loss=float(loss.detach().cpu()),step_ms=1000*(time.perf_counter()-now)))
        if (step+1)%400==0 or step==steps-1:
            print(step+1,'loss',np.mean([x['loss'] for x in log[-100:]]),'wall',round(time.perf_counter()-start,1),flush=True)
            torch.save({k:v.detach().cpu() for k,v in decoder.state_dict().items()},out)
    after=measure();elapsed=time.perf_counter()-start;pd.DataFrame(log).to_csv(model_dir/'typed_size_training_history.csv',index=False)
    summary=dict(steps=steps,batch_size=batch_size,device=device_name,train_size=len(train),development_size=len(dev),checkpoint=checkpoint,before=before,after=after,elapsed_seconds=elapsed)
    (model_dir/'typed_size_training_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('COMPLETE',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,default=ROOT/'expanded_model');p.add_argument('--checkpoint',default='joint_set_realizable.pt');p.add_argument('--steps',type=int,default=1600);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--device',default='mps');a=p.parse_args();train(a.model_dir,a.checkpoint,a.steps,a.batch_size,a.device)
