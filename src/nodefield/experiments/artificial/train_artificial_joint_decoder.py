"""Optional proposal-aware adaptation of generic artificial typed graph head.

Frozen condition-only joint node generator. Train the head on its sampled
node sets and Hungarian-aligned training graph labels/edges, mixing some
clean and interpolated rows. No grammar checker, structural parameter error,
reference hidden graph, or topology projection is part of the loss/inference.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,load_data,batch,align
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss


def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads);device=torch.device(args.device)
    net,head=load_models(args.model_dir,args.variant,device);net.eval().requires_grad_(False);head.requires_grad_(True)
    data=load_data(args.data/'training.npz');dev=load_data(args.data/'dev.npz');held=load_data(args.data/'heldout.npz');ns=data['n'].numpy()
    buckets=[np.flatnonzero(ns==n) for n in np.unique(ns)];weights=np.asarray([len(v) for v in buckets],float)/len(ns);rng=np.random.default_rng(args.seed)
    @torch.no_grad()
    def proposals(b):
        z,m,_=net(b['q'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=align(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'],type_cost=.08 if net.motif_slots else 0.)
        return z,m,x,l,a
    @torch.no_grad()
    def measure(data):
        head.eval();net.eval();rows=[]
        for i in range(0,len(data['n']),args.batch):
            b=batch(data,np.arange(i,min(i+args.batch,len(data['n']))),device);z,m,x,l,a=proposals(b);q=b['q']/net.q_scale
            rows.append((float(typed_loss(head,z,q,m,l,a).cpu()),float(typed_loss(head,x,q,m,l,a).cpu())))
        z,x=np.mean(rows,axis=0);return dict(generated_graph_loss=float(z),clean_graph_loss=float(x))
    before=measure(dev);print('Generic adapted head initial dev',before,flush=True);opt=torch.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.001);t=time.perf_counter();history=[];head.train();net.train()
    for step in range(args.steps):
        pool=buckets[rng.choice(len(buckets),p=weights)];ix=rng.choice(pool,args.batch,replace=len(pool)<args.batch);b=batch(data,ix,device);z,m,x,l,a=proposals(b)
        r=torch.rand((len(ix),1,1),device=device);mix=torch.where(r<.65,1.,torch.where(r<.85,torch.rand_like(r),0.));v=x+(z-x)*mix
        loss=typed_loss(head,v,b['q']/net.q_scale,m,l,a);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step();history.append(float(loss.detach().cpu()))
        if (step+1)%200==0 or step==args.steps-1:
            stat=measure(dev);print('adapted head',step+1,stat,'elapsed',round(time.perf_counter()-t,1),flush=True);head.train();net.train()
            torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},args.model_dir/f'{args.head_output}.pt')
    after=measure(dev);test=measure(held);summary=dict(steps=args.steps,before=before,after=after,heldout=test,elapsed_seconds=time.perf_counter()-t)
    (args.model_dir/f'{args.summary_name}.json').write_text(json.dumps(summary,indent=2)+'\n');np.save(args.model_dir/f'{args.summary_name}_history.npy',np.asarray(history));print('COMPLETE',summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--model-dir',type=Path,default=Path('.artifacts/artificial_joint_set/wide/models'));p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=211);p.add_argument('--steps',type=int,default=600);p.add_argument('--variant',default='joint_realizable');p.add_argument('--head-output',default='generic_head_adapted');p.add_argument('--summary-name',default='adapted_head_summary');p.add_argument('--batch',type=int,default=64);train(p.parse_args())
