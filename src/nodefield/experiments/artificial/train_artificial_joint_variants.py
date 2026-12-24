"""Balanced generator realization continuations and joint head adaptation.

No grammar-checker loss or parameter projection: only q-conditioned actual
training node alignment and generic typed supervision. Keep all variants
separate to compare actual structural outcomes.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,load_data,batch,align
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import graph_balanced_mse
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss


def balanced_graph_loss(head,x,q,mask,labels,adj):
    """Generic upper pair loss with existence positive/negative equal weight.

    Other terms are the same as typed_loss. Graphs are sparse, so the usual
    all-pair BCE can be dominated by absent edges. Equal class weighting is
    an explicit objective change, not a claim of unchanged logits/calibration.
    """
    atom,degree,e,types,u,v=head.forward_upper(x,q,mask)
    active=mask[:,u]&mask[:,v];target=adj[:,u,v];positive=active&(target>0);negative=active&~positive
    deg=(adj>0).sum(-1).clamp(max=head.max_degree)
    mean=lambda loss,valid:(loss*valid).sum()/valid.sum().clamp_min(1)
    a=mean(F.cross_entropy(atom.transpose(1,2),torch.where(mask,labels,0),reduction='none'),mask)
    d=mean(F.cross_entropy(degree.transpose(1,2),deg.long(),reduction='none'),mask)
    bce=F.binary_cross_entropy_with_logits(e,(target>0).to(e.dtype),reduction='none');exist=.5*(mean(bce,positive)+mean(bce,negative))
    bond=mean(F.cross_entropy(types.transpose(1,2),torch.where(positive,target-1,0).long(),reduction='none'),positive)
    p=e.sigmoid()*active;sums=p.new_zeros(x.shape[:2]).index_add(1,u,p).index_add(1,v,p);expected=(degree.softmax(-1)*torch.arange(degree.shape[-1],device=x.device)).sum(-1)
    agree=mean(F.smooth_l1_loss(sums,expected,reduction='none'),mask)+F.smooth_l1_loss(p.sum(1)/mask.sum(1),(adj>0).sum((1,2))/2/mask.sum(1))
    return a+d+exist+bond+.2*agree


def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads);device=torch.device(args.device)
    joint=args.mode=='joint';start_variant='joint_matched' if joint else 'joint_base';head_variant=args.start_head if joint else 'generic_head'
    net,head=load_models(args.model_dir,start_variant,device,head_variant=head_variant);head.requires_grad_(joint);net.requires_grad_(True)
    data=load_data(args.data/'training.npz');dev=load_data(args.data/'dev.npz');held=load_data(args.data/'heldout.npz');ns=data['n'].numpy()
    buckets=[np.flatnonzero(ns==n) for n in np.unique(ns)];weights=np.asarray([len(v) for v in buckets],float)/len(ns);rng=np.random.default_rng(args.seed+1)
    def losses(b,balanced=False):
        z,m,_=net(b['q'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=align(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'],type_cost=.08 if net.motif_slots else 0.)
        node=graph_balanced_mse(z,x,m);fn=balanced_graph_loss if balanced else typed_loss;graph=fn(head,z,b['q']/net.q_scale,m,l,a)
        return node+args.weight*graph,node,graph
    @torch.no_grad()
    def measure(data):
        net.eval();head.eval();rows=[]
        for i in range(0,len(data['n']),args.batch):
            b=batch(data,np.arange(i,min(i+args.batch,len(data['n']))),device);_,n,g=losses(b);rows.append((float(n.cpu()),float(g.cpu())))
        n,g=np.mean(rows,axis=0);return dict(node_mse=float(n),node_rmse=float(np.sqrt(n)),graph_loss=float(g))
    initial=measure(dev);print('Initial',args.name,initial,flush=True);parameters=[dict(params=net.parameters(),lr=.0006 if not joint else .0004)]
    if joint:parameters.append(dict(params=head.parameters(),lr=.0006))
    opt=torch.optim.AdamW(parameters,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0001);net.train();head.train(joint);t=time.perf_counter();history=[]
    for step in range(args.steps):
        pool=buckets[rng.choice(len(buckets),p=weights)];ix=rng.choice(pool,args.batch,replace=len(pool)<args.batch);b=batch(data,ix,device)
        loss,n,g=losses(b,balanced=joint);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        if joint:torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
        opt.step();sched.step();history.append([float(v.detach().cpu()) for v in (loss,n,g)])
        if (step+1)%200==0 or step==args.steps-1:
            stat=measure(dev);print(args.name,step+1,stat,'elapsed',round(time.perf_counter()-t,1),flush=True);net.train();head.train(joint)
            torch.save(dict(config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},step=step+1,dev=stat),args.model_dir/f'{args.name}.pt')
            if joint:torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},args.model_dir/'generic_head_joint_balanced.pt')
    report=dict(mode=args.mode,name=args.name,weight=args.weight,steps=args.steps,initial=initial,dev=measure(dev),heldout=measure(held),balanced_existence=joint,elapsed_seconds=time.perf_counter()-t)
    (args.model_dir/f'{args.name}_summary.json').write_text(json.dumps(report,indent=2)+'\n');np.save(args.model_dir/f'{args.name}_history.npy',np.asarray(history));print('COMPLETE',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--model-dir',type=Path,default=Path('.artifacts/artificial_joint_set/wide/models'));p.add_argument('--mode',choices=['frozen','joint'],default='frozen');p.add_argument('--name',required=True);p.add_argument('--weight',type=float,required=True);p.add_argument('--start-head',default='generic_head_matched_adapted');p.add_argument('--steps',type=int,default=800);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=211);p.add_argument('--batch',type=int,default=64);train(p.parse_args())
