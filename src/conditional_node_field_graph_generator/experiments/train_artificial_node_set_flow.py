"""Train a generic conditional residual node-set flow around frozen joint proposals."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from conditional_node_field_graph_generator.node_set_flow import ConditionalNodeSetFlow
from conditional_node_field_graph_generator.joint_generation import predict_joint_packets
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_data,load_models,align,batch,make_head
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators,mean_node_map
from conditional_node_field_graph_generator.typed_graph_head import typed_loss

def precompute(path,net,head,device='cpu'):
    d=load_data(path);q=d['q'].numpy();uq,ix,inv=np.unique(q,axis=0,return_index=True,return_inverse=True)
    packets=predict_joint_packets(net.set_model,head,uq,d['n'][ix].numpy(),d['e'][ix].numpy().astype(int),condition_scale=net.q_scale,device=device)
    templates=torch.zeros_like(d['x']);targets=torch.zeros_like(d['x']);labels=torch.zeros_like(d['labels']);adj=torch.zeros_like(d['adj'])
    for i,p in enumerate(packets):
        k=np.flatnonzero(inv==i);n=len(p['z']);templates[k,:n]=torch.as_tensor(p['z'])[None]
    for start in range(0,len(q),128):
        sl=slice(start,start+128)
        x,l,a=align(templates[sl],d['x'][sl],d['labels'][sl],d['adj'][sl],d['slots'][sl],d['n'][sl],type_cost=0.)
        targets[sl]=x;labels[sl]=l;adj[sl]=a
    d['template']=templates;d['x']=targets;d['labels']=labels;d['adj']=adj
    return d

def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads);rng=np.random.default_rng(args.seed);device=torch.device(args.device)
    data,out=args.data,args.out;out.mkdir(parents=True,exist_ok=True)
    net,head=load_models(args.models,variant=args.variant,head_variant=args.head_variant,device='cpu');net.eval();head.eval()
    tr=precompute(data/'training.npz',net,head);dv=precompute(data/'classdev.npz',net,head)
    ns=tr['n'].numpy();buckets=[np.flatnonzero(ns==n) for n in np.unique(ns)];weights=np.asarray([len(v) for v in buckets],float)/len(ns)
    reverse=load_node_estimators(sorted((data/'node_set_condition').glob('estimator_*.pt')))
    for m in reverse:m.to(device)
    f=mean_node_map(reverse);qstd=reverse[0].q_std
    model=ConditionalNodeSetFlow(tr['x'].shape[-1],tr['q'].shape[-1],width=args.width).to(device)
    active=torch.arange(tr['x'].shape[1])[None]<tr['n'][:,None]
    model.feature_scale.copy_((tr['x']-tr['template'])[active].std(0,unbiased=False).clamp_min(.015))
    model.q_scale.copy_(net.q_scale)
    def sampled():
        pool=buckets[rng.choice(len(buckets),p=weights)];return rng.choice(pool,args.batch,replace=len(pool)<args.batch)
    def make(d,ix):
        width=int(d['n'][ix].max());z=d['template'][ix,:width].to(device);x=d['x'][ix,:width].to(device);q=d['q'][ix].to(device)
        mask=torch.arange(width,device=device)[None]<d['n'][ix].to(device)[:,None]
        lab=d['labels'][ix,:width].to(device);adj=d['adj'][ix,:width,:width].to(device)
        return z,x,q,mask,lab,adj
    @torch.no_grad()
    def measure():
        model.eval();rows=[]
        for start in range(0,len(dv['n']),64):
            z,x,q,m,l,a=make(dv,np.arange(start,min(start+64,len(dv['n']))));y=model.sample(z,q,m,steps=8,seed=912+start)
            # E[‖R‖²] may increase as diversity is restored; condition
            # error and actual realized graphs are separate endpoints.
            pred=f(y,m);t=f(z,m);rows.append([float(((pred-q)/qstd).square().mean()),float(((t-q)/qstd).square().mean()),
                    float((((y-z).square()*m[...,None]).sum((1,2))/(m.sum(1)*z.shape[-1])).mean())])
        return dict(zip(('sample_q_mse','template_q_mse','sample_displacement_mse'),map(float,np.mean(rows,0))))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0002)
    start=time.perf_counter();hist=[]
    for step in range(args.steps):
        model.train();z,x,q,m,l,a=make(tr,sampled());r1=(x-z)/model.feature_scale
        r0=torch.randn_like(r1);t=torch.rand(len(z),device=device);rt=(1-t[:,None,None])*r0+t[:,None,None]*r1
        v=model(rt,t,z,q,m);target=r1-r0
        loss=((v-target).square()*m[...,None]).sum()/(m.sum()*z.shape[-1])
        if args.reverse_weight:
            end=z+(rt+(1-t[:,None,None])*v)*model.feature_scale
            loss=loss+args.reverse_weight*((f(end,m)-q)/qstd).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sched.step()
        if (step+1)%400==0 or step+1==args.steps:
            stat=measure();hist.append(dict(step=step+1,loss=float(loss.detach()),**stat))
            torch.save(dict(config=model.config,state={k:v.detach().cpu() for k,v in model.state_dict().items()},step=step+1),out/'flow.pt')
            print(step+1,stat,'seconds',round(time.perf_counter()-start,1),flush=True)
    # Adapt the typed head to actual flow draws on training q; align each
    # stochastic proposal against the real graph only during training.
    model.eval().requires_grad_(False);head=head.to(device).train().requires_grad_(True)
    prop=[]
    with torch.no_grad():
        for i in range(0,len(tr['n']),64):
            z,x,q,m,l,a=make(tr,np.arange(i,min(i+64,len(tr['n']))));y=model.sample(z,q,m,steps=8,seed=args.seed+i)
            full=torch.zeros((len(y),tr['x'].shape[1],y.shape[-1]));full[:,:y.shape[1]]=y.cpu();prop.append(full)
    proposals=torch.cat(prop);opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.001)
    for step in range(args.adapt_steps):
        ix=sampled();z,x,q,m,l,a=make(tr,ix);y=proposals[ix,:z.shape[1]].to(device)
        # align flow vectors to the pre-aligned actual target again, allowing
        # arbitrary stochastic permutations of same-category nodes.
        xx,ll,aa=align(y,x,l,a,torch.zeros_like(l),m.sum(1),type_cost=0.)
        mix=torch.rand((len(y),1,1),device=device);input=xx+(y-xx)*torch.where(mix<.75,1.,0.)
        loss=typed_loss(head,input,q/net.q_scale.to(device),m,ll,aa)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step()
        if (step+1)%400==0 or step+1==args.adapt_steps:
            torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},out/'flow_adapted_head.pt')
            print('head',step+1,float(loss.detach()),flush=True)
    (out/'summary.json').write_text(json.dumps(dict(history=hist,seconds=time.perf_counter()-start,training_rows=len(tr['n']),reverse_weight=args.reverse_weight),indent=2))
    print('DONE',flush=True)

def load_flow(path):
    ck=torch.load(path,map_location='cpu',weights_only=True);m=ConditionalNodeSetFlow(**ck['config']);m.load_state_dict(ck['state']);return m.eval().requires_grad_(False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',default='aux_0.005');p.add_argument('--head-variant',default='generic_head_aux_adapted');p.add_argument('--steps',type=int,default=2400);p.add_argument('--adapt-steps',type=int,default=1000);p.add_argument('--reverse-weight',type=float,default=.05);p.add_argument('--width',type=int,default=96);p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=3);p.add_argument('--seed',type=int,default=611);p.add_argument('--device',default='cpu');train(p.parse_args())
