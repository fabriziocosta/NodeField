"""Conditional parallel node-set learning for the original cycle/path/star grammar.

The four structural parameters, not a hidden reference graph, condition the
model. N/E and motif populations are deterministic functions of those given
parameters, as in the original notebook. No graph NSPPK vector or additive sum target is supplied or constrained. A
general typed graph head learns node labels, degree,
edge existence and edge type; no chemical valence/atom rules are used.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from conditional_node_field_graph_generator.joint_set import ConditionalJointSet,graph_balanced_mse,slot_labels
from conditional_node_field_graph_generator.typed_graph_head import TypedGraphHead,typed_loss
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition


class GenericConditionalJointSet(nn.Module):
    def __init__(self,capacity,q_scale,node_dim=32,width=128,layers=3,heads=4,dropout=.05,motif_slots=True):
        super().__init__();self.config=dict(capacity=int(capacity),q_scale=list(q_scale),node_dim=node_dim,width=width,layers=layers,heads=heads,dropout=dropout,motif_slots=motif_slots)
        self.capacity=int(capacity);self.node_dim=node_dim;self.motif_slots=motif_slots
        self.register_buffer('q_scale',torch.as_tensor(q_scale,dtype=torch.float32))
        # All coordinates are ordinary generated node features. The raw
        # four-parameter condition contains no graph-NSPPK sum information.
        self.set_model=ConditionalJointSet(q_dim=4,node_dim=node_dim,local_dim=None,capacity=capacity,width=width,layers=layers,heads=heads,dropout=dropout,n_types=3)
    def forward(self,q,n,e,counts,slots):
        qs=q/self.q_scale;goal=q.new_zeros((len(q),0))
        if not self.motif_slots:
            counts=torch.zeros_like(counts);counts[:,0]=n;slots=torch.zeros_like(slots)
        z,mask=self.set_model(qs,goal,n,e,counts,slots)
        return z,mask,goal


def make_head(node_dim=32,hidden=64,layers=2):return TypedGraphHead(node_dim,4,hidden_dim=hidden,layers=layers,heads=4,max_degree=8,n_labels=9)


def align(pred,x,labels,adj,slots,n,type_cost=.08):
    """Exact Hungarian alignment with a soft penalty for wrong motif group."""
    p=pred.detach().cpu().numpy();truth=x.detach().cpu().numpy();labs=labels.detach().cpu().numpy();s=slots.detach().cpu().numpy();sizes=n.detach().cpu().numpy()
    orders=np.tile(np.arange(p.shape[1]),(len(p),1))
    for i,k in enumerate(sizes):
        a,b=p[i,:k],truth[i,:k];distance=(np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T)/a.shape[1]
        distance=np.maximum(distance,0.)+type_cost*(s[i,:k,None]!=(labs[i,None,:k]//3))
        row,col=linear_sum_assignment(distance);orders[i,row]=col
    order=torch.as_tensor(orders,device=x.device,dtype=torch.long)
    xx=x.gather(1,order[...,None].expand(-1,-1,x.shape[-1]));yy=labels.gather(1,order)
    aa=adj.gather(1,order[...,None].expand(-1,-1,adj.shape[-1])).gather(2,order[:,None,:].expand(-1,adj.shape[1],-1))
    return xx,yy,aa


def load_data(path):
    with np.load(path) as d:
        out=dict(q=torch.as_tensor(d['q'],dtype=torch.float32),n=torch.as_tensor(d['n'],dtype=torch.long),e=torch.as_tensor(d['e'],dtype=torch.float32),
            counts=torch.as_tensor(d['counts'],dtype=torch.float32),slots=torch.as_tensor(d['slots'],dtype=torch.long),x=torch.as_tensor(d['x'],dtype=torch.float32),
            labels=torch.as_tensor(d['labels'],dtype=torch.long),adj=torch.as_tensor(d['edge_types'] if 'edge_types' in d.files else d['adj'],dtype=torch.long))
    return out


def batch(data,indices,device):
    width=int(data['n'][indices].max());r={}
    for k,v in data.items():
        x=v[indices,:width,:width] if k=='adj' else v[indices,:width] if k in ('x','labels','slots') else v[indices]
        r[k]=x.to(device)
    return r


def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads);device=torch.device(args.device);root=args.data;out=args.output;out.mkdir(parents=True,exist_ok=True)
    data=load_data(root/'training.npz');dev=load_data(root/'dev.npz');n=data['n'].numpy();capacity=data['x'].shape[1];q_scale=data['q'].amax(0).clamp_min(1).tolist()
    node_dim=data['x'].shape[-1]
    net=GenericConditionalJointSet(capacity,q_scale,node_dim=node_dim,width=args.width,layers=args.layers,motif_slots=not args.whole_set).to(device);head=make_head(node_dim=node_dim,hidden=args.head_hidden).to(device)
    config=dict(model=net.config,head=dict(node_dim=node_dim,hidden=args.head_hidden,layers=2),train_size=len(n),condition_classes=int(len(np.unique(data['q'].numpy(),axis=0))),projection='none; raw four structural parameters only',device=args.device)
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    buckets=[np.flatnonzero(n==v) for v in np.unique(n)];weights=np.asarray([len(b) for b in buckets],float)/len(n)
    rng=np.random.default_rng(args.seed)
    def sample():
        pool=buckets[rng.choice(len(buckets),p=weights)];return rng.choice(pool,args.batch,replace=len(pool)<args.batch)
    def save_model(model,name,step,stat):
        torch.save(dict(config=model.config,state={k:v.detach().cpu() for k,v in model.state_dict().items()},step=step,dev=stat),out/f'{name}.pt')
    @torch.no_grad()
    def measure_head(dataset):
        head.eval();loss=[]
        for i in range(0,len(dataset['n']),args.batch):
            b=batch(dataset,np.arange(i,min(i+args.batch,len(dataset['n']))),device);m=torch.arange(b['x'].shape[1],device=device)[None]<b['n'][:,None]
            loss.append(float(typed_loss(head,b['x'],b['q']/net.q_scale,m,b['labels'],b['adj']).cpu()))
        return float(np.mean(loss))
    if args.resume_head and (out/'generic_head.pt').exists():head.load_state_dict(torch.load(out/'generic_head.pt',map_location=device,weights_only=True));print('Reused trained generic head',flush=True)
    else:
        opt=torch.optim.AdamW(head.parameters(),lr=.0015);t=time.perf_counter();print('Generic head initial dev',measure_head(dev),flush=True);head.train()
        for step in range(args.head_steps):
            b=batch(data,sample(),device);m=torch.arange(b['x'].shape[1],device=device)[None]<b['n'][:,None]
            loss=typed_loss(head,b['x'],b['q']/net.q_scale,m,b['labels'],b['adj']);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step()
            if (step+1)%200==0 or step==args.head_steps-1:
                print('Generic head',step+1,'loss',float(loss.detach().cpu()),'dev',measure_head(dev),'elapsed',round(time.perf_counter()-t,1),flush=True);head.train()
                torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},out/'generic_head.pt')
    head.eval().requires_grad_(False)
    def losses(model,b,weight):
        z,m,goal=model(b['q'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=align(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'],type_cost=.08 if model.motif_slots else 0.)
        node=graph_balanced_mse(z,x,m);true_sum=(x*m[...,None]).sum(1);pred_sum=(z*m[...,None]).sum(1);sum_loss=((pred_sum-true_sum)/b['n'][:,None]).square().mean()
        graph=typed_loss(head,z,b['q']/model.q_scale,m,l,a) if weight else node.new_zeros(())
        return node+weight*graph,node,sum_loss,graph
    @torch.no_grad()
    def measure(model,dataset):
        model.eval();rows=[]
        for i in range(0,len(dataset['n']),args.batch):
            b=batch(dataset,np.arange(i,min(len(dataset['n']),i+args.batch)),device);_,n,s,g=losses(model,b,1.)
            rows.append([float(v.cpu()) for v in (n,s,g)])
        n,s,g=np.mean(rows,axis=0);return dict(node_mse=float(n),node_rmse=float(np.sqrt(n)),mean_sum_mse=float(s),graph_loss=float(g))
    def fit(model,name,steps,weight,learning_rate):
        opt=torch.optim.AdamW(model.parameters(),lr=learning_rate);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=learning_rate*.2);model.train();t=time.perf_counter();hist=[]
        for step in range(steps):
            b=batch(data,sample(),device);loss,nl,sl,gl=losses(model,b,weight);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();scheduler.step();hist.append([float(v.detach().cpu()) for v in (loss,nl,sl,gl)])
            if (step+1)%200==0 or step==steps-1:
                stat=measure(model,dev);save_model(model,name,step+1,stat);print(name,step+1,stat,'elapsed',round(time.perf_counter()-t,1),flush=True);model.train()
        np.save(out/f'{name}_history.npy',np.asarray(hist));return measure(model,dev)
    initial=measure(net,dev);print('Initial generator',initial,flush=True)
    base=fit(net,'joint_base',args.base_steps,0.,.001);state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    final={}
    # Arms start at the identical learned base and take equal steps.
    for name,w in [('joint_matched',0.),('joint_realizable',args.realization_weight)]:
        net.load_state_dict(state);rng=np.random.default_rng(args.seed+1);torch.manual_seed(args.seed+1);final[name]=fit(net,name,args.extra_steps,w,.0006)
    heldout=load_data(root/'heldout.npz');seen=load_data(root/'seen.npz');evaluation={}
    for name in ('joint_matched','joint_realizable'):
        net.load_state_dict(torch.load(out/f'{name}.pt',map_location=device,weights_only=True)['state']);evaluation[name]=dict(seen=measure(net,seen),heldout=measure(net,heldout))
    report=dict(initial=initial,base=base,dev=final,evaluation=evaluation,head_dev=measure_head(dev),base_steps=args.base_steps,extra_steps=args.extra_steps,realization_weight=args.realization_weight,head_steps=args.head_steps)
    (out/'training_summary.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE artificial joint',report,flush=True)


def load_models(model_dir,variant='joint_realizable',device='cpu',head_variant='generic_head'):
    model_dir=Path(model_dir);cfg=json.loads((model_dir/'config.json').read_text());d=torch.device(device)
    ck=torch.load(model_dir/f'{variant}.pt',map_location='cpu',weights_only=True);net=GenericConditionalJointSet(**ck['config']).to(d).eval();net.load_state_dict(ck['state'])
    head=make_head(**cfg['head']).to(d).eval();head.load_state_dict(torch.load(model_dir/f'{head_variant}.pt',map_location='cpu',weights_only=True))
    return net,head


@torch.no_grad()
def predict_conditions(net,head,raw_q,device='cpu',draw_seed=None):
    """Only the given explicit parameter vectors are used for generation."""
    q=np.atleast_2d(np.asarray(raw_q,dtype=np.float32));conditions=[ArtificialCondition.from_vector(row) for row in q]
    ns=np.asarray([c.node_count for c in conditions]);es=np.asarray([c.edge_count for c in conditions]);counts=np.asarray([c.component_counts for c in conditions]);out=[None]*len(q)
    if ns.max()>net.capacity:raise ValueError('Condition outside learned slot capacity')
    d=torch.device(device);net.eval();head.eval()
    if draw_seed is not None:torch.manual_seed(draw_seed);net.train()
    for n in np.unique(ns):
        ix=np.flatnonzero(ns==n);qt=torch.as_tensor(q[ix],device=d);nt=torch.as_tensor(ns[ix],device=d,dtype=torch.long);et=torch.as_tensor(es[ix],device=d,dtype=torch.float32);ct=torch.as_tensor(counts[ix],device=d,dtype=torch.float32);st=torch.as_tensor(slot_labels(counts[ix],int(n)),device=d)
        z,m,goal=net(qt,nt,et,ct,st);a,degree,p=head.predict(z,qt/net.q_scale,m)
        for j,k in enumerate(ix):out[k]=dict(z=z[j,:n].cpu().numpy(),atom_prob=a[j,:n].cpu().numpy(),degree=degree[j,:n].cpu().numpy(),prob=p[j,:n,:n].cpu().numpy(),n=int(n),e=int(es[k]),counts=counts[k].copy(),goal=goal[j].cpu().numpy(),q=q[k].copy())
    net.eval();return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--output',type=Path,default=Path('.artifacts/artificial_joint_set/wide/models'));p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=3);p.add_argument('--seed',type=int,default=211);p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=96);p.add_argument('--layers',type=int,default=3);p.add_argument('--head-hidden',type=int,default=64);p.add_argument('--head-steps',type=int,default=800);p.add_argument('--base-steps',type=int,default=1000);p.add_argument('--extra-steps',type=int,default=800);p.add_argument('--realization-weight',type=float,default=.035);p.add_argument('--resume-head',action='store_true');p.add_argument('--whole-set',action='store_true',help='No q-derived motif tags/counts in generator or motif penalty in matching.');train(p.parse_args())
