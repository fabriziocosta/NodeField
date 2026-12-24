"""Generic learned slot populations + joint generation and adapted decoding.

Slot categories come from the fitted, domain-independent inventory model.
Every training graph is aligned using its actual observed node categories;
inference uses predicted group counts from q only. No structural checker,
semantic motif labels or domain-specific topology templates are used.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from joblib import load
from conditional_node_field_graph_generator.inventory_joint_set import InventoryConditionalJointSet
from conditional_node_field_graph_generator.joint_set import graph_balanced_mse,slot_labels
from conditional_node_field_graph_generator.typed_graph_head import typed_loss
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_data,batch,make_head
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators,mean_node_map

def align_groups(z,x,labels,adj,slots,n,label_group,group_penalty=.08):
    p=z.detach().cpu().numpy();truth=x.detach().cpu().numpy();labs=labels.detach().cpu().numpy();s=slots.detach().cpu().numpy();sizes=n.cpu().numpy()
    orders=np.tile(np.arange(p.shape[1]),(len(p),1))
    for i,k in enumerate(sizes):
        a,b=p[i,:k],truth[i,:k]
        distance=np.maximum((np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T)/a.shape[-1],0.)
        distance+=group_penalty*(s[i,:k,None]!=label_group[labs[i,None,:k]])
        row,col=linear_sum_assignment(distance);orders[i,row]=col
    order=torch.as_tensor(orders,device=z.device,dtype=torch.long)
    return (x.gather(1,order[...,None].expand(-1,-1,x.shape[-1])),
            labels.gather(1,order),
            adj.gather(1,order[...,None].expand(-1,-1,adj.shape[-1])).gather(2,order[:,None,:].expand(-1,adj.shape[1],-1)))

def prepare_data(path,inventory):
    d=load_data(path);q=d['q'].numpy();n=d['n'].numpy()
    unique,inv=np.unique(q,axis=0,return_inverse=True);count=np.stack([inventory.predict_groups(x,int(n[np.flatnonzero(inv==i)[0]])) for i,x in enumerate(unique)])
    d['counts']=torch.as_tensor(count[inv],dtype=torch.float32)
    d['slots']=torch.as_tensor(slot_labels(count[inv],d['x'].shape[1]),dtype=torch.long)
    return d

def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads);device=torch.device(args.device);data=args.data;out=args.out;out.mkdir(parents=True,exist_ok=True)
    inv=load(data/'learned_inventory.pkl')
    if not inv.stable_groups:raise ValueError('Training evidence does not support stable learned slot populations')
    tr=prepare_data(data/'training.npz',inv);dev=prepare_data(data/'classdev.npz',inv)
    ns=tr['n'].numpy();buckets=[np.flatnonzero(ns==n) for n in np.unique(ns)];weights=np.asarray([len(x) for x in buckets],float)/len(ns)
    rng=np.random.default_rng(args.seed)
    def sample():
        pool=buckets[rng.choice(len(buckets),p=weights)];return rng.choice(pool,args.batch,replace=len(pool)<args.batch)
    q_scale=tr['q'].amax(0).clamp_min(1).tolist()
    net=InventoryConditionalJointSet(tr['x'].shape[1],q_scale,node_dim=tr['x'].shape[-1],n_types=len(inv.groups)).to(device)
    head_config=json.loads((args.clean_model_dir/'config.json').read_text())['head']
    original_head=torch.load(args.clean_model_dir/'generic_head.pt',map_location='cpu',weights_only=True)
    head=make_head(**head_config).to(device);head.load_state_dict(original_head);head.eval().requires_grad_(False)
    node_models=load_node_estimators(sorted((data/'node_set_condition').glob('estimator_*.pt')))
    for m in node_models:m.to(device)
    f=mean_node_map(node_models);std=node_models[0].q_std
    cfg=dict(model=net.config,model_type='learned_inventory_joint_set',head=head_config,
             group_labels=inv.groups,train_size=len(ns),condition_classes=len(np.unique(tr['q'].numpy(),axis=0)))
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    def alignment(z,b):return align_groups(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'],inv.label_group)
    @torch.no_grad()
    def measure():
        net.eval();head.eval();r=[]
        for i in range(0,len(dev['n']),args.batch):
            b=batch(dev,np.arange(i,min(i+args.batch,len(dev['n']))),device)
            z,m,_=net(b['q'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=alignment(z,b)
            r.append((float(graph_balanced_mse(z,x,m)),float(((f(z,m)-b['q'])/std).square().mean()),float(typed_loss(head,z,b['q']/net.q_scale,m,l,a))))
        return dict(zip(('node_mse','reverse_mse','typed_loss'),map(float,np.mean(r,0))))
    def checkpoint(name,step,metrics):
        torch.save(dict(model_type='learned_inventory_joint_set',config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},step=step,dev=metrics),out/f'{name}.pt')
    def fit(name,steps,weight,lr,seed):
        nonlocal rng
        rng=np.random.default_rng(seed);torch.manual_seed(seed);net.train()
        opt=torch.optim.AdamW(net.parameters(),lr=lr);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.2*lr);start=time.perf_counter()
        for step in range(steps):
            b=batch(tr,sample(),device);z,m,_=net(b['q'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=alignment(z,b)
            match=graph_balanced_mse(z,x,m);loss=match+weight*((f(z,m)-b['q'])/std).square().mean() if weight else match
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sched.step()
            if (step+1)%400==0 or step==steps-1:
                stat=measure();checkpoint(name,step+1,stat);print(name,step+1,stat,'elapsed',round(time.perf_counter()-start,1),flush=True);net.train()
        return stat
    summary={'initial':measure()}
    summary['base']=fit('joint_base',args.base_steps,0.,.001,args.seed)
    base={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    for name,w in [('joint_matched',0.),('joint_reverse',.005)]:
        net.load_state_dict(base);head.load_state_dict(original_head);head.eval().requires_grad_(False)
        summary[name]=fit(name,args.extra_steps,w,.0006,args.seed+1)
    torch.save(original_head,out/'generic_head.pt')
    for name,head_name in [('joint_matched','generic_head_matched_adapted'),('joint_reverse','generic_head_reverse_adapted')]:
        net.load_state_dict(torch.load(out/f'{name}.pt',map_location=device,weights_only=True)['state']);net.train().requires_grad_(False)
        head.load_state_dict(original_head);head.train().requires_grad_(True);rng=np.random.default_rng(args.seed+2);torch.manual_seed(args.seed+2)
        opt=torch.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.001);start=time.perf_counter()
        for step in range(args.adapt_steps):
            b=batch(tr,sample(),device)
            with torch.no_grad():z,m,_=net(b['q'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=alignment(z,b)
            r=torch.rand((len(z),1,1),device=device);mix=torch.where(r<.65,1.,torch.where(r<.85,torch.rand_like(r),0.))
            loss=typed_loss(head,x+(z-x)*mix,b['q']/net.q_scale,m,l,a);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step()
            if (step+1)%400==0 or step==args.adapt_steps-1:
                stat=measure();torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},out/f'{head_name}.pt')
                print(head_name,step+1,stat,'elapsed',round(time.perf_counter()-start,1),flush=True);head.train();net.train()
        summary[head_name]=stat
    (out/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('DONE',summary,flush=True)

def load_models(model_dir,variant='joint_matched',device='cpu',head_variant='generic_head_matched_adapted'):
    model_dir=Path(model_dir);ck=torch.load(model_dir/f'{variant}.pt',map_location='cpu',weights_only=True)
    net=InventoryConditionalJointSet(**ck['config']).eval().to(device);net.load_state_dict(ck['state'])
    head=make_head(**json.loads((model_dir/'config.json').read_text())['head']).eval().to(device)
    head.load_state_dict(torch.load(model_dir/f'{head_variant}.pt',map_location=device,weights_only=True))
    return net,head

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--clean-model-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--base-steps',type=int,default=2500);p.add_argument('--extra-steps',type=int,default=1200);p.add_argument('--adapt-steps',type=int,default=2000);p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=3);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=211);train(p.parse_args())
