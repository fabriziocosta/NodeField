"""A graph-aware permutation target for learning realizable node sets.

Ordinary Hungarian matching uses node-vector distance (and inferred slot
type). Ambiguous node correspondences can make the supervised edge loss
noisy. Starting from that assignment, linearize the graph matching cost
against each current correspondence and repeat Hungarian assignment twice.
Accept a correspondence only if the combined node + predicted graph cost
improves. This uses the true graph at training time, never at generation.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,fitted_inputs,graph_balanced_mse
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss

def structure_assignment_one(pred,true,labels,adj,slot,atom_prob,degree,edge,weight=.20,iterations=2):
    n=len(pred);d=pred.shape[1];floor=1e-7
    feat=np.maximum(0.,(np.sum(pred*pred,1)[:,None]+np.sum(true*true,1)[None,:]-2*pred@true.T)/d)
    base=feat+.1*(slot[:,None]!=labels[None,:])
    _,perm=linear_sum_assignment(base)
    # Atom and predicted degree semantics; topology terms use independent
    # edge-existence and bond-order likelihoods, as in the typed loss.
    lab_cost=-np.log(np.maximum(atom_prob[:,labels],floor))
    true_degree=(adj>0).sum(1)
    deg_cost=(degree[:,None]-true_degree[None,:])**2*.25
    prob=np.clip(edge, floor,1.)
    p_exist=np.clip(1-prob[...,0],floor,1.-floor)
    logabs=-np.log(1-p_exist);logpres=-np.log(p_exist)
    bondlog=-np.log(np.clip(prob[...,1:]/p_exist[...,None],floor,1.))
    nn=max(1,n*(n-1));ne=max(1,int((adj>0).sum()))
    off=~np.eye(n,dtype=bool);ii=np.arange(n)
    def obj(p):
        a=adj[np.ix_(p,p)];bonded=(a>0)&off
        edgecost=np.where(a>0,logpres,logabs)[off].mean()
        bt=bondlog[ii[:,None],ii[None,:],np.maximum(a-1,0)]
        return float(base[ii,p].mean()+weight*(lab_cost[ii,p].mean()+deg_cost[ii,p].mean()+
                     edgecost+bt[bonded].sum()/ne))
    val=obj(perm);initial=val
    for _ in range(iterations):
        # Candidate row j corresponds to a true node. For each current slot k
        # the candidate true edge is adj[j, permutation[k]].
        a=adj[:,perm]
        exist_cost=np.where(a[None,:,:]>0,logpres[:,None,:],logabs[:,None,:])
        b=bondlog[:,None,:,:]
        bt=np.take_along_axis(np.broadcast_to(b,(n,n,n,3)),np.maximum(a-1,0)[None,:,:,None],axis=-1).squeeze(-1)
        keep=off[:,None,:]
        pair=((exist_cost*keep).sum(2)/max(1,n-1)+
              (bt*keep*(a[None,:,:]>0)).sum(2)*n/ne)
        cost=base+weight*(lab_cost+deg_cost+pair)
        _,p=linear_sum_assignment(cost)
        v=obj(p)
        if v<val-1e-9:perm,val=p,v
        else:break
    return perm,initial,val

def align_structurally(decoder,z,qs,mask,b,std,bias,weight):
    with torch.no_grad():
        ap,deg,ed=decoder.predict(z*std+bias,qs,mask)
    ps=z.detach().cpu().numpy();xs=b['x'].detach().cpu().numpy();labels=b['labels'].detach().cpu().numpy()
    adj=b['adj'].detach().cpu().numpy();slots=b['slots'].detach().cpu().numpy();sizes=b['n'].detach().cpu().numpy()
    ap,deg,ed=(x.detach().cpu().numpy() for x in (ap,deg,ed))
    orders=np.tile(np.arange(z.shape[1]),(len(z),1));improvement=[]
    for i,n in enumerate(sizes):
        perm,a,c=structure_assignment_one(ps[i,:n],xs[i,:n],labels[i,:n],adj[i,:n,:n],
                        slots[i,:n],ap[i,:n],deg[i,:n],ed[i,:n,:n],weight)
        orders[i,:n]=perm;improvement.append(a-c)
    order=torch.as_tensor(orders,device=z.device)
    x=b['x'].gather(1,order[...,None].expand(-1,-1,z.shape[-1]))
    l=b['labels'].gather(1,order)
    a=b['adj'].gather(1,order[...,None].expand(-1,-1,b['adj'].shape[-1]))
    a=a.gather(2,order[:,None,:].expand(-1,a.shape[1],-1))
    return x,l,a,float(np.mean(improvement))

def run(source,scalers,training,model_dir,steps,batch_size,device_name):
    source,model_dir,training=map(Path,(source,model_dir,training));device=torch.device(device_name)
    torch.set_num_threads(2);torch.manual_seed(916)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    decoder,xs,ys,std,bias=load_frozen(source,scalers,ev,device)
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,head).items()};del d
    order=np.random.default_rng(914).permutation(len(data['q']));dev=order[:1000];train=order[1000:]
    ck=torch.load(model_dir/'joint_set_base.pt',map_location='cpu',weights_only=True)
    model=ConditionalJointSet(**ck['config']).to(device);model.load_state_dict(ck['state'],strict=True)
    weight=.20
    def batch(ix):return {k:v[ix].to(device) for k,v in data.items()}
    def loss(b,structural=True):
        z,mask=model(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
        if structural:x,l,a,gain=align_structurally(decoder,z,b['q'],mask,b,std,bias,weight)
        else:
            from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import assignment
            x,l,a=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n']);gain=0.
        node=graph_balanced_mse(z,x,mask);graph=typed_loss(decoder,z*std+bias,b['q'],mask,l,a)
        return node+weight*graph,node,graph,gain
    @torch.no_grad()
    def measure(ix):
        # Evaluate *using ordinary matching* so development results remain
        # comparable to other generators; no structural oracle advantage.
        model.eval();stats=[]
        for i in range(0,len(ix),batch_size):
            _,a,b,_=loss(batch(ix[i:i+batch_size]),False);stats.append([float(a.cpu()),float(b.cpu())])
        a,b=np.mean(stats,0);return dict(node_rmse=float(np.sqrt(a)),decoder_loss=float(b))
    print('Initial matched development',measure(dev[:256]),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    rng=np.random.default_rng(916);history=[];now=time.perf_counter();model.train()
    for step in range(steps):
        b=batch(rng.choice(train,batch_size,replace=False));opt.zero_grad(set_to_none=True)
        L,a,g,improve=loss(b);L.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sched.step()
        history.append([float(a.detach().cpu()),float(g.detach().cpu()),improve])
        if (step+1)%200==0 or step+1==steps:
            stat=measure(dev[:256]);stat.update(step=step+1,train=np.mean(history[-100:],0).tolist())
            print('Structural matching',stat,f'{time.perf_counter()-now:.1f}s',flush=True);model.train()
            torch.save(dict(config=model.config,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                      training_signature=sig,dev=stat,step=step+1,weight=weight),model_dir/'joint_set_structural.pt')
    result=measure(dev);result.update(steps=steps,mean_assignment_gain=float(np.mean(np.array(history)[:,2])))
    (model_dir/'structural-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    np.save(model_dir/'joint_set_structural-history.npy',np.array(history));print('COMPLETE',result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','scalers','training','model-dir'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--device',default='mps')
    a=p.parse_args();run(a.source,a.scalers,a.training,a.model_dir,a.steps,a.batch_size,a.device)
