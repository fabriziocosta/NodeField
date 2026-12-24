"""Learn the exact *raw* NSPPK additive decomposition as a set allocation.

For each raw feature f and active node i, predict nonnegative shares
p_if with a softmax over nodes. The generated raw rooted feature value is
r_if = q_f p_if, hence sum_i r_if = q_f exactly for every feature, including
zero bins. The shared root SVD maps these nonnegative allocations to the
previous 64-dimensional representation; a separate head predicts local
node vectors. Fractional root counts are not assumed realizable: learn
their actual train-only distributions and measure decoded graphs separately.
"""
from __future__ import annotations
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import load_npz
from scipy.optimize import linear_sum_assignment
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,fitted_inputs,graph_balanced_mse,project_root_sum
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss

class RawAllocationSet(ConditionalJointSet):
    def __init__(self,root_projection,root_mean,root_scale,q_scale,**kwargs):
        super().__init__(**kwargs)
        self.register_buffer('root_projection',torch.as_tensor(root_projection,dtype=torch.float32))
        self.register_buffer('root_mean',torch.as_tensor(root_mean,dtype=torch.float32))
        self.register_buffer('root_scale',torch.as_tensor(root_scale,dtype=torch.float32))
        self.register_buffer('q_scale',torch.as_tensor(q_scale,dtype=torch.float32))
        width=self.config['width'];qdim=self.config['q_dim']
        self.allocation=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,qdim))
    def allocate(self,q,goal,n,e,counts,slots,raw_q=None):
        active_width=slots.shape[1]
        if active_width>self.capacity:raise ValueError("Slots exceed model capacity.")
        n_float=n.to(q.dtype);mask=torch.arange(active_width,device=q.device)[None]<n[:,None]
        c=torch.cat((q,goal/n_float[:,None],counts/n_float[:,None],
                     n_float[:,None]/self.capacity,e[:,None]/(2*self.capacity)),dim=-1)
        h=self.context_norm(self.slot[None,:active_width]+self.atom(slots)+self.condition(c)[:,None])
        h=self.self_attention(h,src_key_padding_mask=~mask)
        local=self.output(h)[...,:self.local_dim]
        logits=self.allocation(h).masked_fill(~mask[...,None],-1e4)
        logshare=F.log_softmax(logits,dim=1)
        share=logshare.exp()*mask[...,None]
        v=q*self.q_scale if raw_q is None else raw_q
        # Feature 0 counts the nodes; distribute it uniformly (one per node
        # on realizable molecular conditions). All other allocations learned.
        r0=(v[:,0,None,None]/n_float[:,None,None])*mask[...,None]
        root=torch.cat((r0,share[...,1:]*v[:,None,1:]),dim=-1)
        zroot=(root@self.root_projection-self.root_mean)/self.root_scale
        z=torch.cat((local,zroot),dim=-1)
        z=project_root_sum(z,mask,goal,self.local_dim)
        return z,mask,root,logshare
    def forward(self,q,goal,n,e,counts,slots):
        z,mask,_,_=self.allocate(q,goal,n,e,counts,slots)
        return z,mask

def match_with_raw(z,x,raw,labels,adj,slots,n,type_cost=.10):
    pred=z.detach().cpu().numpy();xt=x.detach().cpu().numpy()
    labs=labels.detach().cpu().numpy();s=slots.detach().cpu().numpy();sizes=n.detach().cpu().numpy()
    perm=np.tile(np.arange(z.shape[1]),(len(z),1))
    for i,k in enumerate(sizes):
        a,b=pred[i,:k],xt[i,:k]
        d=np.maximum(0.,(np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T)/a.shape[1])
        ri,ci=linear_sum_assignment(d+type_cost*(s[i,:k,None]!=labs[i,None,:k]));perm[i,ri]=ci
    p=torch.as_tensor(perm,device=z.device);xx=x.gather(1,p[...,None].expand(-1,-1,x.shape[-1]))
    rr=raw.gather(1,p[...,None].expand(-1,-1,raw.shape[-1]));ll=labels.gather(1,p)
    aa=adj.gather(1,p[...,None].expand(-1,-1,adj.shape[-1]));aa=aa.gather(2,p[:,None,:].expand(-1,aa.shape[1],-1))
    return xx,rr,ll,aa

def allocation_loss(logshare,actual,q):
    """Balanced feature allocation KL; ignores absent and deterministic count bin."""
    weights=torch.sqrt(q[:,1:].clamp_min(0.))
    target=actual[...,1:]/q[:,None,1:].clamp_min(1.)
    # Compare distributions per raw feature conditional on q, not its magnitude.
    ce=-(target*logshare[...,1:]).sum(1)
    entropy=-(target*target.clamp_min(1e-10).log()).sum(1)
    return (((ce-entropy)*weights).sum(1)/weights.sum(1).clamp_min(1.)).mean()

def train(source,scalers,training,root_data,model_dir,out,base_steps,extra_steps,batch_size,device_name,seed):
    source,training,root_data,model_dir,out=map(Path,(source,training,root_data,model_dir,out))
    out.mkdir(parents=True,exist_ok=True)
    # Optional local experiment budget, explicitly recorded in the summary.
    # This lets a timed study keep equal branch lengths while shortening both.
    if (out/'step-budget.json').exists():
        budget=json.loads((out/'step-budget.json').read_text())
        base_steps=int(budget.get('base_steps',base_steps));extra_steps=int(budget.get('extra_steps',extra_steps))
        print(f'Explicit local step budget: {base_steps} shared + {extra_steps} per matched arm',flush=True)
    device=torch.device(device_name);torch.set_num_threads(2);torch.manual_seed(seed)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    assert (root_data/'training-signature.txt').read_text().strip()==sig
    shutil.copy2(model_dir/'inventory-head.pkl',out/'inventory-head.pkl')
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    decoder,xs,ys,std,bias=load_frozen(source,scalers,ev,device)
    data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,inv).items()}
    data['raw_q']=torch.as_tensor(d['q']);raw=load_npz(root_data/'raw-roots.npz').tocsr();del d
    assert raw.shape==(len(data['q'])*20,data['q'].shape[1])
    old=torch.load(model_dir/'joint_set_matched.pt',map_location='cpu',weights_only=True)
    qmax=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));qmax=np.where(qmax>0,qmax,1.)
    nl=ev.raw.node_kernel.local_svd.components_.shape[0]
    net=RawAllocationSet(ev.raw.node_kernel.root_svd.components_.T,ev.node_scaler.mean_[nl:],ev.node_scaler.scale_[nl:],
                         qmax,**old['config']).to(device)
    missing,unexpected=net.load_state_dict(old['state'],strict=False)
    assert not unexpected and all(k.startswith(('allocation','root_','q_scale')) for k in missing)
    order=np.random.default_rng(914).permutation(len(data['q']));dev=order[:1000];train=order[1000:]
    def batch(ix):
        b={k:v[ix].to(device) for k,v in data.items()}
        row=(ix[:,None]*20+np.arange(20)[None,:]).reshape(-1)
        b['root']=torch.as_tensor(raw[row].toarray().reshape(len(ix),20,-1),dtype=torch.float32,device=device)
        return b
    def loss(b,weight):
        q=b['raw_q'];z,m,root,logshare=net.allocate(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'],q)
        x,r,l,a=match_with_raw(z,b['x'],b['root'],b['labels'],b['adj'],b['slots'],b['n'])
        mse=graph_balanced_mse(z,x,m);kl=allocation_loss(logshare,r,q)
        graph=typed_loss(decoder,z*std+bias,b['q'],m,l,a) if weight else mse.new_zeros(())
        exact=((root.sum(1)-q).square().sum(1)/q.square().sum(1).clamp_min(1.)).mean().sqrt()
        return mse+.45*kl+weight*graph,mse,kl,graph,exact
    @torch.no_grad()
    def measure(ix):
        net.eval();ls=[]
        for k in range(0,len(ix),batch_size):
            _,m,kl,g,e=loss(batch(ix[k:k+batch_size]),1.);ls.append([float(x.cpu()) for x in (m,kl,g,e)])
        m,kl,g,e=np.mean(ls,0);return dict(node_rmse=float(np.sqrt(m)),raw_allocation_kl=float(kl),decoder_loss=float(g),raw_sum_relative_l2=float(e))
    before=measure(dev[:256]);print('Initial raw allocation',before,flush=True)
    def fit(name,steps,w,lr,s):
        rng=np.random.default_rng(s);torch.manual_seed(s);opt=torch.optim.AdamW(net.parameters(),lr=lr)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.2);now=time.perf_counter();net.train();history=[]
        for i in range(steps):
            b=batch(rng.choice(train,batch_size,replace=False));opt.zero_grad(set_to_none=True)
            L,m,kl,g,e=loss(b,w);L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sched.step()
            history.append([float(x.detach().cpu()) for x in (m,kl,g,e)])
            if (i+1)%200==0 or i+1==steps:
                stat=measure(dev[:256]);stat.update(step=i+1,train=np.mean(history[-100:],0).tolist())
                print(name,stat,f'{time.perf_counter()-now:.1f}s',flush=True);net.train()
                torch.save(dict(kind='raw_allocation',config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                     training_signature=sig,dev=stat,step=i+1),out/f'{name}.pt')
        np.save(out/f'{name}-history.npy',np.array(history));return measure(dev)
    b=fit('raw_allocation_base',base_steps,0.,.0006,seed+1)
    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state);m=fit('raw_allocation_matched',extra_steps,0.,.0003,seed+2)
    net.load_state_dict(state);r=fit('raw_allocation_realizable',extra_steps,.2,.0003,seed+2)
    result=dict(train_size=len(data['q']),base_steps=base_steps,extra_steps=extra_steps,initial=before,base=b,matched=m,realizable=r)
    (out/'raw-allocation-summary.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE raw allocation training',result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','scalers','training','root-data','model-dir','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--base-steps',type=int,default=2000);p.add_argument('--extra-steps',type=int,default=1500)
    p.add_argument('--batch-size',type=int,default=48);p.add_argument('--device',default='mps');p.add_argument('--seed',type=int,default=1701)
    a=p.parse_args();train(a.source,a.scalers,a.training,a.root_data,a.model_dir,a.out,a.base_steps,a.extra_steps,a.batch_size,a.device,a.seed)
