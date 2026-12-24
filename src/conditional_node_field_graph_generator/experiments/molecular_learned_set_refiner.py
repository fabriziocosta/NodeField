"""Permutation-equivariant learned correction of actual conditional proposals.

Train directly on mistakes made by the sequential residual sampler and the
parallel joint-set generator, with a residual node-vector field conditioned
on the full raw NSPPK query. This preserves the user's sequential -> joint
generation architecture while targeting real proposal errors rather than
only Gaussian noise. Training includes noisy/interpolated proposals and
exact additive projection at every correction.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import (ConditionalJointSet,load_frozen,fitted_inputs,assignment,
                                                       graph_balanced_mse,project_root_sum)
from conditional_node_field_graph_generator.experiments.molecular_residual_proposal import ResidualMixtureProposal
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss

class JointResidualRefiner(nn.Module):
    def __init__(self,q_dim=2048,node_dim=96,local_dim=32,width=128,layers=3,heads=4,dropout=.05):
        super().__init__()
        self.config=dict(q_dim=q_dim,node_dim=node_dim,local_dim=local_dim,width=width,layers=layers,heads=heads,dropout=dropout)
        self.local_dim=local_dim
        self.condition=nn.Sequential(nn.Linear(q_dim+node_dim-local_dim+2,width*2),nn.LayerNorm(width*2),nn.GELU(),nn.Linear(width*2,width))
        self.node=nn.Sequential(nn.Linear(node_dim,width),nn.LayerNorm(width))
        ly=nn.TransformerEncoderLayer(width,heads,width*2,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
        self.field=nn.TransformerEncoder(ly,layers,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,node_dim))
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
    def forward(self,z,q,goal,n,e,mask,step=1.):
        c=torch.cat((q,goal/n[:,None],n[:,None]/20,e[:,None]/40),-1)
        u=self.field(self.node(z)+self.condition(c)[:,None],src_key_padding_mask=~mask)
        return project_root_sum(z+step*self.out(u),mask,goal,self.local_dim)

def prepare(source,scalers,model_dir,training,out,count,dev_count,device_name,seed):
    source,model_dir,training,out=map(Path,(source,model_dir,training,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);device=torch.device(device_name)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    decoder,xs,ys,std,bias=load_frozen(source,scalers,ev,device);del decoder
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    raw=fitted_inputs(d,ev,xs,ys,inv)
    train_order=np.random.default_rng(914).permutation(len(raw['q']));rng=np.random.default_rng(seed)
    idx=np.r_[rng.choice(train_order[1000:],count,replace=False),train_order[:dev_count]]
    seqsd=torch.load(source/'residual_proposal.pt',map_location='cpu',weights_only=True)
    seq=ResidualMixtureProposal(96,2050,components=64,hidden_dim=64,layers=2,heads=4,
        additive_indices=seqsd['additive_indices'],condition_to_sum=seqsd['condition_to_sum'],bias=seqsd['sum_bias'],mean_weight=.5)
    seq.load_state_dict(seqsd,strict=True);seq=seq.to(device).eval()
    ck=torch.load(model_dir/'joint_set_matched.pt',map_location='cpu',weights_only=True);assert ck['training_signature']==sig
    direct=ConditionalJointSet(**ck['config']).to(device);direct.load_state_dict(ck['state'],strict=True);direct.eval()
    seqout=[];directout=[];now=time.perf_counter()
    rng_t=torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for i in range(0,len(idx),128):
            ix=idx[i:i+128];b={k:torch.as_tensor(v[ix],device=device) for k,v in raw.items() if k in ('q','goal','n','e','counts','slots')}
            qraw=d['q'][ix];n=raw['n'][ix];e=raw['e'][ix]
            c=torch.as_tensor(ys.transform(np.c_[qraw,n,e]),device=device,dtype=torch.float32)
            zz=seq.sample(c,n,capacity=20,generator=rng_t)
            z=(zz.embeddings-bias)/std;z=project_root_sum(z,zz.presence_mask,b['goal'],32)
            seqout.append(z.cpu().numpy());g,m=direct(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
            directout.append(g.cpu().numpy())
            if (i//128+1)%8==0 or i+128>=len(idx):print(f'Actual source proposals {min(i+128,len(idx))}/{len(idx)} in {time.perf_counter()-now:.1f}s',flush=True)
    np.savez(out/'refiner-inputs.npz',indices=idx,sequential=np.concatenate(seqout),direct=np.concatenate(directout),
             train_count=count,training_signature=sig)
    print('COMPLETE refiner input cache',flush=True)

def fit(source,scalers,model_dir,training,out,base_steps,extra_steps,device_name,seed):
    source,model_dir,training,out=map(Path,(source,model_dir,training,out));device=torch.device(device_name)
    torch.set_num_threads(2);torch.manual_seed(seed)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    decoder,xs,ys,std,bias=load_frozen(source,scalers,ev,device)
    d=np.load(training/'training.npz');p=np.load(out/'refiner-inputs.npz');assert str(p['training_signature'])==sig==str(d['signature'])
    idx=p['indices'];count=int(p['train_count'])
    raw=fitted_inputs(d,ev,xs,ys,inv);data={k:torch.as_tensor(v[idx]) for k,v in raw.items()};del raw,d
    data['sequential']=torch.as_tensor(p['sequential']);data['direct']=torch.as_tensor(p['direct']);del p
    train=np.arange(count);dev=np.arange(count,len(idx));model=JointResidualRefiner().to(device)
    def batch(ix):return {k:v[ix].to(device) for k,v in data.items()}
    def loss(b,weight,interpolate=True,source=None):
        mask=torch.arange(20,device=device)[None]<b['n'][:,None]
        z=b[source] if source else torch.where(torch.rand((len(mask),1,1),device=device)<.5,b['direct'],b['sequential'])
        if interpolate:
            aligned,_,_=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'],type_cost=0.)
            alpha=torch.rand((len(z),1,1),device=device)*.8;alpha=alpha*(torch.rand_like(alpha)>.5)
            z=project_root_sum(z*(1-alpha)+aligned*alpha+.03*torch.randn_like(z)*mask[...,None],mask,b['goal'],32)
        h=model(z,b['q'],b['goal'],b['n'],b['e'],mask)
        target,l,a=assignment(h,b['x'],b['labels'],b['adj'],b['slots'],b['n'],type_cost=0.)
        mse=graph_balanced_mse(h,target,mask)
        gl=typed_loss(decoder,h*std+bias,b['q'],mask,l,a) if weight else mse.new_zeros(())
        return mse+weight*gl,mse,gl
    @torch.no_grad()
    def measure(ix):
        model.eval();res={}
        for name in ('direct','sequential'):
            ls=[]
            for i in range(0,len(ix),64):
                _,m,g=loss(batch(ix[i:i+64]),1.,False,name);ls.append([float(m.cpu()),float(g.cpu())])
            m,g=np.mean(ls,0);res[name]=dict(node_rmse=float(np.sqrt(m)),decoder_loss=float(g))
        return res
    before=measure(dev[:256]);print('Before learned correction',before,flush=True)
    def train_arm(name,steps,weight,lr,rseed):
        rng=np.random.default_rng(rseed);torch.manual_seed(rseed);opt=torch.optim.AdamW(model.parameters(),lr=lr)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.2);model.train();now=time.perf_counter()
        history=[]
        for i in range(steps):
            b=batch(rng.choice(train,64,replace=False));opt.zero_grad(set_to_none=True)
            L,m,g=loss(b,weight);L.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sched.step()
            history.append([float(m.detach().cpu()),float(g.detach().cpu())])
            if (i+1)%200==0 or i+1==steps:
                stat=measure(dev[:256]);print(name,i+1,stat,f'{time.perf_counter()-now:.1f}s',flush=True);model.train()
                torch.save(dict(config=model.config,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    training_signature=sig,step=i+1,weight=weight),out/f'{name}.pt')
        np.save(out/f'{name}-history.npy',np.array(history));return measure(dev)
    a=train_arm('learned_refiner_base',base_steps,0.,.001,seed+1)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);m=train_arm('learned_refiner_matched',extra_steps,0.,.0005,seed+2)
    model.load_state_dict(state);r=train_arm('learned_refiner_realizable',extra_steps,.2,.0005,seed+2)
    summary=dict(train_queries=count,development_queries=len(dev),before=before,base=a,matched=m,realizable=r)
    (out/'refiner-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('COMPLETE learned joint refiner',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','fit'))
    for k in ('source','scalers','model-dir','training','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--count',type=int,default=8000);p.add_argument('--dev-count',type=int,default=512)
    p.add_argument('--base-steps',type=int,default=1800);p.add_argument('--extra-steps',type=int,default=1200)
    p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=2360)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.source,a.scalers,a.model_dir,a.training,a.out,a.count,a.dev_count,a.device,a.seed)
    else:fit(a.source,a.scalers,a.model_dir,a.training,a.out,a.base_steps,a.extra_steps,a.device,a.seed)
