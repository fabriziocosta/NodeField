"""Auxiliary experiment: learn a differentiable node-risk readout from decoded proposals.

The frozen Boolean estimator supplies measured labels, not gradients. Models
are evaluated on actual decoded graphs, never selected by the proxy alone.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nodefield import NodeField, ExperimentalLearningSettings
from nodefield.pipeline import joint_training_loss
from nodefield.training.experimental_learning_student import (
    _batch_to, encode_teacher_batch, _fit_student,
)
from nodefield.training.experimental_learning_teacher import _reuse_teachers
from nodefield.experiments.molecular.feasibility_experiment import evaluate_arm, _json, config


class FeasibilityReadout(nn.Module):
    """Permutation-equivariant readout with graph or node-supervised targets."""

    def __init__(self, node_dim, mode="local", width=64):
        super().__init__()
        if mode not in ("count","local"):
            raise ValueError("Choose count or local readout")
        self.mode=mode
        self.input=nn.Sequential(nn.Linear(node_dim,width),nn.LayerNorm(width),nn.GELU())
        self.attention=nn.MultiheadAttention(width,4,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.output=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))

    def forward(self,nodes,mask):
        h=self.input(nodes)
        update,_=self.attention(h,h,h,key_padding_mask=~mask,need_weights=False)
        h=self.norm(h+update)
        if self.mode=="local":
            return F.softplus(self.output(h).squeeze(-1))*mask
        pooled=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return F.softplus(self.output(pooled).squeeze(-1))

    def loss(self,nodes,mask,risk):
        output=self(nodes,mask)
        if self.mode=="local":
            error=F.smooth_l1_loss(output,torch.log1p(risk),reduction="none")*mask
            return (error.sum(1)/mask.sum(1).clamp_min(1)).mean()
        target=torch.log1p((risk*mask).sum(1)/mask.sum(1).clamp_min(1))
        return F.smooth_l1_loss(output,target)

    def penalty(self,nodes,mask):
        output=self(nodes,mask)
        if self.mode=="local":
            return (output.sum(1)/mask.sum(1).clamp_min(1)).mean()
        return output.mean()


_WORKER=None


def _init(payload):
    import cloudpickle
    global _WORKER
    _WORKER=cloudpickle.loads(payload)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore',category=RuntimeWarning)


def _measure(proposal):
    decoder,estimator=_WORKER
    c=decoder(proposal)
    if c is None:
        return None
    # Molecular decoder's actual graph rows preserve proposal slot order.
    if list(c.graph)!=list(range(proposal.node_count)):
        raise ValueError("Decoded graph does not preserve proposal node identifiers")
    risk=estimator.node_violations([c.graph])[0].sum(1)
    return proposal.nodes,risk.astype(np.float32)


def collect(args, data):
    from joblib.externals.loky import ProcessPoolExecutor
    # Import the worker by its package name rather than serializing __main__
    # functions by value (which would split their global worker state).
    from nodefield.experiments.molecular.feasibility_readout_study import _init as init_worker, _measure as measure
    import cloudpickle
    model=NodeField.load(args.checkpoint,device='cpu')
    model.domain_adapter.workers=1
    payload=cloudpickle.dumps((model.decoder,model.ensure_feasibility()))
    result={}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(payload,),
                             env={k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS",
                                                 "VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")}) as executor:
        for panel in ('train','val'):
            conditions=np.stack([r[-1] for r in data[panel]])
            records=[]
            start=time.perf_counter()
            for offset in range(0,len(conditions),64):
                for draw in range(args.risk_draws):
                    proposals=model.propose(conditions[offset:offset+64],seed=args.seed+8000+offset*args.risk_draws+draw)
                    for i,row in enumerate(executor.map(measure,proposals)):
                        if row is not None:
                            records.append((offset+i,*row))
                print(panel,offset+len(conditions[offset:offset+64]),len(records),flush=True)
            n=max(len(r[1]) for r in records); d=records[0][1].shape[1]
            x=np.zeros((len(records),n,d),np.float32)
            risk=np.zeros((len(records),n),np.float32)
            mask=np.zeros((len(records),n),bool)
            groups=[]
            for i,(query,nodes,violations) in enumerate(records):
                k=len(nodes);x[i,:k]=nodes;risk[i,:k]=violations;mask[i,:k]=True;groups.append(query)
            result[panel]=dict(x=torch.tensor(x),risk=torch.tensor(risk),mask=torch.tensor(mask),
                               groups=torch.tensor(groups),seconds=time.perf_counter()-start)
            print(panel,len(records),round(time.perf_counter()-start,1),flush=True)
    torch.save(result,args.output/'risk_data.pt')


def _stats(net,data,device):
    from scipy.stats import spearmanr
    with torch.no_grad():
        x,mask,risk=(data[k].to(device) for k in ('x','mask','risk'))
        prediction=net(x,mask)
        actual=(risk*mask).sum(1)/mask.sum(1)
        if net.mode=='local':
            scalar=(torch.expm1(prediction)*mask).sum(1)/mask.sum(1)
            local_corr=float(spearmanr(prediction[mask].cpu(),risk[mask].cpu()).statistic)
        else:
            scalar=torch.expm1(prediction);local_corr=None
        scalar_corr=float(spearmanr(scalar.cpu(),actual.cpu()).statistic)
        return dict(loss=float(net.loss(x,mask,risk).cpu()),global_spearman=scalar_corr,
                    local_spearman=local_corr,graphs=len(x))


def train_readouts(args):
    data=torch.load(args.output/'risk_data.pt',weights_only=False)
    train=data['train']; val=data['val']; device=torch.device(args.train_device)
    rng=np.random.default_rng(args.seed+100)
    # Query-disjoint internal validation is selected from training-side groups.
    groups=np.unique(train['groups'].numpy())
    validation_groups=set(rng.choice(groups,size=max(1,len(groups)//5),replace=False).tolist())
    is_val=np.array([int(g) in validation_groups for g in train['groups']])
    def subset(mask):
        return {k:v[mask] for k,v in train.items() if isinstance(v,torch.Tensor)}
    fit,dev=subset(~is_val),subset(is_val)
    result={}
    for mode in ('count','local'):
        torch.manual_seed(args.seed+91)
        net=FeasibilityReadout(fit['x'].shape[-1],mode=mode).to(device)
        optim=torch.optim.AdamW(net.parameters(),lr=.001)
        fitdev={k:v.to(device) for k,v in fit.items() if isinstance(v,torch.Tensor)}
        best=float('inf'); state=None
        rng=np.random.default_rng(args.seed+302)
        for step in range(600):
            ids=torch.as_tensor(rng.choice(len(fitdev['x']),min(96,len(fitdev['x'])),replace=False),device=device)
            net.train();optim.zero_grad()
            loss=net.loss(fitdev['x'][ids],fitdev['mask'][ids],fitdev['risk'][ids])
            loss.backward();optim.step()
            if (step+1)%50==0:
                net.eval()
                score=_stats(net,dev,device)['loss']
                if score<best:
                    best=score;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        net.load_state_dict(state);net.eval()
        result[mode]={'fit':_stats(net,fit,device),'dev':_stats(net,dev,device),
                      'scaffold_validation':_stats(net,val,device)}
        torch.save(dict(state=state,mode=mode,node_dim=fit['x'].shape[-1]),args.output/f'risk_readout_{mode}.pt')
        print(mode,result[mode],flush=True)
    _json(args.output/'risk_readout.json',result)


def continue_field(args,data):
    """Keep the ordinary matched imitation objective and add a small frozen risk penalty."""
    source=NodeField.load(args.checkpoint,device='cpu')
    source.domain_adapter.workers=1
    pos=None
    if args.teacher:
        records=torch.load(args.output/'teacher_local.pt',weights_only=False)
        guidance=config(args,'local')
        verified=_reuse_teachers(source,np.stack([r.condition for r in records]),records,
                                  guidance,source._resolve_candidate_filter(None,True),None)
        accepted=[r for r in verified if r.accepted]
        if args.achieved:
            observed=source.domain_adapter.descriptor([r.final.graph for r in accepted])
            accepted=[replace(r,condition=c) for r,c in zip(accepted,observed)]
        pos=encode_teacher_batch(source,accepted)
    for mode in args.modes.split(','):
        state=torch.load(args.output/f'risk_readout_{mode}.pt',weights_only=False)
        for weight in args.risk_weights:
            name=f'risk_{mode}_{weight:g}_{"experiment" if args.teacher else "imitation"}'
            if args.achieved:name+="_achieved"
            if (args.output/f'{name}_eval.json').exists():
                continue
            model=NodeField.load(args.checkpoint,device=args.train_device)
            readout=FeasibilityReadout(state['node_dim'],mode).to(model.device)
            readout.load_state_dict(state['state']);readout.eval().requires_grad_(False)
            frozen=[x for x in (model.head,model.context,model.head_transform) if isinstance(x,nn.Module)]
            flags=[(p,p.requires_grad) for m in frozen for p in m.parameters()]
            for m in frozen:m.eval().requires_grad_(False)
            def loss_fn(backbone,head,batch,**kwargs):
                output=joint_training_loss(backbone,head,batch,**kwargs)
                penalty=readout.penalty(output.nodes,output.mask)
                return replace(output,total=output.total+weight*penalty)
            cfg=ExperimentalLearningSettings(steps_per_round=args.steps,learning_rate=args.lr,
                   batch_size=32,replay_fraction=.75 if pos is not None else 1.,
                   restore_best=False,seed=args.seed+100)
            tick=time.perf_counter()
            history,before,after,best,restored=_fit_student(
                model,None if pos is None else _batch_to(pos,model.device),None,
                lambda:iter(data['replay']),lambda:iter(data['validation']),cfg,1,1,loss_fn=loss_fn)
            for p,flag in flags:p.requires_grad_(flag)
            model.save(args.output/f'{name}.pkl')
            reports=evaluate_arm(args,data,model,name,panels=('val',))
            _json(args.output/f'{name}_eval.json',dict(settings=asdict(cfg),risk_mode=mode,risk_weight=weight,
                steps=len(history),train_seconds=time.perf_counter()-tick,reports=reports))


def guided_packets(model, proposals, readout, *, radius=.12, steps=8):
    """Bounded differentiable feasibility correction without changing weights."""
    from nodefield.generation.joint_set import project_root_sum
    device=model.device
    n=max(p.node_count for p in proposals); d=proposals[0].nodes.shape[1]
    origin=torch.zeros((len(proposals),n,d),device=device)
    mask=torch.zeros((len(proposals),n),dtype=torch.bool,device=device)
    for i,p in enumerate(proposals):
        origin[i,:p.node_count]=torch.as_tensor(p.nodes,device=device)
        mask[i,:p.node_count]=True
    scale=torch.as_tensor(model.condition_scale,device=device)
    q=torch.as_tensor(np.stack([p.condition for p in proposals]),device=device)/scale
    root_goal=origin[...,model.backbone.local_dim:].sum(1) if model.context.mode=='sum' else None
    # The caller operates in a no-grad inference panel. Enable gradients only
    # for these provisional node coordinates, not the model parameters.
    with torch.enable_grad():
        z=nn.Parameter(origin.clone()); optim=torch.optim.Adam([z],lr=.025)
        for _ in range(steps):
            optim.zero_grad(); projected=project_root_sum(z,mask,root_goal,model.backbone.local_dim)
            shift=((projected-origin).square()*mask[...,None]).sum((1,2))/(mask.sum(1)*d)
            loss=readout.penalty(projected,mask)+shift.mean()
            loss.backward();optim.step()
            with torch.no_grad():
                delta=project_root_sum(z,mask,root_goal,model.backbone.local_dim)-origin
                rms=(delta.square().sum((1,2))/(mask.sum(1)*d)).clamp_min(1e-12).sqrt()
                z.copy_(project_root_sum(origin+delta*(radius/rms).clamp_max(1)[:,None,None],
                                         mask,root_goal,model.backbone.local_dim))
    with torch.no_grad():
        z=project_root_sum(z,mask,root_goal,model.backbone.local_dim)
        transformed=z if model.head_transform is None else model.head_transform(z)
        labels,degrees,edges=model.head.predict(transformed,q,mask)
        result=[]
        for i,p in enumerate(proposals):
            k=p.node_count
            result.append(replace(p,nodes=z[i,:k].cpu().numpy(),node_probabilities=labels[i,:k].cpu().numpy(),
                degrees=degrees[i,:k].cpu().numpy(),edge_probabilities=edges[i,:k,:k].cpu().numpy()))
    return result


def inference_guidance(args,data):
    for mode in args.modes.split(','):
        state=torch.load(args.output/f'risk_readout_{mode}.pt',weights_only=False)
        model=NodeField.load(args.checkpoint,device='cpu')
        readout=FeasibilityReadout(state['node_dim'],mode)
        readout.load_state_dict(state['state']);readout.eval().requires_grad_(False)
        for radius in args.radii:
            name=f'guide_{mode}_{radius:g}'
            path=args.output/f'{name}_{"final" if args.test else "eval"}.json'
            if path.exists():continue
            transform=lambda m,p:guided_packets(m,p,readout,radius=radius)
            reports=evaluate_arm(args,data,model,name,panels=('test',) if args.test else ('val',),
                                 proposal_transform=transform)
            _json(path,dict(mode=mode,radius=radius,reports=reports))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('collect','readout','field','guide'))
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=7712)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--risk-draws',type=int,default=4)
    p.add_argument('--train-device',default='mps')
    p.add_argument('--eval-draws',type=int,default=4)
    p.add_argument('--val-seeds',type=int,default=2)
    p.add_argument('--steps',type=int,default=240)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--modes',default='count,local')
    p.add_argument('--risk-weights',type=float,nargs='+',default=[.05,.2])
    p.add_argument('--radii',type=float,nargs='+',default=[.08,.2])
    p.add_argument('--test',action='store_true')
    p.add_argument('--teacher',action='store_true')
    p.add_argument('--achieved',action='store_true')
    p.add_argument('--budget',type=int,default=48)
    p.add_argument('--draws',type=int,default=4)
    p.add_argument('--weight',type=float,default=.5)
    p.add_argument('--fidelity-degradation',type=float,default=.025)
    p.add_argument('--lookahead',type=int,default=12)
    p.add_argument('--parents',type=int,default=3)
    p.add_argument('--local-preference',type=float,default=0.)
    args=p.parse_args()
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    torch.set_num_threads(1)
    data=torch.load(args.output/'inputs.pt',weights_only=False)
    if args.stage=='collect':collect(args,data)
    elif args.stage=='readout':train_readouts(args)
    elif args.stage=='guide':inference_guidance(args,data)
    else:continue_field(args,data)


if __name__=='__main__':main()
