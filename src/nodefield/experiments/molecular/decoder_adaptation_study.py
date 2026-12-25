"""On-policy decoder adaptation using verified experimental graph targets.

Training the head on actual neural proposals tests a different transfer
mechanism from distilling a corrected graph's re-embedded node coordinates.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time
import warnings

import numpy as np
import torch

from nodefield import NodeField
from nodefield.generation.joint_set import project_root_sum
from nodefield.reconstruction.typed_graph_head import typed_loss
from nodefield.training.node_matching import align_node_sets
from nodefield.training.experimental_learning_student import _batch_to, encode_teacher_batch
from nodefield.training.experimental_learning_teacher import _reuse_teachers
from nodefield.experiments.molecular.feasibility_experiment import config, evaluate_arm, _json


def proposal_nodes(model,batch):
    """Reproduce the inference-side distribution, not just true latent rows."""
    model.backbone.train()
    with torch.enable_grad():
        z,mask=model.backbone(batch.q.detach().requires_grad_(True),batch.goal,batch.node_counts,
                              batch.edge_counts,batch.inventory,batch.slots,
                              context_reconstruction=model.context.mode)
    with torch.no_grad():
        z=z.detach()
        if model.settings.generation.latent_noise:
            z=(z+torch.randn_like(z)*model.settings.generation.latent_noise)*mask[...,None]
        if model.context.mode=='sum':
            z=project_root_sum(z,mask,batch.goal,model.backbone.local_dim)
    return z,mask


def head_loss(model,batch,*,on_policy=False,captured=None):
    if captured is not None:
        z,mask=captured,batch.mask
    elif on_policy:
        z,mask=proposal_nodes(model,batch)
    else:
        z,mask=batch.nodes,batch.mask
    if on_policy or captured is not None:
        _,labels,adj=align_node_sets(z,batch.nodes,batch.labels,batch.adjacency,batch.slots,
                                     batch.node_counts,model.settings.training.type_weight,
                                     target_groups=batch.target_groups)
    else:
        labels,adj=batch.labels,batch.adjacency
    head_z=z if model.head_transform is None else model.head_transform(z)
    return typed_loss(model.head,head_z,batch.q,mask,labels,adj)


def run(args,data):
    source=NodeField.load(args.checkpoint,device='cpu')
    source.domain_adapter.workers=1
    records=torch.load(args.output/'teacher_local.pt',weights_only=False)
    cfg=config(args,'local')
    accepted=[r for r in _reuse_teachers(source,np.stack([r.condition for r in records]),
        records,cfg,source._resolve_candidate_filter(None,True),None) if r.accepted]
    teacher=encode_teacher_batch(source,accepted)
    z=torch.zeros_like(teacher.nodes)
    for i,r in enumerate(accepted):
        value=torch.as_tensor(r.initial.proposal.nodes)
        z[i,:len(value)]=value
    actual=source.domain_adapter.descriptor([r.final.graph for r in accepted])
    hindsight=encode_teacher_batch(source,[replace(r,condition=q) for r,q in zip(accepted,actual)])
    print("Verified teachers",len(accepted),flush=True)
    for mode in args.modes.split(','):
        name=f'decoder_{mode}_{args.steps}'
        if (args.output/f'{name}_eval.json').exists():continue
        torch.manual_seed(args.seed+100)
        rng=np.random.default_rng(args.seed+100)
        model=NodeField.load(args.checkpoint,device=args.train_device)
        model.backbone.requires_grad_(False)
        model.head.train().requires_grad_(True)
        optim=torch.optim.AdamW(model.head.parameters(),lr=args.lr)
        replay=data['replay']; start=time.perf_counter()
        has_teacher=mode in ('experiment','hindsight','experiment50')
        fraction=.5 if mode=='experiment50' else .25 if has_teacher else 0.
        real_n=round(64*(1-fraction)); pseudo_n=64-real_n
        loss_history=[]
        for step in range(args.steps):
            b=replay[step%len(replay)]
            ids=rng.choice(len(b.q),real_n,replace=len(b.q)<real_n)
            b=_batch_to(b,model.device,ids)
            optim.zero_grad()
            loss=head_loss(model,b,on_policy=mode!='real')
            if has_teacher:
                src=hindsight if mode=='hindsight' else teacher
                ids=rng.choice(len(src.q),pseudo_n,replace=len(src.q)<pseudo_n)
                target=_batch_to(src,model.device,ids)
                captured=None if mode=='hindsight' else z[ids,:target.nodes.shape[1]].to(model.device)
                extra=head_loss(model,target,on_policy=mode=='hindsight',captured=captured)
                loss=(1-fraction)*loss+fraction*extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(),2.)
            optim.step()
            loss_history.append(float(loss.detach().cpu()))
            if (step+1)%100==0:print(name,step+1,loss_history[-1],flush=True)
        model.backbone.eval().requires_grad_(True)
        model.head.eval()
        model.save(args.output/f'{name}.pkl')
        reports=evaluate_arm(args,data,model,name,panels=('val',))
        _json(args.output/f'{name}_eval.json',dict(steps=args.steps,lr=args.lr,mode=mode,
            teacher_count=len(accepted) if has_teacher else 0,training_seconds=time.perf_counter()-start,
            loss_history=loss_history,reports=reports))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=7712)
    p.add_argument('--train-device',default='mps')
    p.add_argument('--eval-draws',type=int,default=4);p.add_argument('--val-seeds',type=int,default=2)
    p.add_argument('--steps',type=int,default=300);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--modes',default='real,onpolicy,experiment,hindsight,experiment50')
    p.add_argument('--budget',type=int,default=48);p.add_argument('--draws',type=int,default=4)
    p.add_argument('--weight',type=float,default=.5);p.add_argument('--fidelity-degradation',type=float,default=.025)
    p.add_argument('--lookahead',type=int,default=12);p.add_argument('--parents',type=int,default=3)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--local-preference',type=float,default=0.)
    args=p.parse_args()
    warnings.filterwarnings('ignore',category=RuntimeWarning);torch.set_num_threads(1)
    run(args,torch.load(args.output/'inputs.pt',weights_only=False))


if __name__=='__main__':main()
