"""Contrastive conditioning feedback on paired same-inventory graph requests."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from nodefield import NodeField
from nodefield.contracts import EncodedBatch
from nodefield.context.context_reconstruction import ContextReconstruction

from .conditioning_feedback_study import (
    VALIDATION_SEED,TEST_SEED,_worker_limits,_capture_rng,_restore_rng,
    _evaluation,load_replay,relative_squared,
)


def paired_training_requests(model,batches,*,min_relative_difference=.05,strict_edges=True):
    """Nearest distinct q within identical learned node/edge inventories.

    All selected pairs have the same populations, categories and slot layout.
    Exact edge-type inventory can also be required, preventing a bond-count
    shortcut in a contrastive objective intended to measure finer structure.
    """
    q=torch.cat([b.raw_condition for b in batches]).numpy()
    n=torch.cat([b.node_counts for b in batches]).numpy()
    e=torch.cat([b.edge_counts for b in batches]).numpy()
    inventory=torch.cat([b.inventory for b in batches]).numpy().astype(int)
    plan=model.planner.training_plan(q,n,e)
    group=defaultdict(list)
    for i in range(len(q)):
        edge=() if not strict_edges or plan.edge_inventory is None else tuple(map(int,plan.edge_inventory[i]))
        group[(int(n[i]),int(e[i]),*map(int,inventory[i]),*edge)].append(i)
    partners=np.full(len(q),-1,int)
    distances=np.full(len(q),np.nan)
    for ids in group.values():
        if len(ids)<2:continue
        ix=np.asarray(ids);a=q[ix].astype(np.float64)
        norm=np.linalg.norm(a,axis=1).clip(1e-8)
        diff=np.linalg.norm(a[:,None]-a[None,:],axis=-1)/np.maximum(norm[:,None],norm[None,:])
        diff[diff<min_relative_difference]=np.inf
        j=diff.argmin(1);eligible=np.isfinite(diff[np.arange(len(ix)),j])
        partners[ix[eligible]]=ix[j[eligible]]
        distances[ix[eligible]]=diff[np.arange(len(ix))[eligible],j[eligible]]
    output=[];offset=0
    normalized=torch.cat([b.q for b in batches])
    raw=torch.from_numpy(q)
    for b in batches:
        part=partners[offset:offset+len(b.q)]
        good=np.flatnonzero(part>=0)
        if len(good):
            i=torch.from_numpy(good);j=torch.from_numpy(part[good])
            selected=EncodedBatch(**{f.name:(value[i] if torch.is_tensor(value) else value)
                for f in fields(b) if (value:=getattr(b,f.name,None)) is not None})
            output.append((selected,normalized[j],raw[j]))
        offset+=len(b.q)
    return output,dict(eligible=int((partners>=0).sum()),total=len(q),groups=len(group),
                       median_relative_difference=float(np.nanmedian(distances)))


def contrastive_relative_loss(pred1,pred2,target1,target2):
    """Match the change in reconstructed condition under a change in intent."""
    difference=target2-target1
    change=pred2-pred1
    scale=difference.square().sum(-1).clamp_min(1e-8)
    error=(change-difference).square().sum(-1)/scale
    projection=(change*difference).sum(-1)/scale
    return error.mean(),projection.mean(),(projection>0).float().mean()


def paired_feedback_study(arm,cache,output,*,variant='contrast',contrast_weight=.1,
                          absolute_weight=1.,trust_weight=10.,steps=500,
                          checkpoints=(50,100,200,350,500),seed=5382,device='mps',
                          workers=2,observers=None,observer_name='original',
                          learning_rate=1e-5,strict_edges=True,test=False):
    """Train a field against absolute and relational condition objectives.

    The matched no-contrast control uses exactly the same paired conditions,
    source noise, frozen teacher and update budget. No graph decoder gradient
    is claimed: the learned observer supplies the differentiable signal, and
    actual generated graph metrics determine the validation selection.
    """
    out=Path(output)/variant;out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.head.eval().requires_grad_(False)
    teacher=deepcopy(model.backbone).eval().requires_grad_(False)
    observer=model.context
    if observer_name!='original':
        nets=torch.load(observers,map_location='cpu',weights_only=False)
        observer=ContextReconstruction(model.context.settings,nets[observer_name],
                                        local_dim=model.domain_adapter.local_dim).to(device)
    pairs,pair_info=paired_training_requests(model,data['batches'],strict_edges=strict_edges)
    print('Paired requests',pair_info,flush=True)
    params=tuple(p for p in model.backbone.parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=learning_rate)
    rng=np.random.default_rng(seed);order=iter(rng.permutation(len(pairs)))
    best=None;best_key=None;best_step=0;baseline=None
    rows=[];logs=[];train_seconds=0.
    def inspect(step):
        nonlocal best,best_key,best_step,baseline
        states=_capture_rng(device)
        folder=out/f'step_{step}';folder.mkdir(exist_ok=True)
        try:
            result=_evaluation(model,data['val'],folder,split='validation',seed=VALIDATION_SEED)
        finally:_restore_rng(states)
        if baseline is None:baseline=result
        eligible=(result['valid']>=baseline['valid']-.10 and result['feasible']>=baseline['feasible']-.05)
        row=dict(step=step,eligible=eligible,train_seconds=train_seconds,**result)
        rows.append(row);pd.DataFrame(rows).to_csv(out/'validation_curve.csv',index=False)
        print(variant,'VAL',row,flush=True)
        key=(result['relative_l2'],result['violations'],-result['feasible'])
        if eligible and (best_key is None or key<best_key):
            best_key=key;best_step=step
            best={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()}
        model.backbone.train();model.head.eval()
    inspect(0)
    for step in tqdm(range(1,steps+1),desc=variant,leave=False):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(pairs)));i=next(order)
        start=perf_counter()
        b,q2,target2=pairs[i];b=b.to(device);q2=q2.to(device);target2=target2.to(device)
        torch.manual_seed(seed+step)
        noise=torch.randn((*b.slots.shape,model.backbone.noise_dim),device=device,dtype=b.q.dtype)
        args=b.goal,b.node_counts,b.edge_counts,b.inventory,b.slots
        opt.zero_grad(set_to_none=True)
        z1,mask=model.backbone.sample(b.q,*args,noise=noise,context_reconstruction=observer.mode)
        z2,_=model.backbone.sample(q2,*args,noise=noise,context_reconstruction=observer.mode)
        with torch.no_grad():
            t1,_=teacher.sample(b.q,*args,noise=noise,context_reconstruction=observer.mode)
            t2,_=teacher.sample(q2,*args,noise=noise,context_reconstruction=observer.mode)
        drift=(((z1-t1).square()+(z2-t2).square())*mask[...,None]).sum()/((2*mask.sum()*z1.shape[-1]).clamp_min(1))
        p1,p2=observer.predict(z1,mask),observer.predict(z2,mask)
        absolute=.5*(relative_squared(p1,b.reverse_target)+relative_squared(p2,target2))
        contrast,projection,accuracy=contrastive_relative_loss(p1,p2,b.reverse_target,target2)
        loss=absolute_weight*absolute+contrast_weight*contrast+trust_weight*drift
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite contrastive feedback')
        loss.backward();torch.nn.utils.clip_grad_norm_(params,model.settings.training.gradient_clip);opt.step()
        if device=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-start
        if step==1 or step%20==0:
            logs.append(dict(step=step,absolute=float(absolute.detach()),contrast=float(contrast.detach()),
                             projected_change=float(projection.detach()),direction_accuracy=float(accuracy.detach()),
                             drift_rmse=float(drift.detach().sqrt()),total=float(loss.detach())))
        if step in set(checkpoints)|{steps}:
            inspect(step);pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    model.head.requires_grad_(True)
    model.save(out/'final_model.pkl')
    model.backbone.load_state_dict(best);model.save(out/'model.pkl')
    result=dict(variant=variant,contrast_weight=contrast_weight,absolute_weight=absolute_weight,
                trust_weight=trust_weight,observer=observer_name,strict_edges=strict_edges,
                pair_info=pair_info,steps=steps,selected_step=best_step,train_seconds=train_seconds,
                selected_validation=rows[[r['step'] for r in rows].index(best_step)])
    if test:result['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE',variant,result,flush=True)
    if device=='mps':torch.mps.empty_cache()
    return result
