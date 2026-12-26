"""Calibrate the set-to-context observer on actually realized sampled graphs.

For an observable condition, the proposal's requested vector is not its
training label: decode the proposal and measure the realized vector.
This experiment retains real graph examples, and keeps the observer frozen
while a field learns from its own differentiable rollout.
"""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from nodefield import NodeField
from nodefield.context.context_reconstruction import ContextReconstruction
from nodefield.context.node_set_condition import NodeSetConditionEstimator
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .abstract_anchor_refinement import _study_data
from .reconstruction_supervision import replay_batches
from .flow_study import evaluate_draws


def _real_rows(batches,capacity):
    x=[];mask=[];q=[]
    for b in batches:
        width=capacity-b.nodes.shape[1]
        x.append(torch.nn.functional.pad(b.nodes,(0,0,0,width)).cpu())
        mask.append(torch.nn.functional.pad(b.mask,(0,width)).cpu())
        q.append(b.reverse_target.cpu())
    return torch.cat(x),torch.cat(mask),torch.cat(q)


def _realized_rows(model,conditions,*,seed,capacity):
    adapter=model.domain_adapter
    if not adapter.condition_provider.observed:
        raise ValueError('Calibration requires an observable realized condition')
    proposals=[]
    for start in range(0,len(conditions),128):
        proposals.extend(model.propose(conditions[start:start+128],seed=seed+start))
    decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=1)
    candidates=decoder.decode_many(proposals)
    pairs=[(p,c) for p,c in zip(proposals,candidates) if c is not None]
    if not pairs:raise ValueError('No decoded graphs for context calibration')
    actual=adapter.descriptor([c.graph for _,c in pairs])
    x=np.zeros((len(pairs),capacity,model.domain_adapter.node_dim),np.float32)
    mask=np.zeros(x.shape[:2],bool)
    for i,(p,_) in enumerate(pairs):
        x[i,:p.node_count]=p.nodes;mask[i,:p.node_count]=True
    return torch.from_numpy(x),torch.from_numpy(mask),torch.as_tensor(actual,dtype=torch.float32)


def _join(*datasets):
    return tuple(torch.cat([d[i] for d in datasets]) for i in range(3))


def _relative_squared(pred,target):
    return ((pred-target).square().sum(1)/target.square().sum(1).clamp_min(1e-8)).mean()


@torch.no_grad()
def _audit(estimator,data,device):
    x,mask,target=(t.to(device) for t in data)
    pred=estimator(x,mask)
    error=(pred-target).norm(dim=-1)/target.norm(dim=-1).clamp_min(1e-8)
    return float(error.mean().cpu())


def _fit_observer(config,data,*,steps,seed,device):
    torch.manual_seed(seed)
    net=NodeSetConditionEstimator(**config).to(device)
    x,m,q=(t.to(device) for t in data)
    net.fit_normalizers(x,m,q)
    optimizer=torch.optim.AdamW(net.parameters(),lr=1e-3)
    rng=np.random.default_rng(seed)
    for _ in tqdm(range(steps),desc='Calibrate set-to-context feedback',leave=False):
        i=torch.as_tensor(rng.choice(len(x),min(128,len(x)),replace=False),device=device)
        pred=net(x[i],m[i]);target=q[i]
        loss=((pred-target)/net.q_std).square().mean()+.5*_relative_squared(pred,target)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    return net.eval().requires_grad_(False)


def calibrated_feedback_study(arm,output,*,calibration_examples=1024,readout_steps=800,
                              field_steps=800,head_steps=200,rollout_context_weight=.75,
                              seed=8157,device='mps',workers=4):
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,train,val,test=_study_data(arm)
    initial=NodeField.load(arm/'model.pkl',device=device)
    initial.domain_adapter.workers=workers
    capacity=initial.backbone.capacity
    batches=replay_batches(initial,manifest,train,batch_size=128)
    v_batches=replay_batches(initial,manifest,val,batch_size=128)
    real=tuple(t[:calibration_examples] for t in _real_rows(batches,capacity))
    vreal=_real_rows(v_batches,capacity)
    print('Generate conditions paired with actual realized descriptors',flush=True)
    generated=_realized_rows(initial,real[2].numpy(),seed=seed,capacity=capacity)
    vgenerated=_realized_rows(initial,vreal[2].numpy(),seed=seed+1,capacity=capacity)
    config=initial.context.estimators[0].config
    original=initial.context.estimators[0]
    fitted={'original':original}
    audits=[]
    for name,data in (('real_only',real),('real_and_generated',_join(real,generated))):
        fitted[name]=_fit_observer(config,data,steps=readout_steps,seed=seed+2,device=device)
    for name,net in fitted.items():
        audits.append(dict(observer=name,validation_actual_nodes=_audit(net,vreal,device),
            validation_generated_nodes=_audit(net,vgenerated,device)))
    pd.DataFrame(audits).to_csv(output/'observer_audit.csv',index=False)
    print(pd.DataFrame(audits).to_string(index=False),flush=True)
    (output/'protocol.json').write_text(json.dumps(dict(protocol,initial=str(arm.resolve()),
        calibration_examples=len(real[0]),calibration_generated=len(generated[0]),readout_steps=readout_steps,
        field_steps=field_steps,head_steps=head_steps,rollout_context_weight=rollout_context_weight,
        continuation_seed=seed),indent=2))
    modes=[('ordinary','original',0.),('original_rollout','original',rollout_context_weight),
           ('real_only_rollout','real_only',rollout_context_weight),
           ('calibrated_rollout','real_and_generated',rollout_context_weight)]
    for name,observer,weight in modes:
        path=output/name;path.mkdir(exist_ok=True)
        if (path/'metrics.json').exists():continue
        from copy import deepcopy
        model=NodeField.load(arm/'model.pkl',device=device)
        model.context=ContextReconstruction(model.context.settings,deepcopy(fitted[observer]),
                       local_dim=model.domain_adapter.local_dim).to(device)
        model.scorer=model.domain_adapter.scorer(model.context)
        settings=replace(model.settings.training,head_steps=0,node_steps=field_steps,seed=seed+3,
            patience=None,restore_best=False,validation_interval=200,feasibility_learning=None,
            rollout_weight=0.,rollout_context_weight=weight,rollout_steps=2)
        model.settings=replace(model.settings,training=settings)
        bat=lambda:(b.to(device) for b in batches)
        valid=lambda:(b.to(device) for b in v_batches)
        print('Train',name,flush=True)
        start=perf_counter();history=model.fit(bat,validation_batches=valid,verbose=1)
        field_time=perf_counter()-start
        pd.DataFrame(history).to_csv(path/'field_training.csv',index=False)
        start=perf_counter();head=model.fit_head_on_samples(bat,steps=head_steps,generated_fraction=.5,
            max_examples=2048,validation_batches=valid,verbose=1)
        head_time=perf_counter()-start
        pd.DataFrame(head).to_csv(path/'head_training.csv',index=False)
        result=dict(variant=name,observer=observer,rollout_context_weight=weight,
                    field_seconds=field_time,head_seconds=head_time)
        for split,refs,draws in (('validation',val,2),('test',test,3)):
            t,d,timing=evaluate_draws(model,refs,draws=draws,seed=protocol['seed']+10)
            t.to_csv(path/f'{split}_draws.csv',index=False)
            d.to_csv(path/f'{split}_diversity.csv',index=False)
            result.update({f'{split}_{k}':v for k,v in timing.items()})
        model.save(path/'model.pkl')
        (path/'config.json').write_text((arm/'config.json').read_text())
        (path/'metrics.json').write_text(json.dumps(result,indent=2))
        if device=='mps':torch.mps.empty_cache()
