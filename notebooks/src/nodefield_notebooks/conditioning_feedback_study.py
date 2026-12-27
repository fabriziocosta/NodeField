"""Matched research experiments for strengthening conditioning fidelity.

The baseline, normalized context loss, metric-aligned loss, and actual
free-running feedback start from identical trained parameters; only the field
updates. Learned observers never receive held-out graphs during fitting, and
checkpoint choices use independent realized validation graphs, not the
observer's own error. The discrete decoder and original inference correction
are unchanged in the field-training experiment.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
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
from nodefield.training.loss import joint_training_loss

from .calibrated_feedback import _real_rows, _realized_rows, _join, _audit
from .flow_study import evaluate_draws

VALIDATION_SEED = 3971
TEST_SEED = 3972
METRICS = ('relative_l2', 'valid', 'feasible', 'violations',
           'relative_context_error', 'head_edge_ap', 'embedding_rmse',
           'decoded', 'exact_typed', 'exact_topology')


@dataclass(frozen=True)
class FeedbackArm:
    name: str
    objective: str = 'none'       # none, normalized, relative, moment_mean, moment_meanstd
    source: str = 'endpoint'      # endpoint, rollout
    ratio: float = .3
    observer: str = 'original'
    rollout_steps: int = 2
    learning_rate: float = 2e-5
    project_conflict: bool = False


def _worker_limits(model, workers):
    adapter = model.domain_adapter
    adapter.workers = workers
    transformer = adapter.node_transformer
    while transformer is not None:
        for attr in ('workers', 'n_jobs'):
            if hasattr(transformer, attr):
                setattr(transformer, attr, workers)
        transformer = getattr(transformer, 'node_transformer', None)


def relative_squared(pred, target):
    # Equivalent to squared realized relative L2 if the observer is accurate.
    # The denominator is a target-only constant, not predicted context scale.
    return ((pred-target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-8)).mean()


def _norm(gradients):
    squares = [g.float().square().sum() for g in gradients if g is not None]
    if not squares:
        raise ValueError('The objective has no gradient on trainable field parameters')
    return torch.stack(squares).sum().sqrt()


def gradient_ratio(base, auxiliary, params, target, *, maximum=100.):
    """Measure field gradients, not incomparable loss values.

    Returns a detached scalar coefficient so its dynamic calculation does
    not backpropagate higher-order derivatives. The training objective
    remains the ordinary flow, graph and context loss plus a scaled auxiliary.
    """
    ga = torch.autograd.grad(base, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(auxiliary, params, retain_graph=True, allow_unused=True)
    a, b = _norm(ga), _norm(gb)
    # Parameter dot product gives phase alignment diagnostic.
    products = [(x.float()*y.float()).sum() for x,y in zip(ga,gb)
                if x is not None and y is not None]
    cosine = float((torch.stack(products).sum()/((a*b).clamp_min(1e-12))).detach()) if products else 0.
    scale = float((target*a/b.clamp_min(1e-12)).clamp(max=maximum).detach())
    return scale, float(a), float(b), cosine


def projected_auxiliary_gradients(base, auxiliary, params, target, *, maximum=100.):
    """First-order preserve the ordinary objective when auxiliary gradients conflict.

    Remove only the component of the auxiliary gradient opposing the
    ordinary loss and rescale its remaining norm. No second-order gradient
    or parameter-order dependence enters the update.
    """
    ga=torch.autograd.grad(base,params,retain_graph=True,allow_unused=True)
    gb=torch.autograd.grad(auxiliary,params,allow_unused=True)
    a,b=_norm(ga),_norm(gb)
    products=[(x.float()*y.float()).sum() for x,y in zip(ga,gb) if x is not None and y is not None]
    dot=torch.stack(products).sum() if products else a.new_zeros(())
    projection=(dot/a.square().clamp_min(1e-12)).clamp(max=0.)
    adjusted=[]
    for x,y in zip(ga,gb):
        if x is None:adjusted.append(y)
        elif y is None:adjusted.append(-projection*x)
        else:adjusted.append(y-projection*x)
    c=_norm(adjusted)
    scale=float((target*a/c.clamp_min(1e-12)).clamp(max=maximum).detach())
    total=[]
    for x,y in zip(ga,adjusted):
        if x is None:total.append(None if y is None else scale*y)
        elif y is None:total.append(x)
        else:total.append(x+scale*y)
    cosine=float((dot/(a*b).clamp_min(1e-12)).detach())
    return total,scale,dict(base_gradient=float(a),aux_gradient=float(b),
                           projected_aux_gradient=float(c),gradient_cosine=cosine,
                           instant_scale=scale)


def load_replay(cache):
    return torch.load(cache, map_location='cpu', weights_only=False)


def _capture_rng(device):
    return (torch.get_rng_state(), torch.mps.get_rng_state() if device=='mps' else None)


def _restore_rng(states):
    torch.set_rng_state(states[0])
    if states[1] is not None:
        torch.mps.set_rng_state(states[1])


def _metric_row(rows, diversity):
    group=rows.groupby('query')
    result={k:float(group[k].mean().mean()) for k in METRICS if k in rows}
    result['diversity']=float(diversity.unique_typed.mean())
    return result


def _evaluation(model, refs, out, *, split, seed, draws=3):
    t,d,timing=evaluate_draws(model,refs,draws=draws,seed=seed)
    t.to_csv(out/f'{split}_draws.csv',index=False)
    d.to_csv(out/f'{split}_diversity.csv',index=False)
    return dict(_metric_row(t,d),**timing)


def prepare_observers(arm, cache, output, *, generated_examples=1024,
                      readout_steps=800, device='mps', workers=2, seed=7629):
    """Fit a generated-graph calibrated observer and a matched relative-only one.

    Training invitations and actual realized descriptors are never conflated.
    Real rows are retained 1:1 to avoid replacing structural supervision with
    the generator's mistakes. All checks here measure actual realized contexts.
    """
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'observers.pt').exists():
        return pd.read_csv(out/'observer_audit.csv')
    data=load_replay(cache)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    capacity=model.backbone.capacity
    real=tuple(t[:generated_examples] for t in _real_rows(data['batches'],capacity))
    validation=_real_rows(data['validation_batches'],capacity)
    print('Generate observer training proposals from training conditions only',flush=True)
    generated=_realized_rows(model,real[2].numpy(),seed=seed,capacity=capacity)
    val_generated=_realized_rows(model,validation[2].numpy(),seed=seed+1,capacity=capacity)
    train=_join(real,generated)
    original=model.context.estimators[0]
    models={'original':original}
    x,mask,q=(t.to(device) for t in train)
    for name,normalized_weight in (('calibrated_mixed',1.), ('calibrated_relative',0.)):
        torch.manual_seed(seed+2)
        estimator=NodeSetConditionEstimator(**original.config).to(device)
        estimator.fit_normalizers(x,mask,q)
        optim=torch.optim.AdamW(estimator.parameters(),lr=1e-3)
        rng=np.random.default_rng(seed+3)
        for _ in tqdm(range(readout_steps),desc=name,leave=False):
            choose=torch.as_tensor(rng.choice(len(x),min(128,len(x)),replace=False),device=device)
            pred=estimator(x[choose],mask[choose])
            tgt=q[choose]
            loss=relative_squared(pred,tgt)
            if normalized_weight:
                loss=loss+normalized_weight*((pred-tgt)/estimator.q_std).square().mean()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        models[name]=estimator.eval().requires_grad_(False)
    rows=[]
    for name,estimator in models.items():
        rows.append(dict(observer=name,real_validation_error=_audit(estimator,validation,device),
                         generated_validation_error=_audit(estimator,val_generated,device)))
    audit=pd.DataFrame(rows)
    audit.to_csv(out/'observer_audit.csv',index=False)
    print(audit.to_string(index=False),flush=True)
    objects={name:deepcopy(net).cpu() for name,net in models.items() if name!='original'}
    torch.save(objects,out/'observers.pt')
    return audit


def train_feedback_arm(arm,cache,output,variant:FeedbackArm,*,steps=400,
                       checkpoints=(100,200,400),seed=5359,device='mps',workers=2,
                       balance_interval=20,validity_margin=.10,support_margin=.05,
                       observers=None,validation_draws=3,head_steps=0,test=True):
    """Continue the field with a feedback gradient-budget control.

    All variants retain the existing node/graph/context objective. The extra
    feedback may use the one-step terminal estimate or a differentiable
    rollout from the actual inference prior. Relative-squared feedback is
    aligned with the actual NSPPK error metric, not featurewise z scores.
    """
    arm=Path(arm);out=Path(output)/variant.name;out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache)
    model=NodeField.load(arm/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.head.eval().requires_grad_(False)
    original=model.context
    observer=original
    if variant.observer!='original':
        nets=torch.load(observers,map_location='cpu',weights_only=False)
        observer=ContextReconstruction(original.settings,nets[variant.observer],
                                        local_dim=model.domain_adapter.local_dim).to(device)
    settings=replace(model.settings.training,head_steps=0,node_steps=steps,
        seed=seed,patience=None,restore_best=False,feasibility_learning=None,
        rollout_weight=0.,rollout_context_weight=0.,
        learning_rate=variant.learning_rate)
    model.settings=replace(model.settings,training=settings)
    params=tuple(p for p in model.backbone.parameters() if p.requires_grad)
    optim=torch.optim.AdamW(params,lr=settings.learning_rate)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    batches=data['batches']
    order=iter(rng.permutation(len(batches)))
    best_state=None; best_key=None; best_step=0; baseline=None
    rows=[];logs=[];train_seconds=0.;scale=None
    def inspect(step):
        nonlocal best_state,best_key,best_step,baseline
        states=_capture_rng(device)
        folder=out/f'step_{step}';folder.mkdir(exist_ok=True)
        try:
            report=_evaluation(model,data['val'],folder,split='validation',
                               seed=VALIDATION_SEED,draws=validation_draws)
        finally:
            _restore_rng(states)
        if baseline is None:
            baseline=report
        # Primary context fidelity, but do not accept collapse in chemical valid
        # or learned support merely to reduce descriptor distance.
        eligible=(report['valid']>=baseline['valid']-validity_margin and
                  report['feasible']>=baseline['feasible']-support_margin)
        row=dict(step=step,eligible=eligible,train_seconds=train_seconds,**report)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'validation_curve.csv',index=False)
        print(variant.name,'VAL',row,flush=True)
        key=(report['relative_l2'],report['violations'],-report['feasible'])
        if eligible and (best_key is None or key<best_key):
            best_key=key; best_step=step
            best_state={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()}
        model.backbone.train();model.head.eval()
    inspect(0)
    checkpoint_set=set(checkpoints)|{steps}
    for step in tqdm(range(1,steps+1),desc=variant.name,leave=False):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(batches)));i=next(order)
        start=perf_counter()
        b=batches[i].to(device)
        # Explicit seeded path and rollout noises ensure equivalent path
        # draws across arms even when additional rollouts consume RNG.
        torch.manual_seed(seed+step)
        optim.zero_grad(set_to_none=True)
        result=joint_training_loss(model.backbone,model.head,b,settings=settings,
                                   context=original,head_transform=model.head_transform)
        loss=result.total
        aux=loss.new_zeros(())
        diagnostic={}
        projected=False
        if variant.objective!='none':
            z,mask=result.nodes,result.mask
            if variant.source=='rollout':
                torch.manual_seed(seed+step+1000000)
                z,mask=model.backbone.sample(
                    b.q,b.goal,b.node_counts,b.edge_counts,b.inventory,b.slots,
                    steps=variant.rollout_steps,solver='euler',context_reconstruction=observer.mode)
            if variant.objective=='relative':
                aux=relative_squared(observer.predict(z,mask),b.reverse_target)
            elif variant.objective=='normalized':
                aux=observer.loss(z,mask,b.reverse_target)
            elif variant.objective in ('moment_mean','moment_meanstd'):
                def moments(x,m):
                    m=m[...,None];n=m.sum(1).clamp_min(1)
                    mean=(x*m).sum(1)/n
                    variance=((x-mean[:,None]).square()*m).sum(1)/n
                    return mean,.5*variance.clamp_min(1e-5).log()
                a,sa=moments(z,mask);t,st=moments(b.nodes,b.mask)
                aux=(a-t).square().mean()
                if variant.objective=='moment_meanstd':aux=aux+.25*(sa-st).square().mean()
            else:raise ValueError(f'Unknown objective: {variant.objective}')
            if variant.project_conflict:
                gradients,scale,diagnostic=projected_auxiliary_gradients(
                    result.total,aux,params,variant.ratio)
                for parameter,gradient in zip(params,gradients):
                    parameter.grad=None if gradient is None else gradient.detach()
                projected=True
            elif scale is None or step%balance_interval==0:
                coefficient,base_norm,aux_norm,cosine=gradient_ratio(
                    result.total,aux,params,variant.ratio)
                scale=coefficient if scale is None else .75*scale+.25*coefficient
                diagnostic=dict(base_gradient=base_norm,aux_gradient=aux_norm,
                                gradient_cosine=cosine,instant_scale=coefficient)
            loss=loss+scale*aux
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step} in {variant.name}')
        if not projected:loss.backward()
        torch.nn.utils.clip_grad_norm_(params,settings.gradient_clip)
        optim.step()
        if device=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-start
        if step==1 or step%balance_interval==0:
            logs.append(dict(step=step,node_loss=float(result.node.detach()),
                             graph_loss=float(result.graph.detach()),original_context_loss=float(result.context.detach()),
                             auxiliary_loss=float(aux.detach()),scale=scale or 0.,
                             total=float(loss.detach()),**diagnostic))
        if step in checkpoint_set:
            inspect(step)
            pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    # Save late state separately so decoder mismatch can be diagnosed.
    model.save(out/'final_model.pkl')
    model.backbone.load_state_dict(best_state)
    model.head.requires_grad_(True)
    model.save(out/'model.pkl')
    report=dict(variant=variant.name,objective=variant.objective,source=variant.source,
                target_gradient_ratio=variant.ratio,observer=variant.observer,
                learning_rate=variant.learning_rate,project_conflict=variant.project_conflict,steps=steps,selected_step=best_step,
                train_seconds=train_seconds,selected_validation=rows[[r['step'] for r in rows].index(best_step)])
    if test:
        report['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    if head_steps:
        bat=lambda:(b.to(device) for b in batches)
        vb=lambda:(b.to(device) for b in data['validation_batches'])
        t0=perf_counter()
        history=model.fit_head_on_samples(bat,steps=head_steps,generated_fraction=.5,
            max_examples=min(2048,data['train_count']),validation_batches=vb,verbose=1)
        report['head_seconds']=perf_counter()-t0
        pd.DataFrame(history).to_csv(out/'head_training.csv',index=False)
        adapted=out/'adapted';adapted.mkdir(exist_ok=True)
        model.save(adapted/'model.pkl')
        report['adapted_validation']=_evaluation(model,data['val'],adapted,split='validation',seed=VALIDATION_SEED)
        if test:report['adapted_test']=_evaluation(model,data['test'],adapted,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',variant.name,report,flush=True)
    if device=='mps':torch.mps.empty_cache()
    return report


def evaluate_saved_feedback(arm,cache,output,*,device='cpu',workers=2,draws=3):
    data=load_replay(cache)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    rows={}
    for split,seed in (('validation',VALIDATION_SEED),('test',TEST_SEED)):
        rows[split]=_evaluation(model,data['val' if split=='validation' else 'test'],
                                out,split=split,seed=seed,draws=draws)
    (out/'metrics.json').write_text(json.dumps(dict(variant='initial',**rows),indent=2))
    return rows


@dataclass(frozen=True)
class TrustedArm:
    name: str
    observer: str = 'original'
    context_weight: float = 1.
    trust_weight: float = 10.
    ordinary_weight: float = 0.
    learning_rate: float = 1e-5
    output_only: bool = False


def train_trusted_feedback(arm,cache,output,variant:TrustedArm,*,steps=400,
                           checkpoints=(50,100,200,400),seed=5359,device='mps',workers=2,
                           observers=None,validation_draws=3,
                           validity_margin=.10,support_margin=.05,
                           test=False):
    """Train feedback on the actual sampled endpoint while constraining drift.

    The teacher is the original frozen field; a shared Gaussian source fixes
    the particle identities for the proximity regularizer. No teacher graph,
    hidden reference, permutation serialization or extra graph scorer is used.
    The context objective aligns the generated node set to the *requested*
    training vector; real training graphs are only used to supply q/inventory
    or the optional retained ordinary imitation objective. At inference the
    standard trained backbone and discrete head need no new component.
    """
    arm=Path(arm);out=Path(output)/variant.name;out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache)
    model=NodeField.load(arm/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.head.eval().requires_grad_(False)
    teacher=deepcopy(model.backbone).eval().requires_grad_(False)
    observer=model.context
    if variant.observer!='original':
        nets=torch.load(observers,map_location='cpu',weights_only=False)
        observer=ContextReconstruction(model.context.settings,nets[variant.observer],
                         local_dim=model.domain_adapter.local_dim).to(device)
    settings=replace(model.settings.training,head_steps=0,node_steps=steps,
        seed=seed,patience=None,restore_best=False,feasibility_learning=None,
        rollout_weight=0.,rollout_context_weight=0.,learning_rate=variant.learning_rate)
    model.settings=replace(model.settings,training=settings)
    if variant.output_only:
        model.backbone.requires_grad_(False)
        model.backbone.output.requires_grad_(True)
    params=tuple(p for p in model.backbone.parameters() if p.requires_grad)
    optim=torch.optim.AdamW(params,lr=settings.learning_rate)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    batches=data['batches'];order=iter(rng.permutation(len(batches)))
    best_state=None;best_key=None;best_step=0;baseline=None
    rows=[];logs=[];train_seconds=0.
    def inspect(step):
        nonlocal best_state,best_key,best_step,baseline
        states=_capture_rng(device)
        folder=out/f'step_{step}';folder.mkdir(exist_ok=True)
        try:
            report=_evaluation(model,data['val'],folder,split='validation',
                               seed=VALIDATION_SEED,draws=validation_draws)
        finally:
            _restore_rng(states)
        if baseline is None:baseline=report
        eligible=(report['valid']>=baseline['valid']-validity_margin and
                  report['feasible']>=baseline['feasible']-support_margin)
        row=dict(step=step,eligible=eligible,train_seconds=train_seconds,**report)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'validation_curve.csv',index=False)
        print(variant.name,'VAL',row,flush=True)
        key=(report['relative_l2'],report['violations'],-report['feasible'])
        if eligible and (best_key is None or key<best_key):
            best_key=key;best_step=step
            best_state={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()}
        model.backbone.train();model.head.eval()
    inspect(0)
    for step in tqdm(range(1,steps+1),desc=variant.name,leave=False):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(batches)));i=next(order)
        start=perf_counter()
        b=batches[i].to(device)
        torch.manual_seed(seed+step)
        optim.zero_grad(set_to_none=True)
        # The rollout uses the same solver, integration budget, temperature
        # and noise realization as the teacher. Identity only matters for
        # the two coupled rollouts: the model remains permutation equivariant.
        args=b.q,b.goal,b.node_counts,b.edge_counts,b.inventory,b.slots
        noise=torch.randn((*b.slots.shape,model.backbone.noise_dim),device=device,dtype=b.q.dtype)
        z,mask=model.backbone.sample(*args,noise=noise,context_reconstruction=observer.mode)
        with torch.no_grad():
            initial,_=teacher.sample(*args,noise=noise,context_reconstruction=observer.mode)
        drift=((z-initial).square()*mask[...,None]).sum()/(mask.sum()*z.shape[-1]).clamp_min(1)
        context=relative_squared(observer.predict(z,mask),b.reverse_target)
        base=context.new_zeros(())
        if variant.ordinary_weight:
            base=joint_training_loss(model.backbone,model.head,b,settings=settings,
                    context=model.context,head_transform=model.head_transform).total
        loss=variant.context_weight*context+variant.trust_weight*drift+variant.ordinary_weight*base
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite trust loss at {step}')
        loss.backward();torch.nn.utils.clip_grad_norm_(params,settings.gradient_clip);optim.step()
        if device=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-start
        if step==1 or step%20==0:
            logs.append(dict(step=step,context_loss=float(context.detach()),
                             drift_rmse=float(drift.detach().sqrt()),base_loss=float(base.detach()),
                             total=float(loss.detach())))
        if step in set(checkpoints)|{steps}:
            inspect(step)
            pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    model.head.requires_grad_(True)
    model.save(out/'final_model.pkl')
    model.backbone.load_state_dict(best_state)
    model.save(out/'model.pkl')
    info=dict(variant=variant.name,observer=variant.observer,
        trust_weight=variant.trust_weight,context_weight=variant.context_weight,
        ordinary_weight=variant.ordinary_weight,learning_rate=variant.learning_rate,
        output_only=variant.output_only,steps=steps,selected_step=best_step,
        train_seconds=train_seconds,selected_validation=rows[[r['step'] for r in rows].index(best_step)])
    if test:info['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(info,indent=2))
    print('COMPLETE',variant.name,info,flush=True)
    if device=='mps':torch.mps.empty_cache()
    return info


def confirm_selected(path,cache,*,device='mps',workers=2,draws=3,filename='model.pkl',
                     output_name='confirmed'):
    """Run a declared finalist once on held-out conditions."""
    data=load_replay(cache)
    path=Path(path)
    out=path/output_name;out.mkdir(exist_ok=True)
    model=NodeField.load(path/filename,device=device)
    _worker_limits(model,workers)
    result=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED,draws=draws)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print(path.name,filename,result,flush=True)
    return result


def prepare_fresh_flow(arm,cache,output,*,head_steps=600,seed=5359,device='mps',workers=2):
    """Matched initialization: fresh real-node head plus fresh anchored flow.

    The fitted coordinate system, reverse map, point anchor, inventory and
    support are held fixed. This removes the mismatch of trying to train a
    field against a head previously adapted to another field's samples.
    """
    from nodefield.generation.conditional_flow import ConditionalFlowSet
    from nodefield.reconstruction.typed_graph_head import TypedGraphHead
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'model.pkl').exists():return out
    data=load_replay(cache)
    source=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(source,workers)
    old_head=source.head
    old_flow=source.backbone
    torch.manual_seed(seed)
    clean=TypedGraphHead(source.domain_adapter.node_dim,source.domain_adapter.condition_dim,
        hidden_dim=old_head.node.out_features,layers=len(old_head.transformer.layers),
        heads=old_head.transformer.layers[0].self_attn.num_heads,max_degree=old_head.max_degree,
        n_labels=old_head.n_labels,n_edge_types=old_head.n_edge_types,
        pair_distance_weight=old_head.pair_distance_weight,max_pair_distance=old_head.max_pair_distance).to(device)
    settings=replace(source.settings.training,head_steps=head_steps,node_steps=0,
        seed=seed,patience=None,restore_best=True,validation_interval=100,feasibility_learning=None)
    source.settings=replace(source.settings,training=settings)
    source.head=clean
    started=perf_counter()
    history=source.fit(lambda:(b.to(device) for b in data['batches']),
        validation_batches=lambda:(b.to(device) for b in data['validation_batches']),verbose=1)
    pd.DataFrame(history).to_csv(out/'clean_head_training.csv',index=False)
    torch.manual_seed(seed+1)
    new=ConditionalFlowSet(**old_flow.config).to(device)
    new.prior_mean.copy_(old_flow.prior_mean)
    new.prior_scale.copy_(old_flow.prior_scale)
    if hasattr(old_flow,'condition_projection'):
        new.condition_projection.copy_(old_flow.condition_projection)
    new.anchor_prior=deepcopy(old_flow.anchor_prior)
    source.backbone=new
    source.settings=replace(source.settings,training=replace(settings,head_steps=0,node_steps=800,
                           restore_best=False))
    source.save(out/'model.pkl')
    (out/'preparation.json').write_text(json.dumps(dict(source=str(arm),head_steps=head_steps,
        seed=seed,seconds=perf_counter()-started),indent=2))
    print('Fresh common flow/head ready',out,flush=True)
    return out


def adapt_saved_head(path,cache,*,filename='model.pkl',steps=400,seed=5360,
                     device='mps',workers=2,test=False,output_name='adapted'):
    """Adapt a finalist's head with fixed replay size and independent validation."""
    path=Path(path);out=path/output_name;out.mkdir(exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache)
    model=NodeField.load(path/filename,device=device)
    _worker_limits(model,workers)
    model.head.requires_grad_(True)
    model.settings=replace(model.settings,training=replace(model.settings.training,
        restore_best=True,validation_interval=100,patience=None))
    started=perf_counter()
    history=model.fit_head_on_samples(lambda:(b.to(device) for b in data['batches']),
        steps=steps,generated_fraction=.5,max_examples=min(2048,data['train_count']),
        validation_batches=lambda:(b.to(device) for b in data['validation_batches']),
        seed=seed,verbose=1)
    seconds=perf_counter()-started
    pd.DataFrame(history).to_csv(out/'training.csv',index=False)
    model.save(out/'model.pkl')
    report=dict(head_steps=steps,head_seconds=seconds,source=filename,
        validation=_evaluation(model,data['val'],out,split='validation',seed=VALIDATION_SEED))
    if test: report['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(path.name,'adaptation',report,flush=True)
    return report


def prepare_replay_cache(arm,cache,*,train_limit=None,workers=2,reuse=None,batch_size=128):
    """Recreate a saved representation's original train/dev/test split once.

    A prefix cache from the same model and protocol can be extended without
    repeating the feature extraction of its already encoded training rows.
    """
    from .abstract_anchor_refinement import _study_data
    from .reconstruction_supervision import replay_batches
    cache=Path(cache);cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists():return cache
    protocol,manifest,train,val,test=_study_data(arm,train_limit=train_limit)
    model=NodeField.load(Path(arm)/'model.pkl',device='cpu')
    _worker_limits(model,workers)
    reused=[]
    if reuse is not None:
        prior=load_replay(reuse)
        if prior['protocol']!=protocol or prior['manifest']['config']!=manifest['config']:
            raise ValueError('Cannot extend a cache from a different model or protocol')
        count=prior['train_count']
        if count>len(train) or count%batch_size:
            raise ValueError('Prefix cache must end at a complete batch')
        reused=prior['batches']
        valid=prior['validation_batches']
    else:
        count=0;valid=replay_batches(model,manifest,val,batch_size=batch_size)
    batches=reused+replay_batches(model,manifest,train[count:],batch_size=batch_size)
    pending=cache.with_suffix('.tmp')
    torch.save(dict(protocol=protocol,manifest=manifest,train_count=len(train),val=val,test=test,
                    batches=batches,validation_batches=valid),pending)
    pending.replace(cache)
    print('Prepared data cache',cache,'train',len(train),'validation',len(val),'test',len(test),flush=True)
    return cache


def paired_query_delta(baseline,candidate,*,metrics=('relative_l2','valid','feasible','violations'),
                       replicates=4000,seed=824):
    """Bootstrap matched query averages; draws within query stay clustered."""
    a=pd.read_csv(baseline);b=pd.read_csv(candidate)
    rows=[]
    rng=np.random.default_rng(seed)
    for metric in metrics:
        x=a.groupby('query')[metric].mean()
        y=b.groupby('query')[metric].mean()
        delta=(y-x).dropna()
        if len(delta)!=len(x) or len(delta)!=len(y):
            raise ValueError('Paired comparisons require aligned complete query metrics')
        values=delta.to_numpy(float)
        sampled=rng.integers(len(values),size=(replicates,len(values)))
        lo,hi=np.quantile(values[sampled].mean(1),[.025,.975])
        rows.append(dict(metric=metric,baseline=float(x.mean()),candidate=float(y.mean()),
                         difference=float(delta.mean()),lower=float(lo),upper=float(hi),
                         queries=len(x),draws=len(a),candidate_draws=len(b)))
    return pd.DataFrame(rows)


def validation_screen_summary(root):
    """List the prespecified fidelity/validity guardrail choices from saved curves."""
    root=Path(root);rows=[]
    for curve in sorted(root.rglob('validation_curve.csv')):
        d=pd.read_csv(curve)
        if d.empty:continue
        chosen=d[d.eligible].sort_values(['relative_l2','violations','feasible'],
                                         ascending=[True,True,False]).iloc[0]
        final=d.iloc[-1]
        adapted=curve.parent/'final_adapted'/'metrics.json'
        row=dict(variant=str(curve.parent.relative_to(root)),selected_step=int(chosen.step),
                 selected_l2=float(chosen.relative_l2),selected_valid=float(chosen.valid),
                 selected_feasible=float(chosen.feasible),final_step=int(final.step),
                 final_l2=float(final.relative_l2),final_valid=float(final.valid),
                 final_feasible=float(final.feasible),train_seconds=float(final.train_seconds))
        if adapted.exists():
            info=json.loads(adapted.read_text())['validation']
            row.update({f'adapted_{k}':info[k] for k in ('relative_l2','valid','feasible','violations')})
        rows.append(row)
    return pd.DataFrame(rows)
