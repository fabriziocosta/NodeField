"""Actual-descriptor feedback for conditional fields using training-only probes.

Candidate latent perturbations are cheap hypotheses; the graph decoder and
observable conditioning function verify them. A field may subsequently learn
the verified node-state corrections. No held-out reference graph, RDKit, or
ground-truth node correspondence is used to select the corrections.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from nodefield import NodeField
from nodefield.contracts import NodeProposal
from nodefield.context.context_reconstruction import ContextReconstruction
from nodefield.generation.feasibility_repair import FeasibilityRepair

from .conditioning_feedback_study import (
    VALIDATION_SEED, TEST_SEED, _worker_limits, _capture_rng, _restore_rng,
    _evaluation, load_replay, relative_squared,
)


def _unit_rms(shift,mask):
    shift=shift*mask[...,None]
    rmse=(shift.square().sum((1,2))/(mask.sum(1)*shift.shape[-1]).clamp_min(1)).sqrt()
    return shift/rmse[:,None,None].clamp_min(1e-10)


def _context_direction(observer,z,mask,target):
    with torch.enable_grad():
        x=z.detach().requires_grad_(True)
        loss=relative_squared(observer.predict(x,mask),target)
        return _unit_rms(-torch.autograd.grad(loss,x)[0].detach(),mask)


@torch.no_grad()
def _packets(model,batch,z,mask,raw,plan):
    a,d,p=model.head.predict(z if model.head_transform is None else model.head_transform(z),batch.q,mask)
    z,a,d,p=(v.detach().cpu().numpy() for v in (z,a,d,p))
    n=batch.node_counts.detach().cpu().numpy();e=batch.edge_counts.detach().cpu().numpy().astype(int)
    counts=batch.inventory.detach().cpu().numpy().astype(int)
    return [NodeProposal(z[i,:n[i]],a[i,:n[i]],d[i,:n[i]],p[i,:n[i],:n[i]],
                         int(n[i]),int(e[i]),raw[i],counts[i],
                         None if plan.edge_inventory is None else plan.edge_inventory[i])
            for i in range(len(raw))]


def _actual_scores(model,candidates,raw,variant_count,*,capture=False):
    indices=[i for i,c in enumerate(candidates) if c is not None]
    # Candidate layout: per variant, full batch of conditioning requests.
    distance=np.full(len(candidates),np.inf,dtype=np.float32)
    violations=np.full(len(candidates),np.inf,dtype=np.float32)
    gs=[candidates[i].graph for i in indices]
    realized=np.zeros((len(candidates),raw.shape[-1]),np.float32) if capture else None
    if gs:
        actual=model.domain_adapter.descriptor(gs)
        target=raw[np.asarray(indices)%len(raw)]
        if capture: realized[indices]=actual
        distance[indices]=np.linalg.norm(actual-target,axis=1)/np.maximum(np.linalg.norm(target,axis=1),1e-8)
        violations[indices]=model.ensure_feasibility().number_of_violations(gs)
    result=(distance.reshape(variant_count,len(raw)),violations.reshape(variant_count,len(raw)))
    return (*result,realized.reshape(variant_count,len(raw),-1)) if capture else result


def generate_experimental_targets(arm,cache,output,*,observers,examples=1024,
                                  shifts=(.05,.15,.3),draws=1,seed=6821,
                                  workers=2,device='mps',max_violation_increase=0.,
                                  capture_local=False,split='train'):
    """Build coupled counterfactual endpoints and measure realized graph errors.

    Each baseline, proxy-selected and actual-selected target has the *same*
    training condition and source noise. Candidate pools are identical across
    selection strategies, with baseline always admissible. The actual policy
    selects lower observed descriptor distance subject to an optional support
    guard. The proxy policy uses only an observer's predicted L2 instead.
    """
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'targets.pt').exists() and (not capture_local or (out/'local.pt').exists()):
        return pd.read_csv(out/'probe_summary.csv')
    start=perf_counter()
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.backbone.eval().requires_grad_(False);model.head.eval().requires_grad_(False)
    data=load_replay(cache)
    nets=torch.load(observers,map_location='cpu',weights_only=False)
    calibrated=ContextReconstruction(model.context.settings,nets['calibrated_relative'],
                                     local_dim=model.domain_adapter.local_dim).to(device)
    batches=[];seen=0
    if split not in ('train','validation'):raise ValueError('Choose train or validation')
    for b in data['batches' if split=='train' else 'validation_batches']:
        if seen>=examples:break
        batches.append(b)
        seen+=len(b.q)
    targets=[];rows=[];local=[]
    rng=torch.Generator(device='cpu').manual_seed(seed)
    offset=0
    for draw in range(draws):
        for cpu_batch in tqdm(batches,desc=f'Actual descriptor probes {draw+1}/{draws}'):
            b=cpu_batch.to(device)
            raw=cpu_batch.raw_condition.numpy()
            plan=model.planner.training_plan(raw,cpu_batch.node_counts.numpy(),cpu_batch.edge_counts.numpy())
            inferred=model.planner(raw)
            if not (np.array_equal(inferred.node_counts,plan.node_counts)
                    and np.array_equal(inferred.edge_counts,plan.edge_counts)):
                raise ValueError('Training-side counts do not match inference-side planned counts')
            noise=torch.randn((*b.slots.shape,model.backbone.noise_dim),generator=rng).to(device)
            with torch.no_grad():
                initial,mask=model.backbone.sample(b.q,b.goal,b.node_counts,b.edge_counts,b.inventory,b.slots,
                    noise=noise,context_reconstruction=model.context.mode)
            origin=model.context.correct(initial,mask,b.reverse_target)
            directions={'original':_context_direction(model.context,origin,mask,b.reverse_target),
                        'calibrated':_context_direction(calibrated,origin,mask,b.reverse_target),
                        'random':_unit_rms(torch.randn(origin.shape,generator=rng).to(device),mask)}
            states=[origin]
            names=['baseline']
            for key,direction in directions.items():
                radii=shifts if key!='random' else (shifts[len(shifts)//2],)
                for radius in radii:
                    states.append(origin+radius*direction);names.append(f'{key}+{radius:g}')
            # The negative direction tests a local surrogate's directional
            # agreement with the actual decoder, not just magnitude.
            states.append(origin-shifts[len(shifts)//2]*directions['calibrated'])
            names.append(f'calibrated-{shifts[len(shifts)//2]:g}')
            packets=[]
            proxies=[]
            with torch.no_grad():
                for z in states:
                    packets.extend(_packets(model,b,z,mask,raw,plan))
                    pred=calibrated.predict(z,mask)
                    errors=(pred-b.reverse_target).norm(dim=-1)/b.reverse_target.norm(dim=-1).clamp_min(1e-8)
                    proxies.append(errors.cpu().numpy())
            with FeasibilityRepair.resolve(model,0,None,seed,workers=workers) as repair:
                candidates=repair.decode_many(packets)
            measured=_actual_scores(model,candidates,raw,len(states),capture=capture_local)
            actual,violations=measured[:2];proxy=np.stack(proxies)
            if not np.isfinite(actual[0]).all():
                raise ValueError('Unexpected failed baseline decode in training probes')
            n=len(raw);idx=np.arange(n)
            eligibility=violations<=violations[0]+max_violation_increase
            eligible=np.where(eligibility,actual,np.inf)
            actual_selection=eligible.argmin(0)
            unconstrained_selection=actual.argmin(0)
            proxy_selection=proxy.argmin(0)
            stacked=torch.stack(states,dim=0)
            if capture_local:
                if not np.isfinite(actual).all():
                    raise ValueError('Local observer data must not contain incomplete decodes')
                local.append(dict(nodes=stacked.detach().cpu(),mask=mask.cpu(),
                                  actual=torch.from_numpy(measured[2]),target=cpu_batch.reverse_target,
                                  violations=torch.from_numpy(violations.copy()),names=names))
            batch_index=torch.arange(n,device=device)
            def chosen(selection):
                selected=stacked[torch.as_tensor(selection,device=device),batch_index]
                # Distill the shift into the raw endpoint rather than undoing
                # or duplicating the original deployed inference correction.
                return (initial+selected-origin).detach().cpu()
            targets.append(dict(batch=cpu_batch,noise=noise.cpu(),baseline=initial.detach().cpu(),
                actual=chosen(actual_selection),unconstrained=chosen(unconstrained_selection),
                proxy=chosen(proxy_selection)))
            for i in range(n):
                row=dict(query=offset+i,draw=draw,baseline_l2=float(actual[0,i]),
                         baseline_violations=float(violations[0,i]),
                         baseline_proxy=float(proxy[0,i]))
                for key,selection in (('actual',actual_selection),('unconstrained',unconstrained_selection),
                                      ('proxy',proxy_selection)):
                    j=selection[i]
                    row.update({f'{key}_l2':float(actual[j,i]),f'{key}_violations':float(violations[j,i]),
                                f'{key}_proxy':float(proxy[j,i]),f'{key}_choice':names[j]})
                rows.append(row)
            offset+=n
            pd.DataFrame(rows).to_csv(out/'probe_draws.csv',index=False)
    frame=pd.DataFrame(rows)
    result=[]
    for key in ('baseline','actual','unconstrained','proxy'):
        result.append(dict(policy=key,relative_l2=float(frame[key+'_l2'].mean()),
                      violations=float(frame[key+'_violations'].mean()),
                      improved=float((frame[key+'_l2']<frame.baseline_l2-1e-8).mean()),
                      same_or_better=float((frame[key+'_l2']<=frame.baseline_l2+1e-8).mean()),
                      proxy=float(frame[key+'_proxy'].mean()),proposals=len(frame)*len(names)))
    summary=pd.DataFrame(result)
    summary.to_csv(out/'probe_summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    pending=out/'targets.tmp'
    torch.save(targets,pending);pending.replace(out/'targets.pt')
    if capture_local:torch.save(local,out/'local.pt')
    (out/'protocol.json').write_text(json.dumps(dict(source=str(arm),examples=seen,draws=draws,
            shifts=shifts,seed=seed,workers=workers,variant_names=names,
            max_violation_increase=max_violation_increase,split=split,capture_local=capture_local,
            seconds=perf_counter()-start),indent=2))
    return summary


def learn_verified_shifts(arm,cache,targets,output,*,policy='actual',steps=600,
                          checkpoints=(50,100,200,400,600),seed=6822,
                          device='mps',workers=2,trust_weight=.5,learning_rate=2e-5,
                          output_only=False,validation_draws=3,test=False):
    """Distill actual verified endpoint changes using coupled source noise.

    The original endpoint is a trust target, preventing the optimization from
    turning a bounded proposal correction into unrestricted field drift.
    """
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache)
    examples=torch.load(targets,map_location='cpu',weights_only=False)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.head.eval().requires_grad_(False)
    if output_only:
        model.backbone.requires_grad_(False);model.backbone.output.requires_grad_(True)
    params=tuple(p for p in model.backbone.parameters() if p.requires_grad)
    optimizer=torch.optim.AdamW(params,lr=learning_rate)
    rng=np.random.default_rng(seed)
    order=iter(rng.permutation(len(examples)))
    rows=[];logs=[];best=None;best_step=0;best_key=None;baseline=None;train_seconds=0.
    def inspect(step):
        nonlocal best,best_key,best_step,baseline
        states=_capture_rng(device)
        folder=out/f'step_{step}';folder.mkdir(exist_ok=True)
        try:
            result=_evaluation(model,data['val'],folder,split='validation',
                               seed=VALIDATION_SEED,draws=validation_draws)
        finally:_restore_rng(states)
        if baseline is None:baseline=result
        eligible=(result['valid']>=baseline['valid']-.10 and result['feasible']>=baseline['feasible']-.05)
        row=dict(step=step,eligible=eligible,train_seconds=train_seconds,**result)
        rows.append(row);pd.DataFrame(rows).to_csv(out/'validation_curve.csv',index=False)
        print(policy,'VAL',row,flush=True)
        key=(result['relative_l2'],result['violations'],-result['feasible'])
        if eligible and (best_key is None or key<best_key):
            best_key=key;best_step=step
            best={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()}
        model.backbone.train();model.head.eval()
    inspect(0)
    for step in tqdm(range(1,steps+1),desc=f'Distill {policy}',leave=False):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(examples)));i=next(order)
        begin=perf_counter()
        row=examples[i];b=row['batch'].to(device)
        optimizer.zero_grad(set_to_none=True)
        z,mask=model.backbone.sample(b.q,b.goal,b.node_counts,b.edge_counts,b.inventory,b.slots,
                                        noise=row['noise'].to(device),context_reconstruction=model.context.mode)
        target=row[policy].to(device);original=row['baseline'].to(device)
        denominator=(mask.sum()*z.shape[-1]).clamp_min(1)
        reconstruction=((z-target).square()*mask[...,None]).sum()/denominator
        drift=((z-original).square()*mask[...,None]).sum()/denominator
        loss=reconstruction+trust_weight*drift
        loss.backward();torch.nn.utils.clip_grad_norm_(params,model.settings.training.gradient_clip);optimizer.step()
        if device=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-begin
        if step==1 or step%20==0:
            logs.append(dict(step=step,selected_rmse=float(reconstruction.detach().sqrt()),
                             drift_rmse=float(drift.detach().sqrt()),loss=float(loss.detach())))
        if step in set(checkpoints)|{steps}:
            inspect(step);pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    model.head.requires_grad_(True)
    model.save(out/'final_model.pkl')
    model.backbone.load_state_dict(best);model.save(out/'model.pkl')
    result=dict(policy=policy,steps=steps,selected_step=best_step,trust_weight=trust_weight,
                output_only=output_only,learning_rate=learning_rate,train_seconds=train_seconds,
                validation=rows[[r['step'] for r in rows].index(best_step)])
    if test:result['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE',policy,result,flush=True)
    if device=='mps':torch.mps.empty_cache()
    return result


def prepare_verified_decoder_targets(arm,targets,output,*,device='mps',workers=2,seed=6831):
    """Translate verified graph discoveries into direct decoder supervision.

    The selected graphs are decoded again from their cached perturbed
    endpoints. The actual descriptor is remeasured and the support guard
    reapplied, so a numerical perturbation tie cannot silently fabricate a
    verified improvement. Every training input is the identical *original*
    generated endpoint, not the improved endpoint or a reference embedding.
    """
    from nodefield.training.node_matching import align_node_sets
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    path=out/'head_targets.pt'
    if path.exists():return path
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.backbone.eval().requires_grad_(False);model.head.eval().requires_grad_(False)
    entries=torch.load(targets,map_location='cpu',weights_only=False)
    policies=('baseline','actual','proxy')
    dataset=[];report=[];offset=0
    for entry in tqdm(entries,desc='Verify oracle-selected decoder targets'):
        cpu=entry['batch'];b=cpu.to(device);raw=cpu.raw_condition.numpy()
        original=entry['baseline'].to(device);mask=b.mask
        origin=model.context.correct(original,mask,b.reverse_target)
        plan=model.planner.training_plan(raw,cpu.node_counts.numpy(),cpu.edge_counts.numpy())
        packets=[]
        for key in policies:
            z=origin+(entry[key].to(device)-original)
            packets.extend(_packets(model,b,z,mask,raw,plan))
        decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=workers)
        candidates=decoder.decode_many(packets)
        actual,violations=_actual_scores(model,candidates,raw,len(policies))
        if not np.isfinite(actual[0]).all():
            raise ValueError('Unable to verify original decoded head target')
        verified=(actual[1]<actual[0]-1e-8)&(violations[1]<=violations[0])
        proxy_verified=(violations[2]<=violations[0])&np.isfinite(actual[2])
        n=len(raw)
        observed=[]
        for j,key in enumerate(policies):
            labels=torch.zeros_like(cpu.labels);adj=torch.zeros_like(cpu.adjacency)
            for i in range(n):
                fallback=(key=='actual' and not verified[i]) or (key=='proxy' and not proxy_verified[i])
                variant=0 if fallback else j
                candidate=candidates[variant*n+i]
                if candidate is None:candidate=candidates[i]
                graph=candidate.graph
                for node,attrs in graph.nodes(data=True):
                    labels[i,int(node)]=model.domain_adapter.node_map[attrs['label']]
                for u,v,attrs in graph.edges(data=True):
                    kind=model.domain_adapter.edge_map[attrs['label']]
                    adj[i,int(u),int(v)]=adj[i,int(v),int(u)]=kind
            observed.append(replace(cpu,nodes=origin.detach().cpu(),labels=labels,adjacency=adj))
        # Both actual and proxy target policies use the same support guard;
        # the cached proxy winner falls back to baseline when rejected.
        # Matched conventional head adaptation control: known real graph
        # labels and edges, permutation-aligned to the same generated nodes.
        _,labels,adjacency=align_node_sets(origin.cpu(),cpu.nodes,cpu.labels,cpu.adjacency,
            cpu.slots,cpu.node_counts,model.settings.training.type_weight,target_groups=cpu.target_groups)
        aligned=replace(cpu,nodes=origin.detach().cpu(),labels=labels,adjacency=adjacency)
        dataset.append(dict(real=cpu,baseline=observed[0],actual=observed[1],proxy=observed[2],
                            aligned=aligned))
        for i in range(n):
            report.append(dict(query=offset+i,original_l2=float(actual[0,i]),
                actual_target_l2=float(actual[1 if verified[i] else 0,i]),
                proxy_target_l2=float(actual[2 if proxy_verified[i] else 0,i]),
                original_violations=float(violations[0,i]),
                actual_target_violations=float(violations[1 if verified[i] else 0,i]),
                proxy_target_violations=float(violations[2 if proxy_verified[i] else 0,i]),
                verified=bool(verified[i]),proxy_guard_passed=bool(proxy_verified[i])))
        offset+=n
        pd.DataFrame(report).to_csv(out/'verified_targets.csv',index=False)
    pending=path.with_suffix('.tmp')
    torch.save(dataset,pending);pending.replace(path)
    frame=pd.DataFrame(report)
    print('Verified decoder targets',frame.mean(numeric_only=True).to_dict(),flush=True)
    return path


def learn_verified_decoder(arm,cache,targets,output,*,policy,steps=400,seed=6832,
                           checkpoints=(100,200,400),device='mps',workers=2,
                           generated_fraction=.5,learning_rate=2e-4,
                           validation_draws=3,test=False):
    """Same frozen field, initial head, generated inputs and real-data fraction.

    Only the generated target graph changes: actual-verified, proxy-chosen,
    original-decoded self-imitation, or ordinary reference alignment. This
    is an outcome-verified training intervention, not extra inference search.
    """
    from nodefield.reconstruction.typed_graph_head import typed_loss
    from nodefield.training.head_adaptation import mixed_head_batches
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache);snapshots=torch.load(targets,map_location='cpu',weights_only=False)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.backbone.eval().requires_grad_(False);model.head.train().requires_grad_(True)
    params=tuple(model.head.parameters())
    opt=torch.optim.AdamW(params,lr=learning_rate)
    rng=np.random.default_rng(seed);order=iter(rng.permutation(len(snapshots)));epoch=0
    best=None;best_key=None;best_step=0;baseline=None
    rows=[];logs=[];train_seconds=0.
    def inspect(step):
        nonlocal best,best_key,best_step,baseline
        states=_capture_rng(device)
        folder=out/f'step_{step}';folder.mkdir(exist_ok=True)
        try:
            result=_evaluation(model,data['val'],folder,split='validation',
                               seed=VALIDATION_SEED,draws=validation_draws)
        finally:_restore_rng(states)
        if baseline is None:baseline=result
        eligible=(result['valid']>=baseline['valid']-.10 and
                  result['feasible']>=baseline['feasible']-.05)
        row=dict(step=step,eligible=eligible,train_seconds=train_seconds,**result)
        rows.append(row);pd.DataFrame(rows).to_csv(out/'validation_curve.csv',index=False)
        print('Oracle decoder',policy,'VAL',row,flush=True)
        key=(result['relative_l2'],result['violations'],-result['feasible'])
        if eligible and (best_key is None or key<best_key):
            best_key=key;best_step=step
            best={k:v.detach().cpu().clone() for k,v in model.head.state_dict().items()}
        model.head.train();model.backbone.eval()
    inspect(0)
    for step in tqdm(range(1,steps+1),desc=f'Oracle head {policy}',leave=False):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(snapshots)));i=next(order);epoch+=1
        start=perf_counter()
        row=snapshots[i]
        b=next(mixed_head_batches([row['real']],[row[policy]],generated_fraction,offset=epoch+i)).to(device)
        torch.manual_seed(seed+step)
        opt.zero_grad(set_to_none=True)
        z=b.nodes if model.head_transform is None else model.head_transform(b.nodes)
        loss=typed_loss(model.head,z,b.q,b.mask,b.labels,b.adjacency)
        loss.backward();torch.nn.utils.clip_grad_norm_(params,model.settings.training.gradient_clip);opt.step()
        if device=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-start
        if step==1 or step%20==0:logs.append(dict(step=step,loss=float(loss.detach())))
        if step in set(checkpoints)|{steps}:
            inspect(step);pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    model.save(out/'final_model.pkl')
    model.head.load_state_dict(best);model.save(out/'model.pkl')
    result=dict(policy=policy,steps=steps,seed=seed,generated_fraction=generated_fraction,
                selected_step=best_step,train_seconds=train_seconds,
                validation=rows[[r['step'] for r in rows].index(best_step)])
    if test:result['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE verified decoder',policy,result,flush=True)
    if device=='mps':torch.mps.empty_cache()
    return result


def graph_preference_scores(outputs,mask,labels,adjacency):
    """Relative log score of an observed graph under a symmetric typed head.

    Normalize by active node count so a changed bond contributes comparable
    weight on different graph sizes. This is a differentiable likelihood
    surrogate; the discrete MILP is never differentiated.
    """
    from torch.nn import functional as F
    atom,degree,edge,types,u,v=outputs[:6]
    valid=mask[:,u]&mask[:,v]
    target=adjacency[:,u,v]
    bonded=valid&(target>0)
    node_labels=torch.where(mask,labels,0)
    node_log=F.log_softmax(atom,-1).gather(-1,node_labels[...,None]).squeeze(-1)
    count=(adjacency>0).sum(-1).clamp(max=degree.shape[-1]-1)
    degree_log=F.log_softmax(degree,-1).gather(-1,count[...,None]).squeeze(-1)
    edge_log=torch.where(target>0,F.logsigmoid(edge),F.logsigmoid(-edge))
    type_index=torch.where(bonded,target-1,0).long()
    type_log=F.log_softmax(types,-1).gather(-1,type_index[...,None]).squeeze(-1)
    return ((node_log*mask).sum(1)+.25*(degree_log*mask).sum(1)+
            (edge_log*valid).sum(1)+(type_log*bonded).sum(1))/mask.sum(1).clamp_min(1)


def _head_trust(student,teacher,mask):
    from torch.nn import functional as F
    a,d,e,t,u,v=student[:6];ra,rd,re,rt=teacher[:4]
    active=mask[:,u]&mask[:,v]
    def categorical(new,old):
        logp=F.log_softmax(new,-1);logq=F.log_softmax(old,-1)
        return (logq.exp()*(logq-logp)).sum(-1)
    def mean(x,m):
        return (x*m).sum()/m.sum().clamp_min(1)
    edge_kl=(F.binary_cross_entropy_with_logits(e,re.sigmoid(),reduction='none')
             -F.binary_cross_entropy_with_logits(re,re.sigmoid(),reduction='none'))
    return (mean(categorical(a,ra),mask)+mean(categorical(d,rd),mask)+
            mean(edge_kl,active)+mean(categorical(t,rt),active))


def preference_decoder_study(arm,cache,targets,output,*,policy,steps=400,seed=6832,
                            checkpoints=(100,200,400),device='mps',workers=2,
                            preference_ratio=.3,trust_weight=1.,temperature=.1,
                            learning_rate=2e-4,validation_draws=3,test=False):
    """Prefer verified graph discoveries without forcing complete pseudo-labels.

    The ordinary head objective retains a 50:50 mix of real-node training
    examples and conventionally aligned generated embeddings. An actual
    or proxy preference compares two graph log scores at identical z and
    q, using the frozen original head's score difference as the reference.
    Its contribution is gradient-balanced relative to imitation plus KL.
    A trust-only arm uses the same KL and real imitation, no preference.
    """
    from torch.nn import functional as F
    from nodefield.reconstruction.typed_graph_head import typed_loss
    from nodefield.training.head_adaptation import mixed_head_batches
    from .conditioning_feedback_study import gradient_ratio
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    data=load_replay(cache);snapshots=torch.load(targets,map_location='cpu',weights_only=False)
    table=pd.read_csv(Path(targets).parent/'verified_targets.csv')
    root=Path(targets).parent.parent
    probe_path=root/'probes'/'probe_draws.csv'
    if not probe_path.exists():probe_path=root/'train_probes'/'probe_draws.csv'
    probe=pd.read_csv(probe_path)
    if len(table)!=len(probe) or not np.array_equal(table['query'],probe['query']):
        raise ValueError('Preference weights must align to verified training probes')
    weights={}
    actual=np.maximum(0.,table.original_l2.to_numpy()-table.actual_target_l2.to_numpy())
    proxy=np.maximum(0.,probe.baseline_proxy.to_numpy()-probe.proxy_proxy.to_numpy())*table.proxy_guard_passed.to_numpy(bool)
    for key,value in (('actual',actual),('proxy',proxy)):
        nonzero=value[value>0]
        mean=float(nonzero.mean()) if len(nonzero) else 1.
        weights[key]=torch.as_tensor(np.clip(value/mean,0.,3.),dtype=torch.float32)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    model.backbone.eval().requires_grad_(False)
    teacher=deepcopy(model.head).eval().requires_grad_(False)
    model.head.train().requires_grad_(True)
    params=tuple(model.head.parameters());optimizer=torch.optim.AdamW(params,lr=learning_rate)
    rng=np.random.default_rng(seed);order=iter(rng.permutation(len(snapshots)));epoch=0
    offsets=np.cumsum([0]+[len(x['real'].q) for x in snapshots])
    reference=[]
    if policy not in ('trust','actual','proxy'):raise ValueError('Unknown preference policy')
    # Precompute original decoder logits and pair score differences once.
    for row in snapshots:
        b=row['baseline'].to(device)
        z=b.nodes if model.head_transform is None else model.head_transform(b.nodes)
        with torch.no_grad():outs=teacher.forward_upper(z,b.q,b.mask)
        reference.append(tuple(x.detach().cpu() for x in outs))
    del teacher
    best=None;best_key=None;best_step=0;baseline=None
    rows=[];logs=[];scale=None;train_seconds=0.
    def inspect(step):
        nonlocal best,best_key,best_step,baseline
        states=_capture_rng(device)
        folder=out/f'step_{step}';folder.mkdir(exist_ok=True)
        try:
            result=_evaluation(model,data['val'],folder,split='validation',
                               seed=VALIDATION_SEED,draws=validation_draws)
        finally:_restore_rng(states)
        if baseline is None:baseline=result
        eligible=(result['valid']>=baseline['valid']-.10 and result['feasible']>=baseline['feasible']-.05)
        row=dict(step=step,eligible=eligible,train_seconds=train_seconds,**result)
        rows.append(row);pd.DataFrame(rows).to_csv(out/'validation_curve.csv',index=False)
        print('Preference',policy,'VAL',row,flush=True)
        key=(result['relative_l2'],result['violations'],-result['feasible'])
        if eligible and (best_key is None or key<best_key):
            best_key=key;best_step=step
            best={k:v.detach().cpu().clone() for k,v in model.head.state_dict().items()}
        model.head.train();model.backbone.eval()
    inspect(0)
    for step in tqdm(range(1,steps+1),desc=f'Preference head {policy}',leave=False):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(snapshots)));i=next(order);epoch+=1
        begin=perf_counter()
        row=snapshots[i]
        mix=next(mixed_head_batches([row['real']],[row['aligned']],.5,offset=epoch+i)).to(device)
        b=row['baseline'].to(device)
        torch.manual_seed(seed+step)
        optimizer.zero_grad(set_to_none=True)
        z=mix.nodes if model.head_transform is None else model.head_transform(mix.nodes)
        imitation=typed_loss(model.head,z,mix.q,mix.mask,mix.labels,mix.adjacency)
        # Deterministic logits for preference comparisons; ordinary imitation
        # still sees the same training-time dropout as matched adaptation.
        model.head.eval()
        z=b.nodes if model.head_transform is None else model.head_transform(b.nodes)
        student=model.head.forward_upper(z,b.q,b.mask)
        ref=tuple(x.to(device) for x in reference[i])
        trust=_head_trust(student,ref,b.mask)
        base=imitation+trust_weight*trust
        preference=base.new_zeros(())
        loss=base;diagnostic={}
        if policy!='trust':
            selected=row[policy].to(device)
            score_new=graph_preference_scores(student,b.mask,selected.labels,selected.adjacency)
            score_old=graph_preference_scores(student,b.mask,b.labels,b.adjacency)
            reference_delta=(graph_preference_scores(ref,b.mask,selected.labels,selected.adjacency)
                             -graph_preference_scores(ref,b.mask,b.labels,b.adjacency))
            margin=(score_new-score_old-reference_delta)/temperature
            weight=weights[policy][offsets[i]:offsets[i+1]].to(device)
            preference=(F.softplus(-margin)*weight).sum()/weight.sum().clamp_min(1)
            if scale is None or step%20==0:
                c,base_norm,aux_norm,cosine=gradient_ratio(base,preference,params,preference_ratio,maximum=10.)
                scale=c if scale is None else .75*scale+.25*c
                diagnostic=dict(base_gradient=base_norm,preference_gradient=aux_norm,cosine=cosine)
            loss=base+scale*preference
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,model.settings.training.gradient_clip);optimizer.step()
        model.head.train()
        if device=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-begin
        if step==1 or step%20==0:
            logs.append(dict(step=step,imitation=float(imitation.detach()),trust=float(trust.detach()),
                             preference=float(preference.detach()),weight=scale or 0.,total=float(loss.detach()),
                             **diagnostic))
        if step in set(checkpoints)|{steps}:
            inspect(step);pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    model.save(out/'final_model.pkl');model.head.load_state_dict(best);model.save(out/'model.pkl')
    result=dict(policy=policy,steps=steps,seed=seed,preference_ratio=preference_ratio,
                trust_weight=trust_weight,temperature=temperature,selected_step=best_step,
                train_seconds=train_seconds,validation=rows[[r['step'] for r in rows].index(best_step)])
    if test:result['test']=_evaluation(model,data['test'],out,split='test',seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE preference',policy,result,flush=True)
    if device=='mps':torch.mps.empty_cache()
    return result
