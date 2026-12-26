"""Calibrate context feedback on local counterfactual graph reconstructions.

A predictor can approximate realized descriptors across graphs while getting
local changes wrong. Train on paired latent perturbations and their *actual*
decoded descriptor differences, then evaluate whether learned correction
improves realized conditioning on independent requests.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from nodefield import NodeField
from nodefield.contracts import NodeProposal
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .abstract_anchor_refinement import _study_data
from .soft_graph_context_study import (ProposalContextObserver, _relative,
    head_probabilities, _correction_panel)


def _base_proposals(model,x,mask,q,a,d,e):
    plan=model.planner(q.cpu().numpy())
    nodes=x.cpu().numpy();a,d,e=(t.cpu().numpy() for t in (a,d,e))
    q=q.cpu().numpy();n=mask.sum(1).cpu().numpy()
    if not np.array_equal(n,plan.node_counts):
        raise ValueError("Counterfactuals must preserve the planned node count")
    probs=np.concatenate((1-e.sum(-1,keepdims=True),e),axis=-1)
    return [NodeProposal(nodes[i,:n[i]].copy(),a[i,:n[i]].copy(),d[i,:n[i]].copy(),
             probs[i,:n[i],:n[i]].copy(),int(n[i]),int(plan.edge_counts[i]),q[i].copy(),
             plan.inventory[i].copy() if plan.inventory is not None else np.array([int(n[i])]),
             None if plan.edge_inventory is None else plan.edge_inventory[i].copy())
            for i in range(len(q))]


def perturbation_pairs(model,base,*,examples,seed,workers=2,batch_size=96):
    """Generate random and context-directed perturbations around training samples."""
    rng=np.random.default_rng(seed)
    indices=rng.choice(len(base[0]),min(examples,len(base[0])),replace=False)
    pair_index=np.repeat(indices,3)
    kinds=np.tile(np.array([0,1,2]),len(indices))
    radii=rng.choice([.025,.05,.1,.2],len(pair_index))
    rows=[];retained=[]
    model.domain_adapter.workers=workers
    for start in range(0,len(pair_index),batch_size):
        idx=pair_index[start:start+batch_size]
        kind=kinds[start:start+batch_size]
        radius=torch.as_tensor(radii[start:start+batch_size],dtype=torch.float32,device=model.device)
        x,m,_,_,_,_,q=(t[idx].to(model.device) for t in base)
        # Actual query is only used to define a useful direction, not as a
        # target descriptor for the observer.
        variable=x.detach().requires_grad_(True)
        with torch.enable_grad():
            errors=_relative(model.context.predict(variable,m,q.shape[-1]),q)
            gradient=torch.autograd.grad(errors.sum(),variable)[0]
        noise=torch.as_tensor(rng.normal(size=x.shape),dtype=x.dtype,device=x.device)
        direction=torch.where(torch.as_tensor(kind==0,device=x.device)[:,None,None],noise,
                    torch.as_tensor(np.where(kind==1,-1.,1.),device=x.device,dtype=x.dtype)[:,None,None]*gradient)
        direction=direction*m[...,None]
        norm=(direction.square().sum((1,2))/(m.sum(1)*x.shape[-1])).sqrt().clamp_min(1e-8)
        z=(x+direction*(radius/norm)[:,None,None]).detach()
        with torch.no_grad():
            a,d,e=head_probabilities(model,z,m,q)
        proposals=_base_proposals(model,z,m,q,a,d,e)
        with FeasibilityRepair.resolve(model,0,None,seed+start,workers=workers) as decoder:
            candidates=decoder.decode_many(proposals)
        good=np.array([i for i,c in enumerate(candidates) if c is not None],dtype=int)
        if not len(good):continue
        y=model.domain_adapter.descriptor([candidates[i].graph for i in good])
        rows.append(tuple(t.detach().cpu()[good] for t in (z,m,a,d,e,q)))
        rows[-1]=(*rows[-1][:-1],torch.as_tensor(y),rows[-1][-1])
        retained.extend(idx[good])
        print("Counterfactual pairs",min(start+batch_size,len(pair_index)),"/",len(pair_index),flush=True)
    return np.asarray(retained),tuple(torch.cat([r[j] for r in rows]) for j in range(7))


def _losses(observer,pair,base,delta_weight):
    pred=observer(*pair[:5]);base_pred=observer(*base[:5])
    absolute=(_relative(pred,pair[5])+_relative(base_pred,base[5]))*.5
    delta_pred=pred-base_pred
    delta_true=pair[5]-base[5]
    # A fixed graph-size-relative scale keeps unchanged reconstructions in
    # the loss without an unstable division by a zero descriptor difference.
    delta=(delta_pred-delta_true).square().sum(1)/base[5].square().sum(1).clamp_min(1e-8)
    return absolute.mean()+delta_weight*delta.mean()


@torch.no_grad()
def audit_pairs(observer,base,pair):
    bp=observer(*base[:5]);pp=observer(*pair[:5])
    actual_before=_relative(base[5],base[6]).sqrt()
    actual_after=_relative(pair[5],pair[6]).sqrt()
    pred_before=_relative(bp,base[6]).sqrt()
    pred_after=_relative(pp,pair[6]).sqrt()
    actual=(actual_after-actual_before).cpu().numpy()
    pred=(pred_after-pred_before).cpu().numpy()
    changed=np.abs(actual)>1e-6
    delta=((pp-bp)-(pair[5]-base[5])).norm(dim=1)/base[5].norm(dim=1).clamp_min(1e-8)
    return dict(realized_l2=float(_relative(pp,pair[5]).sqrt().mean()),
                delta_error=float(delta.mean()),changed_fraction=float(changed.mean()),
                direction_accuracy=float((np.sign(actual[changed])==np.sign(pred[changed])).mean()) if changed.any() else None,
                correlation=float(np.corrcoef(actual,pred)[0,1]) if changed.any() else None)


def fit_paired(model,train_base,train_pair,val_base,val_pair,*,weight,seed,steps,device):
    torch.manual_seed(seed)
    net=ProposalContextObserver(model.domain_adapter.node_dim,model.domain_adapter.condition_dim,
        model.head.n_labels,model.head.n_edge_types,graph_aware=True).to(device)
    tr=tuple(t.to(device) for t in train_pair)
    base=tuple(t.to(device) for t in train_base)
    vb=tuple(t.to(device) for t in val_base);vp=tuple(t.to(device) for t in val_pair)
    net.fit_scaling(tr[0],tr[1],tr[5])
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    history=[];best=None;best_score=float("inf")
    for step in range(1,steps+1):
        i=torch.as_tensor(rng.integers(len(tr[0]),size=96),device=device)
        loss=_losses(net,[t[i] for t in tr],[t[i] for t in base],weight)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        if step%100==0 or step==steps:
            audit=audit_pairs(net,vb,vp)
            score=audit["realized_l2"]+audit["delta_error"] # common checkpoint metric
            if score<best_score:
                best_score=score;best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            row=dict(step=step,weight=weight,loss=float(loss.detach()),**audit)
            history.append(row);print("Local observer",row,flush=True)
    net.load_state_dict(best)
    return net.eval().requires_grad_(False),pd.DataFrame(history)


def local_calibration_study(arm,observed_cache,output,*,examples=512,steps=800,weights=(0.,1.,5.),
                            device="cpu",seed=3971,workers=2):
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    _,_,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/"model.pkl",device=device)
    model.head.eval().requires_grad_(False)
    training,development,heldout=torch.load(observed_cache,map_location="cpu",weights_only=True)
    cache=output/"counterfactuals.pt"
    if cache.exists():
        pairs=torch.load(cache,map_location="cpu",weights_only=False)
    else:
        pairs=[perturbation_pairs(model,data,examples=n,seed=seed+offset,workers=workers)
               for data,n,offset in ((training,examples,-17),(development,96,17),(heldout,64,18))]
        torch.save(pairs,cache)
    def aligned(base,p):
        indices,data=p
        return tuple(t[indices] for t in base),data
    (tb,tp),(vb,vp),(hb,hp)=[aligned(base,pair) for base,pair in zip((training,development,heldout),pairs)]
    (output/"protocol.json").write_text(json.dumps(dict(source=str(arm.resolve()),
        examples=examples,train_pairs=len(tp[0]),development_pairs=len(vp[0]),test_pairs=len(hp[0]),
        steps=steps,weights=list(weights),validation_seed=seed,test_seed=seed+1),indent=2))
    model.domain_adapter.workers=1
    observers={};audits=[]
    for weight in weights:
        name=f"local_{weight:g}"
        obs,hist=fit_paired(model,tb,tp,vb,vp,weight=weight,seed=seed-6,steps=steps,device=device)
        observers[name]=obs
        hist.to_csv(output/f"{name}_training.csv",index=False)
        torch.save(dict(config=obs.config,weights=obs.state_dict()),output/f"{name}.pt")
        for split,base,pair in (("validation",vb,vp),("test",hb,hp)):
            audits.append(dict(observer=name,split=split,
                               **audit_pairs(obs,tuple(t.to(device) for t in base),
                                             tuple(t.to(device) for t in pair))))
        pd.DataFrame(audits).to_csv(output/"observer_pair_audit.csv",index=False)
    options=[("uncorrected","original",0.),("default","original",0.)]
    options += [(f"{name}_{r:g}",name,r) for name in observers for r in (.05,.15,.30)]
    validation=_correction_panel(model,observers,val,seed=seed,draws=3,options=options,output=output,split="validation")
    control=validation[validation.arm=="default"].iloc[0]
    feasible=validation[validation.feasible>=max(0,control.feasible-.025)]
    best=feasible.sort_values(["relative_l2","violations"]).iloc[0].arm
    (output/"selected.json").write_text(json.dumps(dict(selected=best,baseline="default",support_margin=.025),indent=2))
    chosen=[v for v in options if v[0] in ("default","uncorrected",best)]
    return validation,_correction_panel(model,observers,test,seed=seed+1,draws=3,options=chosen,output=output,split="test")


def perturbation_audit(arm, observed_cache, counterfactual_cache, output, *, device="cpu", workers=2):
    """Measure actual versus predicted displacement and control repeated decoding."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(Path(arm)/"model.pkl",device=device)
    model.domain_adapter.workers=workers
    raw=torch.load(observed_cache,map_location="cpu",weights_only=True)
    pairs=torch.load(counterfactual_cache,map_location="cpu",weights_only=False)
    results=[]
    with torch.no_grad():
        for split,base,(ix,perturbed) in zip(("training","validation","test"),raw,pairs):
            b=[v[ix] for v in base]
            delta=((b[0]-perturbed[0]).square().sum((1,2))/(b[1].sum(1)*b[0].shape[-1])).sqrt()
            graph_delta=(b[5]-perturbed[5]).norm(dim=1)/b[5].norm(dim=1).clamp_min(1e-8)
            original=model.context.predict(b[0].to(device),b[1].to(device),b[5].shape[-1]).cpu()
            shifted=model.context.predict(perturbed[0].to(device),perturbed[1].to(device),b[5].shape[-1]).cpu()
            predicted_delta=(shifted-original).norm(dim=1)/b[5].norm(dim=1).clamp_min(1e-8)
            table=pd.DataFrame(dict(radius=np.round(delta.numpy(),3),actual_shift=graph_delta.numpy(),
                    predicted_shift=predicted_delta.numpy(),changed=graph_delta.numpy()>1e-6))
            table.to_csv(output/f"{split}_pairs.csv",index=False)
            agg=table.groupby("radius").agg(count=("changed","size"),
                actual_shift=("actual_shift","mean"),predicted_shift=("predicted_shift","mean"),
                changed=("changed","mean")).reset_index()
            results.append(agg.assign(split=split))
    table=pd.concat(results,ignore_index=True)
    table.to_csv(output/"perturbation_audit.csv",index=False)
    # Determinism check: re-decode exactly the same 96 recorded states.
    base=raw[1]
    x,m,a,d,e,y,q=(v[:96].to(device) for v in base)
    with torch.no_grad():a2,d2,e2=head_probabilities(model,x,m,q)
    for name,inputs in (("cached_soft",(a,d,e)),("recompute_soft",(a2,d2,e2))):
        proposals=_base_proposals(model,x,m,q,*inputs)
        with FeasibilityRepair.resolve(model,0,None,3971,workers=workers) as decoder:
            cs=decoder.decode_many(proposals)
        ix=[i for i,c in enumerate(cs) if c is not None]
        actual=torch.as_tensor(model.domain_adapter.descriptor([cs[i].graph for i in ix]))
        target=y[ix].cpu()
        delta=(actual-target).norm(dim=1)/target.norm(dim=1).clamp_min(1e-8)
        pd.DataFrame(dict(query=ix,actual_shift=delta.numpy())).to_csv(output/f"{name}.csv",index=False)
    return table


def decoder_boundary_audit(arm, observed_cache, counterfactual_cache, output):
    """Characterize near-tied learned edge odds without running the MILP again.

    Top-E unconstrained rank changes are a diagnostic, not a replacement for
    the connected, degree-aware discrete decoder. They help explain when
    a small latent change can move a different edge across its decision boundary.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(Path(arm)/"model.pkl",device="cpu")
    raw=torch.load(observed_cache,map_location="cpu",weights_only=True)
    pairs=torch.load(counterfactual_cache,map_location="cpu",weights_only=False)
    all_rows=[]
    for split,base,(ix,perturbed) in zip(("training","validation","test"),raw,pairs):
        mask=base[1][ix]
        planned=model.planner(base[-1][ix].numpy()).edge_counts
        rows=[]
        for k,i in enumerate(ix):
            n=int(mask[k].sum());ec=int(planned[k])
            u,v=np.triu_indices(n,1)
            if not 0<ec<len(u):continue
            raw_p=base[4][i,u,v].numpy();new_p=perturbed[4][k,u,v].numpy()
            def odds(p):
                return np.log(p.max(-1).clip(1e-8))-np.log((1-p.sum(-1)).clip(1e-8))
            a,b=odds(raw_p),odds(new_p)
            order=np.argsort(-a,kind="stable");changed=np.argsort(-b,kind="stable")
            margin=float(a[order[ec-1]]-a[order[ec]])
            movement=float(np.sqrt(np.mean((b-a)**2)))
            overlap=len(set(order[:ec])&set(changed[:ec]))/ec
            node_argmax=float((base[2][i,:n].argmax(-1)!=perturbed[2][k,:n].argmax(-1)).float().mean())
            dx=float((base[0][i,:n]-perturbed[0][k,:n]).square().mean().sqrt())
            actual=float((base[5][i]-perturbed[5][k]).norm()/base[5][i].norm().clamp_min(1e-8))
            rows.append(dict(split=split,radius=round(dx,3),boundary_margin=margin,odds_shift=movement,
                             rank_change=1-overlap,node_label_change=node_argmax,actual_shift=actual,
                             shift_exceeds_margin=movement>margin))
        all_rows.extend(rows)
    frame=pd.DataFrame(all_rows);frame.to_csv(output/"decoder_boundary_pairs.csv",index=False)
    table=frame.groupby(["split","radius"]).agg(pairs=("rank_change","size"),
        median_margin=("boundary_margin","median"),odds_shift=("odds_shift","mean"),
        rank_change=("rank_change","mean"),node_label_change=("node_label_change","mean"),
        exceeds_margin=("shift_exceeds_margin","mean"),actual_shift=("actual_shift","mean")).reset_index()
    table.to_csv(output/"decoder_boundary_audit.csv",index=False)
    return table
