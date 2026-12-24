"""Proposal-aware joint conditional refinement for NodeField.

The refinement field sees the SAME original graph conditioning as the
sequential transformer. Train it on actual proposal errors and ordinary
Gaussian corruptions, rather than Gaussian corruption alone. A Hungarian
alignment supplies permutation-invariant training pairs. No target graph
or target-derived node embedding is supplied at inference.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule

def aligned_clean(clean,proposal,presence):
    """Match clean node vectors to generated slots, excluding padding."""
    clean=np.asarray(clean);proposal=np.asarray(proposal);presence=np.asarray(presence,bool)
    if clean.shape!=proposal.shape or clean.shape[:2]!=presence.shape:
        raise ValueError("Alignment arrays must have matching batch and node shape.")
    out=np.zeros_like(clean)
    for i,m in enumerate(presence):
        x=proposal[i,m];y=clean[i,m]
        cost=((x[:,None]-y[None,:])**2).mean(-1)
        row,col=linear_sum_assignment(cost)
        active=np.flatnonzero(m);out[i,active[row]]=y[col]
    return out

def project_sum_tangent(values,mask,indices):
    """Project an update onto the tangent of the active-node additive sum."""
    ix=torch.as_tensor(indices,device=values.device,dtype=torch.long)
    v=values.index_select(-1,ix)
    mean=v.masked_fill(~mask[...,None],0.).sum(1)/mask.sum(1,keepdim=True)
    result=values.clone()
    result[...,ix]=v-mean[:,None,:]*mask[...,None]
    return torch.where(mask[...,None],result,0.)


def fit_proposal_aware_joint_field(graph_generator,proposal,graphs,*,steps=1500,batch_size=64,seed=17,
                                   sigma=.2,proposal_fraction=.75,learning_rate=.001,normalize_node_inputs=False,
                                   proposal_draws=1,additive_indices=None):
    """Fit a separate stationary conditional energy in the existing scaled coordinates.

    For proposal corruptions, interpolate along the error between a fresh
    sampled set and its matched training set, and regress the denoising
    direction. Gaussian corruptions provide a local regularizer. The
    proposal-trained target is a denoising direction, not a claim of exact
    score matching for the non-Gaussian corruption distribution.
    The original field, semantic heads, proposal and scalers remain frozen.
    """
    if steps<1 or batch_size<1 or sigma<=0 or not 0<=proposal_fraction<=1 or proposal_draws<1:
        raise ValueError("Invalid refinement training parameters.")
    f=graph_generator.conditional_node_generator_model;f._require_proposal_compatible()
    raw,conditioning=graph_generator.encode(graphs)
    capacity=f.model.number_of_rows_per_example
    n=np.asarray(conditioning.node_counts,int)
    x=f._build_padded_node_array(raw,capacity)
    c=f._compose_condition_array(conditioning);x,c=f._transform_data(x,c)
    p=np.arange(capacity)[None]<n[:,None]
    dev=next(f.model.parameters()).device
    rng=torch.Generator().manual_seed(seed+1)
    proposed=[];clean=[];conditions=[];masks=[]
    x=x.astype(np.float32);c=c.astype(np.float32)
    start=time.perf_counter()
    for _ in range(proposal_draws):
        chunks=[]
        for i in range(0,len(x),max(128,batch_size)):
            j=slice(i,i+max(128,batch_size))
            z=proposal.sample(torch.as_tensor(c[j],device=dev),n[j],capacity=capacity,generator=rng)
            chunks.append(z.embeddings.detach().cpu().numpy())
        z=np.concatenate(chunks);a=aligned_clean(x,z,p)
        if additive_indices is not None:
            ix=np.asarray(additive_indices,int)
            # Both endpoints lie on the exact training-condition sum plane.
            # Alignment is permutation-invariant and the clean sum follows
            # from the original graph descriptor, not a query-time label.
            delta=((a[:,:,ix]-z[:,:,ix])*p[...,None]).sum(1)/p.sum(1)[:,None]
            z=z.copy();z[:,:,ix]+=delta[:,None]*p[...,None]
        proposed.append(z);clean.append(a);conditions.append(c);masks.append(p)
    z=torch.as_tensor(np.concatenate(proposed));x=torch.as_tensor(np.concatenate(clean))
    c=torch.as_tensor(np.concatenate(conditions));p=torch.as_tensor(np.concatenate(masks))
    print(f"Aligned {len(x):,} training proposals in {time.perf_counter()-start:.1f}s",flush=True)
    # New model uses identical feature/scaler dimensions and an optional
    # absolute-coordinate input encoder. Copy all compatible learned weights.
    config=dict(f.model.hparams);config["normalize_node_inputs"]=normalize_node_inputs
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=ConditionalNodeFieldModule(**config)
    state=model.state_dict();source=f.model.state_dict()
    model.load_state_dict({k:v for k,v in source.items() if k in state and state[k].shape==v.shape},strict=False)
    model=model.to(device=dev,dtype=torch.float32)
    model.register_buffer("proposal_scaler_signature",f._proposal_scaler_signature().clone().to(dev))
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    losses=[];model.train()
    torch.manual_seed(seed+2);rr=torch.Generator().manual_seed(seed+3)
    for step in range(steps):
        idx=torch.randint(len(x),(batch_size,),generator=rr)
        clean_b=x[idx].to(dev);proposal_b=z[idx].to(dev);condition=c[idx].to(dev);mask=p[idx].to(dev)
        mix=(torch.rand((len(idx),1,1),generator=rr)<proposal_fraction).to(dev)
        fraction=(.2+.8*torch.rand((len(idx),1,1),generator=rr)).to(dev)
        eps=torch.randn_like(clean_b);jitter=torch.randn_like(clean_b)
        if additive_indices is not None:
            eps=project_sum_tangent(eps,mask,additive_indices)
            jitter=project_sum_tangent(jitter,mask,additive_indices)
        gaussian=clean_b+sigma*eps
        interp=clean_b+fraction*(proposal_b-clean_b)+.025*jitter
        corrupt=torch.where(mix,interp,gaussian)
        corrupt=torch.where(mask[...,None],corrupt,0.).detach().requires_grad_(True)
        wanted=(clean_b-corrupt.detach())/(sigma*sigma)
        score,_,_=model._compute_score_field(corrupt,condition,node_mask=mask,create_graph=True)
        if additive_indices is not None:
            score=project_sum_tangent(score,mask,additive_indices)
            wanted=project_sum_tangent(wanted,mask,additive_indices)
        loss=((sigma*(score-wanted)).square()*mask[...,None]).sum()/(mask.sum()*score.shape[-1]).clamp_min(1)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step+1)%500==0:print(f"Proposal-aware joint field {step+1}/{steps}, denoising loss {np.mean(losses[-100:]):.4f}",flush=True)
    model.eval()
    return model,losses
