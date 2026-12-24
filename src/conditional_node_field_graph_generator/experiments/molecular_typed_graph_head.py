"""Conditioned equivariant typed graph reconstruction from a set of node vectors.

A joint transformer sees every node vector and the original raw NSPPK vector.
Separate edge-existence and bond-type heads model topology and bond semantics
without conflating rare bonds with the much larger absent-pair class. Train
on clean node embeddings or proposal-aligned corruptions. All counts and
chemical constraints used at inference are inferred from the query.
"""
from __future__ import annotations
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import MaxAbsScaler
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS

from conditional_node_field_graph_generator.typed_graph_head import (
    TypedGraphHead as _TypedGraphHead, typed_loss,typed_loss_dense,
)

class TypedGraphHead(_TypedGraphHead):
    """Legacy molecular node-label defaults on the common graph head."""
    def __init__(self,node_dim,condition_dim,hidden_dim=96,layers=3,heads=4,max_degree=6,n_labels=len(ELEMENTS)):
        super().__init__(node_dim,condition_dim,hidden_dim,layers,heads,max_degree,n_labels,3)

def prepare_training(graph_generator,proposal,raw_features,cases,graphs,seed=914,
                     joint_score_model=None,refined_steps=(),additive_indices=None):
    f=graph_generator.conditional_node_generator_model
    raw,cond=graph_generator.encode(graphs);cap=f.model.number_of_rows_per_example
    n=np.asarray(cond.node_counts,int);x=f._build_padded_node_array(raw,cap)
    x,c=f._transform_data(x,f._compose_condition_array(cond));x=x.astype(np.float32);c=c.astype(np.float32)
    mask=np.arange(cap)[None]<n[:,None]
    q_raw=raw_features.graph_rows(cases)
    q_scale=MaxAbsScaler().fit(q_raw)
    q=q_scale.transform(q_raw).toarray().astype(np.float32)
    device=next(f.model.parameters()).device;rng=torch.Generator().manual_seed(seed)
    proposed=[];refined={s:[] for s in refined_steps}
    for start in range(0,len(x),128):
        sl=slice(start,start+128)
        cb=torch.as_tensor(c[sl],device=device)
        z=proposal.sample(cb,n[sl],capacity=cap,generator=rng)
        proposed.append(z.embeddings.detach().cpu().numpy())
        if refined_steps:
            opts={}
            if additive_indices is not None:
                ix=np.asarray(additive_indices,int)
                # Exact sum in training coordinates. This is the same
                # additive condition that will be derived from the original
                # graph descriptor at inference.
                goal=(x[sl][:,:,ix]*mask[sl][...,None]).sum(1)
                opts=dict(additive_feature_indices=ix,additive_sum_target=goal)
            for steps in refined_steps:
                generated=f.model.generate(cb,total_steps=steps,initial_embeddings=z.embeddings,
                    initial_node_mask=z.presence_mask,refinement_step_size=.01,
                    joint_score_model=joint_score_model,**opts)
                refined[steps].append(generated.detach().cpu().numpy())
    proposals=[np.concatenate(proposed)]+[np.concatenate(refined[s]) for s in refined_steps]
    aligned=[];all_labels=[];all_adj=[]
    for proposed in proposals:
        xa=np.zeros_like(x);labels=np.zeros(mask.shape,np.int64);adj=np.zeros((len(x),cap,cap),np.int64)
        for i,count in enumerate(n):
            cost=((proposed[i,:count,None]-x[i,None,:count])**2).mean(-1)
            row,col=linear_sum_assignment(cost);perm=col[np.argsort(row)]
            xa[i,:count]=x[i,perm];labels[i,:count]=cases[i].atoms[perm]
            adj[i,:count,:count]=cases[i].adjacency[np.ix_(perm,perm)]
        aligned.append(xa);all_labels.append(labels);all_adj.append(adj)
    k=len(proposals)
    return tuple(torch.as_tensor(t) for t in (np.concatenate(aligned),np.concatenate(proposals),
        np.tile(q,(k,1)),np.tile(mask,(k,1)),np.concatenate(all_labels),np.concatenate(all_adj))),q_scale

def fit_typed_decoder(training,*,device,steps=1500,batch_size=64,seed=914,proposal_fraction=.0,hidden_dim=96,layers=3):
    x,z,q,p,a,adj=training
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=TypedGraphHead(x.shape[-1],q.shape[-1],hidden_dim,layers).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015)
    rng=torch.Generator().manual_seed(seed+1);torch.manual_seed(seed+2)
    losses=[];model.train()
    for step in range(steps):
        ix=torch.randint(len(x),(batch_size,),generator=rng)
        clean=x[ix].to(device);proposal=z[ix].to(device);qb=q[ix].to(device)
        mask=p[ix].to(device);atoms=a[ix].to(device);edges=adj[ix].to(device)
        mix=(torch.rand((len(ix),1,1),generator=rng)<proposal_fraction).to(device)
        t=(.2+.8*torch.rand((len(ix),1,1),generator=rng)).to(device)
        noise=.035*torch.randn_like(clean)
        inp=torch.where(mix,clean+t*(proposal-clean)+noise,clean+noise)
        loss=typed_loss(model,inp,qb,mask,atoms,edges)
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step+1)%500==0:print(f"Typed decoder {proposal_fraction:.2f}: {step+1}/{steps}, loss {np.mean(losses[-100:]):.4f}",flush=True)
    return model.eval(),losses

def predict_typed(model,q_scale,batch,field,q_raw):
    """Run typed decoder on the exact same generated node set as another head."""
    mask=np.asarray(batch.node_presence_mask,bool)
    x=np.zeros((*mask.shape,model.node_dim),np.float32)
    for i,m in enumerate(mask):
        if m.any():x[i,m]=field.x_scaler.transform(np.asarray(batch.node_embeddings_list[i])).astype(np.float32)
    q=q_scale.transform(q_raw).astype(np.float32)
    device=next(model.parameters()).device
    # Each batch supplied here has a learned, positive population.
    if not mask.any(1).all():raise ValueError("Typed head requires a nonempty predicted population.")
    out=model.predict(torch.as_tensor(x,device=device),torch.as_tensor(q,device=device),torch.as_tensor(mask,device=device))
    return tuple(t.detach().cpu().numpy() for t in out)
