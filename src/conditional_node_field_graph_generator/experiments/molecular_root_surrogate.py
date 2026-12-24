"""Differentiable reconstruction of the full raw root contribution.

A compressed additive block preserves a projected graph NSPPK sum exactly,
but not all hashed coordinates. Learn a decoder of each full raw root
vector from the compressed node representation, with an additional
whole-graph sum loss. At inference, differentiate the discrepancy between
the summed predicted raw roots and the *original* NSPPK query. No hidden
target graph enters the surrogate or the joint update.
"""
from __future__ import annotations
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class RootFeatureDecoder(nn.Module):
    def __init__(self,embedding_dim,indices,components,x_scale,x_min,hidden=256):
        super().__init__()
        ix=torch.as_tensor(indices,dtype=torch.long)
        P=torch.as_tensor(components,dtype=torch.float32)
        self.register_buffer("indices",ix);self.register_buffer("components",P)
        self.register_buffer("x_scale",torch.as_tensor(x_scale,dtype=torch.float32)[ix])
        self.register_buffer("x_min",torch.as_tensor(x_min,dtype=torch.float32)[ix])
        if P.shape[0]!=len(ix):raise ValueError("Root projection dimensions disagree.")
        self.residual=nn.Sequential(nn.Linear(embedding_dim,hidden),nn.GELU(),
                                   nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,P.shape[1]))
        # Begin at the ordinary linear reconstruction of the shared SVD.
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)

    def forward(self,x,*,linear_only=False):
        projected=(x.index_select(-1,self.indices)-self.x_min)/self.x_scale
        base=projected@self.components
        pred=F.relu(base if linear_only else base+self.residual(x))
        # The first coordinate of each unweighted raw root is a known 1.
        return torch.cat([torch.ones_like(pred[...,:1]),pred[...,1:]],-1)

def fit_root_surrogate(graph_generator,raw,train,*,steps=1500,batch_size=32,seed=914):
    if raw.root_bank is None:raise ValueError("Training root bank is required.")
    field=graph_generator.conditional_node_generator_model
    local=[z.toarray() for z in raw.node_rows(train)];n=np.asarray([len(z) for z in local],int);cap=field.model.number_of_rows_per_example
    offsets=np.r_[0,np.cumsum(n)];mask=np.arange(cap)[None]<n[:,None]
    x=field._build_padded_node_array(local,cap)
    x=field.x_scaler.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape).astype(np.float32)
    # Keep the high-dimensional training targets sparse on CPU; only batch
    # slices are densified. A random training-development subset is held out
    # from surrogate fitting (the actual molecular test is untouched).
    rng=np.random.default_rng(seed);perm=rng.permutation(len(train))
    dev=perm[:min(128,max(1,len(train)//10))];fit=perm[len(dev):]
    if not len(fit):raise ValueError("Need more than one training graph.")
    device=next(field.model.parameters()).device
    ix=np.arange(raw.local_dim,raw.local_dim+raw.root_dim)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=RootFeatureDecoder(x.shape[-1],ix,raw.node_kernel.root_svd.components_,field.x_scaler.scale_,field.x_scaler.min_).to(device)
    qtrain=raw.graph_rows(train)
    def batch(ids):
        xx=torch.as_tensor(x[ids],device=device)
        pp=torch.as_tensor(mask[ids],device=device)
        rr=np.zeros((len(ids),cap,raw.root_bank.shape[1]),np.float32)
        for j,i in enumerate(ids):rr[j,:n[i]]=raw.root_bank[offsets[i]:offsets[i+1]].toarray()
        root=torch.as_tensor(rr,device=device)
        q=torch.as_tensor(qtrain[ids].toarray().astype(np.float32),device=device)
        return xx,pp,root,q
    def loss(pred,root,mask,q):
        pred=pred*mask[...,None]
        node_error=(pred-root).square().sum(-1)/(root.square().sum(-1).clamp_min(1.))
        graph_error=(pred.sum(1)-q).square().sum(-1)/q.square().sum(-1).clamp_min(1.)
        return (node_error*mask).sum()/mask.sum().clamp_min(1)+graph_error.mean()
    def evaluate(linear=False):
        model.eval();root_errors=[];graph_errors=[]
        with torch.no_grad():
            for j in range(0,len(dev),batch_size):
                xx,pp,r,q=batch(dev[j:j+batch_size]);p=model(xx,linear_only=linear)*pp[...,None]
                root_errors.extend((p-r).norm(dim=-1)[pp].div(r.norm(dim=-1)[pp].clamp_min(1.)).cpu().numpy())
                graph_errors.extend((p.sum(1)-q).norm(dim=-1).div(q.norm(dim=-1).clamp_min(1.)).cpu().numpy())
        return dict(root_relative_l2=float(np.mean(root_errors)),graph_relative_l2=float(np.mean(graph_errors)))
    baseline=evaluate(linear=True);opt=torch.optim.AdamW(model.parameters(),lr=.0015);model.train();losses=[]
    for step in range(steps):
        ids=rng.choice(fit,batch_size,replace=True);xx,pp,r,q=batch(ids)
        err=loss(model(xx),r,pp,q)
        opt.zero_grad(set_to_none=True);err.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        losses.append(float(err.detach().cpu()))
        if (step+1)%500==0:print(f"Root surrogate {step+1}/{steps}, loss {np.mean(losses[-100:]):.4f}",flush=True)
    result=evaluate();print("Root surrogate heldout training-dev reconstruction",baseline,result,flush=True)
    return model.eval(),dict(linear=baseline,learned=result,first100=float(np.mean(losses[:100])),last100=float(np.mean(losses[-100:])))

class RootSumGuidance:
    """Gradient of full raw descriptor residual, with normalized strength."""
    def __init__(self,model,raw_q,strength=.3):
        self.model=model.eval();self.target=torch.as_tensor(raw_q,dtype=torch.float32)
        self.strength=float(strength)
    def __call__(self,x,condition,mask,base_score):
        if mask is None:raise ValueError("Root surrogate guidance requires predicted population mask.")
        target=self.target.to(x.device,dtype=x.dtype)
        predicted=(self.model(x)*mask[...,None]).sum(1)
        loss=(predicted-target).square().sum(1)/target.square().sum(1).clamp_min(1.)
        grad=torch.autograd.grad(loss.sum(),x,create_graph=False)[0]
        grad=grad.masked_fill(~mask[...,None],0.)
        # Normalize separately per graph to keep the explicit contribution
        # comparable with the learned score without arbitrary units.
        rms=lambda v:torch.sqrt(v.square().sum((1,2),keepdim=True)/(
              mask.sum(1)[:,None,None]*v.shape[-1]).clamp_min(1)+1e-12)
        guided=-self.strength*grad*rms(base_score.detach())/rms(grad).clamp_min(1e-6)
        return base_score+guided
