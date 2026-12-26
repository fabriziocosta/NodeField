"""Domain-neutral conditional node-set backbone and masked training primitives."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

def slot_labels(counts,capacity):
    out=np.zeros((len(counts),capacity),np.int64)
    for i,c in enumerate(counts):
        t=np.repeat(np.arange(len(c)),np.asarray(c,dtype=int))
        if len(t)>capacity:raise ValueError("Inventory outside capacity")
        out[i,:len(t)]=t
    return out

def project_root_sum(z,mask,goal,local_dim):
    """Optional exact affine sum constraint on trailing coordinates.

    A missing goal means only mask inactive slots; no graph descriptor or
    additive identity is assumed by this helper. When supplied, the goal is
    a caller-provided sum in the same coordinates as the generated rows.
    """
    m=mask[...,None].to(z.dtype)
    if goal is None or local_dim==z.shape[-1]:return z*m
    n=m.sum(1).clamp_min(1.)
    local=z[...,:local_dim]*m
    root=z[...,local_dim:]*m
    root=(root+(goal-root.sum(1))[:,None,:]/n[:,None,:])*m
    return torch.cat((local,root),dim=-1)

class ConditionalJointSet(nn.Module):
    """Learn an unordered conditional set of jointly interacting node slots.

    The condition is an arbitrary vector. N/E and optional type-count priors
    are supplied by the domain adapter, not inferred by this backbone.
    local_dim=None disables the trailing additive-coordinate constraint.
    Explicit local_dim<node_dim retains the historical sum-projection layout
    and requires a goal of node_dim-local_dim coordinates at forward time.
    The legacy state-dict name `atom` is a generic slot-type embedding.
    """
    def __init__(self,q_dim,node_dim,local_dim=None,capacity=20,width=128,
                 layers=3,heads=4,dropout=.08,n_types=1,context_reconstruction=None,condition_projection_dim=None):
        super().__init__()
        local_dim=node_dim if local_dim is None else local_dim
        if not 0<=local_dim<=node_dim:raise ValueError("local_dim must be within node dimensions")
        from nodefield.context.context_reconstruction import context_mode
        self.context_reconstruction=context_mode(context_reconstruction,node_dim-local_dim)
        self.node_dim=node_dim
        self.config=dict(q_dim=q_dim,node_dim=node_dim,local_dim=local_dim,capacity=capacity,width=width,
            layers=layers,heads=heads,dropout=dropout,n_types=n_types,context_reconstruction=self.context_reconstruction,condition_projection_dim=condition_projection_dim)
        self.local_dim=local_dim;self.capacity=capacity;self.n_types=n_types
        from .condition_projection import initialize_condition_projection
        projected_dim=initialize_condition_projection(self,q_dim,condition_projection_dim)
        self.condition=nn.Sequential(nn.Linear(projected_dim+node_dim-local_dim+n_types+2,width*2),
                                     nn.LayerNorm(width*2),nn.GELU(),nn.Linear(width*2,width))
        self.slot=nn.Parameter(torch.randn(capacity,width)*.08)
        self.atom=nn.Embedding(n_types,width)
        self.context_norm=nn.LayerNorm(width)
        layer=nn.TransformerEncoderLayer(width,heads,2*width,dropout=dropout,
            activation='gelu',batch_first=True,norm_first=True)
        self.self_attention=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,node_dim))
        nn.init.normal_(self.output[-1].weight,std=.02);nn.init.zeros_(self.output[-1].bias)

    def forward(self,q,goal,n,e,counts,slots,*,context_reconstruction=None):
        # Callers may supply only the active batch width. The learned slot
        # coordinates and condition normalization remain those of the model's
        # capacity, so cropping masks is exact in deterministic inference.
        active_width=slots.shape[1]
        if active_width>self.capacity:raise ValueError("Slots exceed model capacity.")
        n_float=n.to(q.dtype);mask=torch.arange(active_width,device=q.device)[None]<n[:,None]
        additive_dim=self.config["node_dim"]-self.local_dim
        if goal is None:
            if additive_dim:raise ValueError("A sum-constrained backbone requires its additive goal")
            goal=q.new_zeros((len(q),0))
        if goal.shape!=(len(q),additive_dim):raise ValueError("Additive goal shape does not match configured coordinates")
        from .condition_projection import project_condition
        c=torch.cat((project_condition(self,q),goal/n_float[:,None],counts/n_float[:,None],
                     n_float[:,None]/self.capacity,e[:,None]/(2*self.capacity)),dim=-1)
        h=self.context_norm(self.slot[None,:active_width]+self.atom(slots)+self.condition(c)[:,None])
        h=self.self_attention(h,src_key_padding_mask=~mask)
        z=self.output(h)
        from nodefield.context.context_reconstruction import context_mode
        mode=context_mode(self.context_reconstruction if context_reconstruction is None else context_reconstruction,additive_dim)
        if mode=='sum' and not additive_dim:
            raise ValueError('Exact sum requires an additive coordinate subspace')
        # Learned reverse modes use the ordinary differentiable node output
        # plus their auxiliary training loss; correction is performed at
        # inference by the selected ContextReconstruction object.
        return project_root_sum(z,mask,goal if mode=='sum' else None,self.local_dim),mask

def graph_balanced_mse(x,y,mask):
    return (((x-y).square().mean(-1)*mask).sum(1)/mask.sum(1)).mean()
