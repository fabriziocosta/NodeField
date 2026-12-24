"""Generic condition-only node set and typed graph proposal inference."""
from __future__ import annotations
import numpy as np
import torch
from .joint_set import slot_labels

@torch.no_grad()
def predict_joint_packets(backbone,head,condition,node_counts,edge_counts,*,condition_scale=None,
                          inventory_counts=None,additive_goal=None,device='cpu',draw_seed=None):
    """Generate packets from arbitrary q and an external graph-count adapter.

    Optional type counts are learned/provided by the caller. Omitting them
    supplies neutral, untyped slots. Likewise, an additive goal is only
    necessary for a backbone configured with an explicit additive subspace.
    The method does not know any graph family, label meaning or kernel.
    """
    q=np.asarray(condition,np.float32);n=np.asarray(node_counts,int);e=np.asarray(edge_counts,int)
    if q.ndim!=2 or n.shape!=(len(q),) or e.shape!=n.shape or n.min()<1 or n.max()>backbone.capacity:
        raise ValueError("Condition requests and sizes must be aligned within capacity")
    if inventory_counts is None:
        counts=np.zeros((len(q),backbone.n_types),np.int64);counts[:,0]=n
    else:
        counts=np.asarray(inventory_counts,int)
        if counts.shape!=(len(q),backbone.n_types) or (counts<0).any() or not np.array_equal(counts.sum(1),n):
            raise ValueError("Inventory counts must be nonnegative and sum to each graph's size")
    d=torch.device(device);backbone.eval();head.eval()
    if draw_seed is not None:torch.manual_seed(draw_seed);backbone.train()
    scale=torch.ones(q.shape[-1],device=d) if condition_scale is None else torch.as_tensor(condition_scale,device=d)
    output=[None]*len(q)
    for size in np.unique(n):
        ix=np.flatnonzero(n==size)
        qt=torch.as_tensor(q[ix],device=d)/scale
        nt=torch.as_tensor(n[ix],device=d,dtype=torch.long);et=torch.as_tensor(e[ix],device=d,dtype=torch.float32)
        ct=torch.as_tensor(counts[ix],device=d,dtype=torch.float32)
        st=torch.as_tensor(slot_labels(counts[ix],int(size)),device=d)
        goal=None if additive_goal is None else torch.as_tensor(np.asarray(additive_goal)[ix],device=d,dtype=qt.dtype)
        z,m=backbone(qt,goal,nt,et,ct,st);a,degree,p=head.predict(z,qt,m)
        for j,k in enumerate(ix):
            output[k]=dict(z=z[j,:size].cpu().numpy(),atom_prob=a[j,:size].cpu().numpy(),degree=degree[j,:size].cpu().numpy(),
                           prob=p[j,:size,:size].cpu().numpy(),n=int(size),e=int(e[k]),q=q[k].copy(),counts=counts[k].copy())
    backbone.eval()
    return output
