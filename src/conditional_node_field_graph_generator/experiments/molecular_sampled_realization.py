"""Opt-in sparse realization training: all true bonds + sampled nonbonds.

With K*N sampled nonedges per graph, the expensive typed-pair MLP receives
O(E+K*N) pairs rather than N*(N-1)/2. Uniform sampling without replacement
uses inverse inclusion-probability weighting, making the edge-existence
loss an unbiased estimate of the complete pairwise BCE. Atom, degree and
bond-type labels remain exact. The nonlinear degree/count consistency losses
use weighted edge-probability sums: those sums are unbiased estimates, but
the nonlinear penalties themselves are not. This is a stochastic objective,
not an exact replacement for the upper-triangle realization loss.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F


def sampled_pairs(mask,adj,negatives_per_node):
    """Return upper pair endpoint indices, masked labels, and inclusion weights.

    The cheap bool mask/top-k still traverses all pair positions. Only the
    expensive learned pair features are sparse. The input adjacency remains
    dense; this is therefore not an overall linear-memory implementation.
    """
    b,n=mask.shape;u,v=torch.triu_indices(n,n,1,device=mask.device);P=len(u)
    valid=mask.index_select(1,u)&mask.index_select(1,v);target=adj[:,u,v]
    positive=valid&(target>0);negative=valid&(target==0)
    # Include every true edge. Pad to the maximum number in the batch, with
    # the extra entries given zero weight. Computing this scalar is a device
    # synchronization, included in the timing measurement.
    pos_n=int(positive.sum(1).max().item())
    neg_n=min(P,int(negatives_per_node*n))
    if neg_n<1:raise ValueError('Need at least one sampled nonedge per graph')
    pidx=positive.to(torch.float32).topk(pos_n,dim=1,sorted=False).indices
    # IID continuous ranks select a uniform subset without replacement.
    rnd=torch.rand((b,P),device=mask.device).masked_fill(~negative,-1.)
    nidx=rnd.topk(neg_n,dim=1,sorted=False).indices
    keep_pos=positive.gather(1,pidx);keep_neg=negative.gather(1,nidx)
    scale=negative.sum(1).to(torch.float32)/keep_neg.sum(1).clamp_min(1)
    weights=torch.cat([keep_pos.to(torch.float32),keep_neg.to(torch.float32)*scale[:,None]],1)
    ix=torch.cat([pidx,nidx],1);edge_target=target.gather(1,ix);bonded=torch.cat([keep_pos,torch.zeros_like(keep_neg)],1)
    return u[ix],v[ix],edge_target,bonded,weights,valid.sum(),positive.sum()


def typed_loss_sampled(model,x,q,mask,atoms,adj,*,negatives_per_node=4,consistency_weight=.2,return_parts=False):
    h=model.node_context(x,q,mask)
    ui,vi,target,bonded,weight,full_pairs,full_bonds=sampled_pairs(mask,adj,negatives_per_node)
    hi=h.gather(1,ui[...,None].expand(-1,-1,h.shape[-1]));hj=h.gather(1,vi[...,None].expand(-1,-1,h.shape[-1]));pair=model.pair_context(hi,hj)
    e=model.edge_exist(pair).squeeze(-1);types=model.edge_type(pair);atom=model.atom(h);degree=model.degree(h)
    deg=(adj>0).sum(-1).clamp(max=model.max_degree)
    a=(F.cross_entropy(atom.transpose(1,2),torch.where(mask,atoms,0),reduction='none')*mask).sum()/mask.sum().clamp_min(1)
    d=(F.cross_entropy(degree.transpose(1,2),deg.long(),reduction='none')*mask).sum()/mask.sum().clamp_min(1)
    existence=(F.binary_cross_entropy_with_logits(e,(target>0).to(e.dtype),reduction='none')*weight).sum()/full_pairs.clamp_min(1)
    bond=(F.cross_entropy(types.transpose(1,2),torch.where(bonded,target-1,0).long(),reduction='none')*bonded).sum()/full_bonds.clamp_min(1)
    p=e.sigmoid()*weight
    sums=p.new_zeros(x.shape[:2]).scatter_add(1,ui,p).scatter_add(1,vi,p)
    expected_degree=(degree.softmax(-1)*torch.arange(degree.shape[-1],device=x.device)).sum(-1)
    degree_agreement=(F.smooth_l1_loss(sums,expected_degree,reduction='none')*mask).sum()/mask.sum().clamp_min(1)
    count_agreement=F.smooth_l1_loss(p.sum(1)/mask.sum(1),(adj>0).sum((1,2))/2/mask.sum(1))
    loss=a+d+existence+bond+consistency_weight*(degree_agreement+count_agreement)
    if return_parts:return loss,dict(atom=a,degree=d,existence=existence,bond=bond,degree_agreement=degree_agreement,count_agreement=count_agreement,pair_slots=int(ui.numel()),full_pairs=int(full_pairs.item()))
    return loss
