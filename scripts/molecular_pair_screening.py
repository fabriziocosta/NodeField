"""Optional cheap learned screening of expensive symmetric typed edge MLPs.

This ranker scores contextual node pairs by a low-rank symmetric bilinear
form. The cheap score matrix is still quadratic (or can later use ANN); only
selected candidate pairs are sent through the full typed MLP. Screening is
approximate and MUST remain optional. Callers should recompute dense typed
scores and retry full decoding if the candidate restriction fails.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree,connected_components


class LowRankPairRanker(nn.Module):
    """Symmetric indefinite rank-2r affinity plus two node bias terms."""
    def __init__(self,context_dim=192,rank=32,hidden=96):
        super().__init__();self.config=dict(context_dim=context_dim,rank=rank,hidden=hidden)
        self.rank=rank
        self.project=nn.Sequential(nn.LayerNorm(context_dim),nn.Linear(context_dim,hidden),nn.GELU(),nn.Linear(hidden,2*rank+1))
    def forward(self,h):
        a,b,c=self.project(h).split((self.rank,self.rank,1),dim=-1)
        mixed=a@b.transpose(-1,-2)
        return (mixed+mixed.transpose(-1,-2))/(2*math.sqrt(self.rank))+c+c.transpose(-1,-2)


def valid_pairs(mask):
    return mask[:,:,None]&mask[:,None,:]&~torch.eye(mask.shape[1],device=mask.device,dtype=torch.bool)[None]


def candidate_mask(scores,mask,k,*,spanning=True):
    """Union of top-k incident neighbors plus a maximum cheap-score tree.

    `mask` can be non-prefix. The returned mask is symmetric, diagonal-free,
    restricted to active nodes, and connected whenever spanning is enabled.
    The tree is based exclusively on cheap ranks, not true graph edges.
    """
    if scores.ndim!=3 or scores.shape[:2]!=mask.shape or scores.shape[2]!=mask.shape[1] or k<1:
        raise ValueError('Candidate scores/mask/k do not align.')
    if spanning=='connect':return packed_candidates(scores,mask,k)[0]
    valid=valid_pairs(mask);n=mask.shape[1]
    if k>=n-1:return valid
    top=scores.masked_fill(~valid,float('-inf')).topk(min(k,n-1),dim=-1).indices
    directed=torch.zeros_like(valid).scatter_(2,top,True)&valid
    keep=directed|directed.transpose(-1,-2)
    if spanning:
        # SciPy treats zero as no edge; shift costs to strictly positive.
        # The tree marks only O(N) additional edges and does not require typed
        # MLP scores. Work on detached cheap scores; this is inference only.
        score_np=scores.detach().cpu().numpy();mask_np=mask.cpu().numpy()
        batch=[];left=[];right=[]
        for b,m in enumerate(mask_np):
            ix=np.flatnonzero(m)
            if len(ix)<2:continue
            s=score_np[b][np.ix_(ix,ix)].astype(np.float64)
            cost=s.max()-s+1.;np.fill_diagonal(cost,0.)
            tree=minimum_spanning_tree(cost).tocoo()
            batch.extend([b]*len(tree.row));left.extend(ix[tree.row]);right.extend(ix[tree.col])
        if batch:
            bi,i,j=(torch.as_tensor(v,dtype=torch.long,device=mask.device) for v in (batch,left,right))
            keep[bi,i,j]=True;keep[bi,j,i]=True
    return keep&valid


@torch.no_grad()
def packed_candidates(scores,mask,k):
    """Fast top-k union plus only required spanning bridges.

    Transfer O(B*N*k) top-k indices, not the full cheap score matrix, when
    the top-k union is already connected. Build packed candidate coordinates
    directly on CPU to avoid dynamic-sized device nonzero synchronization.
    For disconnected cases only, fetch cheap scores and add a maximum-score
    spanning tree. Connectivity is guaranteed without altering retained scores.
    """
    if k<1 or scores.shape!=(mask.shape[0],mask.shape[1],mask.shape[1]):raise ValueError("Candidate scores/mask/k do not align.")
    valid=valid_pairs(mask);B,N=mask.shape
    top=scores.masked_fill(~valid,float('-inf')).topk(min(k,max(N-1,1)),dim=-1).indices.cpu().numpy() if N>1 else np.zeros((B,N,0),int)
    active=mask.cpu().numpy();keep=np.zeros((B,N,N),dtype=bool);bs=[];us=[];vs=[]
    for b,m in enumerate(active):
        ix=np.flatnonzero(m);n=len(ix)
        if n<2:continue
        dst=top[b,ix].ravel();src=np.repeat(ix,top.shape[-1]);good=m[dst]&(src!=dst)
        keep[b,src[good],dst[good]]=True;keep[b,dst[good],src[good]]=True
        sub=keep[b][np.ix_(ix,ix)]
        if connected_components(csr_matrix(sub),directed=False,return_labels=False)>1:
            s=scores[b].detach().cpu().numpy()[np.ix_(ix,ix)].astype(np.float64);cost=s.max()-s+1.;np.fill_diagonal(cost,0.)
            tree=minimum_spanning_tree(cost).tocoo();i,j=ix[tree.row],ix[tree.col];keep[b,i,j]=True;keep[b,j,i]=True
        u,v=np.where(np.triu(keep[b],1));bs.append(np.full(len(u),b));us.append(u);vs.append(v)
    packed=[torch.as_tensor(np.concatenate(z) if z else np.empty(0,dtype=int),dtype=torch.long,device=mask.device) for z in (bs,us,vs)]
    return torch.as_tensor(keep,device=mask.device),*packed


@torch.no_grad()
def screened_from_context(decoder,ranker,h,mask,k,*,spanning=True):
    """Exact expensive scores on screened pairs; omitted probabilities uncomputed.

    Returns atom and degree predictions, a dense-format four-probability
    array (absent on omitted pairs), candidate mask, and cheap scores. The
    caller MUST pass the candidate mask to restricted solvers, rather than
    interpreting omitted entries as genuinely estimated zero probabilities.
    """
    decoder.eval();ranker.eval()
    scores=ranker(h)
    if spanning=='connect':keep,b,u,v=packed_candidates(scores,mask,k)
    else:
        keep=candidate_mask(scores,mask,k,spanning=spanning)
        b,u,v=torch.where(torch.triu(keep,diagonal=1))
    pair=decoder.pair_context(h[b,u],h[b,v]);p=decoder.edge_exist(pair).sigmoid()
    bt=decoder.edge_type(pair).softmax(-1);prob=torch.cat((1-p,p*bt),-1)
    full=h.new_zeros((h.shape[0],h.shape[1],h.shape[1],4));full[...,0]=1
    full[b,u,v]=prob;full[b,v,u]=prob
    atom=decoder.atom(h).softmax(-1);d=decoder.degree(h).softmax(-1)
    degree=(d*torch.arange(d.shape[-1],dtype=d.dtype,device=d.device)).sum(-1)
    return atom,degree,full,keep,scores


@torch.no_grad()
def predict_screened(decoder,ranker,x,q,mask,k,*,spanning=True):
    """Opt-in screened prediction with the same contextualization as exact head."""
    decoder.eval();ranker.eval()
    h=decoder.node_context(x,q,mask)
    return screened_from_context(decoder,ranker,h,mask,k,spanning=spanning)


def ranking_loss(scores,mask,adj,teacher_logits,*,true_weight=.7,teacher_temperature=1.):
    """Graph-balanced row ranking cross entropy for adjacency + teacher ranks."""
    valid=valid_pairs(mask);truth=(adj>0)&valid
    true_distribution=truth.to(scores.dtype)/truth.sum(-1,keepdim=True).clamp_min(1)
    teacher=(teacher_logits/teacher_temperature).masked_fill(~valid,-1e4).softmax(-1)*valid
    target=true_weight*true_distribution+(1-true_weight)*teacher
    logp=scores.masked_fill(~valid,-1e4).log_softmax(-1)
    row_loss=-(target*logp).sum(-1)
    return ((row_loss*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
