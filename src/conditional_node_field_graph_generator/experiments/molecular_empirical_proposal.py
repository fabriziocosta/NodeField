"""Vector-conditioned autoregressive proposal over actual training node vectors."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin
from conditional_node_field_graph_generator.conditional_mixture_proposal import (
    ConditionalMixtureProposal, NodeMixtureProposal, _random, _categorical,
)


def empirical_codebook(embeddings,presence,components,seed):
    """Actual training medoids, never inferred centers or target node values."""
    x=embeddings[presence].astype(np.float32);rng=np.random.default_rng(seed)
    if len(x)<components:raise ValueError("Not enough nodes for empirical codebook")
    # Mini-batch fitting on a bounded, training-only sample; all training nodes
    # are subsequently assigned to a medoid for the autoregressive objective.
    sample=x[rng.choice(len(x),min(100000,len(x)),replace=False)]
    km=MiniBatchKMeans(n_clusters=components,batch_size=4096,max_iter=60,n_init=1,
                      random_state=seed).fit(sample)
    labels=pairwise_distances_argmin(x,km.cluster_centers_)
    medoids=[]
    for k,center in enumerate(km.cluster_centers_):
        ids=np.flatnonzero(labels==k)
        if not len(ids):ids=np.arange(len(x))
        i=ids[np.argmin(np.sum((x[ids]-center)**2,axis=1))]
        medoids.append(x[i])
    codebook=np.stack(medoids).astype(np.float32)
    codes=pairwise_distances_argmin(x,codebook).astype(np.int64)
    padded=np.zeros(presence.shape,dtype=np.int64);padded[presence]=codes
    return codebook,padded


class EmpiricalProposal(ConditionalMixtureProposal):
    """Same context transformer, categorical likelihood and exact medoid draws."""
    def __init__(self,codebook,condition_dim,hidden_dim=128,layers=3,heads=8):
        c=np.asarray(codebook,np.float32)
        super().__init__(c.shape[1],condition_dim,components=len(c),hidden_dim=hidden_dim,layers=layers,heads=heads)
        with torch.no_grad():self.centers.copy_(torch.from_numpy(c))
        self.centers.requires_grad_(False);self.raw_scales.requires_grad_(False)
        self._initialized.fill_(True)

    def categorical_loss(self,codes,condition,presence,generator=None):
        visible=self.random_visibility(presence,generator=generator)
        quantized=self.centers[codes]
        logits=self(quantized,condition,visible,presence)
        hidden=presence & ~visible
        b=hidden.nonzero(as_tuple=True)[0]
        logprob=F.log_softmax(logits,dim=-1)[b,codes[hidden]]
        per_graph=torch.zeros_like(logits[:,0]).scatter_add_(0,b,-logprob)
        return (per_graph/hidden.sum(1)).mean()

    @torch.no_grad()
    def sample(self,condition,node_counts,*,generator=None,log_prior=None,prior_weight=.5):
        counts=torch.as_tensor(node_counts,device=condition.device,dtype=torch.long)
        capacity=int(counts.max())
        presence=torch.arange(capacity,device=condition.device)[None,:]<counts[:,None]
        visible=torch.zeros_like(presence)
        z=condition.new_zeros(len(condition),capacity,self.embedding_dim)
        old=self.training;self.eval()
        try:
            while torch.any(presence&~visible):
                pending=presence&~visible;rows=pending.any(1).nonzero(as_tuple=True)[0]
                slots=pending[rows].long().argmax(1)
                logits=self(z[rows],condition[rows],visible[rows],presence[rows])
                if log_prior is not None:logits=logits+prior_weight*log_prior[rows]
                ids=_categorical(logits.softmax(-1),generator=generator).squeeze(1)
                z[rows,slots]=self.centers[ids];visible[rows,slots]=True
            return NodeMixtureProposal(z,presence)
        finally:self.train(old)


def fit_empirical(model,codes,condition,presence,steps,seed,batch_size=64):
    g=torch.Generator().manual_seed(seed);optimizer=torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],lr=.002)
    model.train();losses=[]
    for step in range(steps):
        ids=_random(torch.randint,len(codes),(batch_size,),device=codes.device,generator=g)
        optimizer.zero_grad(set_to_none=True)
        loss=model.categorical_loss(codes[ids],condition[ids],presence[ids],generator=g)
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite categorical loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        losses.append(float(loss.detach()))
        if (step+1)%1000==0:print(f"  empirical proposal {step+1}/{steps}, CE {np.mean(losses[-100:]):.3f}",flush=True)
    return losses
