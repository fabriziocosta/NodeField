"""One shared conditional mixture model applied separately to the three motifs.

Training examples are subsets of *whole-graph* node embeddings using the
observed motif labels. At generation the requested parameter vector supplies
only the number of embeddings to sample for each motif. No target adjacency
or training example is retrieved. Motifs are sampled independently given
the global condition; cross-motif dependence is an experimental limitation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nodefield.generation.conditional_mixture_proposal import (
    ConditionalMixtureProposal,
    NodeMixtureProposal,
    fit_mixture_proposal,
)
from nodefield.domains.artificial.grammar import ArtificialCondition


class MotifConditionalProposal(nn.Module):
    """Adapter that satisfies the existing NodeField proposal interface."""
    def __init__(self, model, condition_scale, condition_offset, scaler_signature):
        super().__init__()
        self.model=model
        self.embedding_dim=model.embedding_dim
        self.condition_dim=model.condition_dim-3
        self.register_buffer("condition_scale",torch.as_tensor(condition_scale,dtype=torch.float32))
        self.register_buffer("condition_offset",torch.as_tensor(condition_offset,dtype=torch.float32))
        self.register_buffer("scaler_signature",scaler_signature.detach().clone())

    @torch.no_grad()
    def sample(self,condition,node_counts,*,capacity=None,generator=None,independent=False):
        if condition.ndim!=2 or condition.shape[1]!=self.condition_dim:
            raise ValueError("Global condition matrix is incompatible")
        raw=(condition-self.condition_offset)/self.condition_scale
        rounded=torch.round(raw[:,:4])
        if not torch.allclose(raw[:,:4],rounded,atol=1e-4,rtol=0):
            raise ValueError("The first four condition coordinates must be integer-valued parameters")
        requests=[ArtificialCondition.from_vector(row) for row in rounded.cpu().numpy()]
        counts=np.asarray(node_counts,dtype=int).reshape(-1)
        if len(counts)!=len(requests) or any(c.node_count!=n for c,n in zip(requests,counts)):
            raise ValueError("Node counts disagree with requested motif sizes")
        capacity=int(max(counts)) if capacity is None else capacity
        if capacity<max(counts):raise ValueError("Capacity smaller than requested node counts")
        output=condition.new_zeros(len(requests),capacity,self.embedding_dim)
        presence=torch.arange(capacity,device=condition.device)[None]<torch.as_tensor(counts,device=condition.device)[:,None]
        groups=[]
        for m in range(3):
            component_counts=np.asarray([c.component_counts[m] for c in requests],dtype=int)
            if np.any(component_counts==0):
                raise ValueError("This motif proposal requires three present motifs")
            indicator=torch.zeros((len(requests),3),dtype=condition.dtype,device=condition.device)
            indicator[:,m]=1
            p=self.model.sample(torch.cat([condition,indicator],dim=-1),component_counts,
                                generator=generator,independent=independent)
            groups.append(p)
        # Randomize active slot order, so no downstream head can use a
        # deterministic position code to infer a motif.
        source=condition.device if generator is None else generator.device
        for j,n in enumerate(counts):
            merged=torch.cat([p.embeddings[j,p.presence_mask[j]] for p in groups],dim=0)
            perm=torch.randperm(int(n),device=source,generator=generator).to(condition.device)
            output[j,:n]=merged[perm]
        return NodeMixtureProposal(output,presence)


def fit_motif_proposal(gen, graphs, *, steps=1500, components=48,hidden_dim=64,
                       layers=2,heads=4,batch_size=64,seed=0):
    """Fit one mixture of the same size as the whole-graph comparator."""
    field=gen.conditional_node_generator_model
    field._require_proposal_compatible()
    raw,conditioning=gen.encode(graphs)
    c=field._transform_condition_array(field._compose_condition_array(conditioning))
    z=[];condition_rows=[]
    for g,x,context in zip(graphs,raw,c):
        labels=np.array([g.nodes[v]["label"] for v in g],dtype=int)
        x=field.x_scaler.transform(x)
        for m in range(3):
            selected=x[labels//3==m]
            if not len(selected):raise ValueError("Each training graph must contain all motifs")
            z.append(selected)
            condition_rows.append(np.concatenate([context,np.eye(3)[m]]))
    cap=max(map(len,z));padded=np.zeros((len(z),cap,z[0].shape[1]),dtype=np.float32)
    presence=np.zeros((len(z),cap),dtype=bool)
    for j,x in enumerate(z):
        padded[j,:len(x)]=x;presence[j,:len(x)]=True
    device=next(field.model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=ConditionalMixtureProposal(padded.shape[-1],len(condition_rows[0]),components,
            hidden_dim,layers,heads,.01,1.).to(device)
    history=fit_mixture_proposal(model,torch.as_tensor(padded,device=device),torch.as_tensor(np.asarray(condition_rows),dtype=torch.float32,device=device),
        torch.as_tensor(presence,device=device),steps=steps,batch_size=batch_size,seed=seed)
    adapter=MotifConditionalProposal(model,field.y_scaler.scale_,field.y_scaler.min_,field._proposal_scaler_signature()).to(device)
    return adapter,history
