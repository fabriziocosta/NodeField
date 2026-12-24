"""Autoregressive additive-residual conditioning for an exchangeable node set.

The shared root-contribution projection provides a known sum target from
the query vector. At each sequential step, condition the mixture gate on
the mean contribution remaining to be generated. Training can additionally
match the mixture expectation to this residual mean. No target node
embeddings are used at inference.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from conditional_node_field_graph_generator.conditional_mixture_proposal import ConditionalMixtureProposal,fit_mixture_proposal

class ResidualMixtureProposal(ConditionalMixtureProposal):
    def __init__(self,*args,additive_indices,condition_to_sum,bias,mean_weight=.5,**kwargs):
        super().__init__(*args,**kwargs)
        ix=torch.as_tensor(additive_indices,dtype=torch.long)
        matrix=torch.as_tensor(condition_to_sum,dtype=torch.float32)
        b=torch.as_tensor(bias,dtype=torch.float32)
        if ix.ndim!=1 or len(ix)==0 or matrix.shape!=(self.condition_dim,len(ix)) or b.shape!=(len(ix),):
            raise ValueError("Additive residual map dimensions must match proposal.")
        if (ix.min()<0 or ix.max()>=self.embedding_dim or len(torch.unique(ix))!=len(ix)
                or not torch.isfinite(matrix).all() or not torch.isfinite(b).all()):
            raise ValueError("Invalid additive coordinate map.")
        self.register_buffer("additive_indices",ix)
        self.register_buffer("condition_to_sum",matrix)
        self.register_buffer("sum_bias",b)
        hidden=self._config["hidden_dim"]
        self.residual_encoder=nn.Sequential(nn.Linear(len(ix),hidden),nn.GELU(),nn.Linear(hidden,hidden))
        self.mean_weight=float(mean_weight)

    def remaining_mean(self,embeddings,condition,visible,presence):
        goal=condition@self.condition_to_sum+self.sum_bias
        visible_values=torch.where(visible[...,None],embeddings,0.)
        realized=visible_values.index_select(-1,self.additive_indices).sum(1)
        left=(presence&~visible).sum(1,keepdim=True).clamp_min(1)
        return (goal-realized)/left

    def forward(self,embeddings,condition,visible,presence):
        self._validate(embeddings,condition,visible,presence)
        clean=torch.where(visible[...,None],embeddings,0.)
        token=self.node_encoder(clean)
        counts=torch.stack((presence.sum(1),visible.sum(1)),dim=1).to(condition.dtype)
        query=self.query_encoder(torch.cat((condition,counts.log1p()),dim=1))
        query=query+self.residual_encoder(self.remaining_mean(embeddings,condition,visible,presence))
        tokens=torch.cat((query[:,None],token),dim=1)
        pad=torch.cat((torch.zeros_like(visible[:,:1]),~visible),dim=1)
        return self.gate(self.transformer(tokens,src_key_padding_mask=pad)[:,0])

    def loss(self,embeddings,condition,presence,*,visible=None,generator=None):
        if visible is None:visible=self.random_visibility(presence,generator=generator)
        base=super().loss(embeddings,condition,presence,visible=visible,generator=generator)
        if not self.mean_weight:return base
        logits=self(embeddings,condition,visible,presence)
        predicted=logits.softmax(-1)@self.centers.index_select(-1,self.additive_indices)
        remaining=self.remaining_mean(embeddings,condition,visible,presence)
        return base+self.mean_weight*self.embedding_dim*(predicted-remaining).square().mean()

def fit_residual_proposal(graph_generator,raw,graphs,*,steps=1500,seed=914,batch_size=64):
    """Construct the exact affine map in the *fitted* field's scaled coordinates."""
    f=graph_generator.conditional_node_generator_model
    nodes,cond=graph_generator.encode(graphs)
    cap=f.model.number_of_rows_per_example;n=np.asarray(cond.node_counts,int)
    padded=f._build_padded_node_array(nodes,cap);c_raw=f._compose_condition_array(cond)
    x,c=f._transform_data(padded,c_raw)
    mask=np.arange(cap)[None]<n[:,None]
    idx=np.arange(raw.local_dim,raw.local_dim+raw.root_dim)
    dim=cond.graph_embeddings.shape[-1]
    components=raw.node_kernel.root_svd.components_
    if dim!=components.shape[-1]:raise ValueError("Residual proposal requires raw graph NSPPK conditioning coordinates.")
    M=np.zeros((c.shape[-1],len(idx)))
    M[:dim]=components.T*f.x_scaler.scale_[idx][None,:]/f.y_scaler.scale_[:dim,None]
    node_count_index=f.node_count_condition_index_
    M[node_count_index]+=f.x_scaler.min_[idx]/f.y_scaler.scale_[node_count_index]
    b=-f.y_scaler.min_@M
    true=(x[:,:,idx]*mask[...,None]).sum(1)
    inferred=c@M+b
    if not np.allclose(true,inferred,atol=1e-3,rtol=1e-5):raise RuntimeError("Residual sum map differs from actual additive training roots.")
    device=next(f.model.parameters()).device
    torch.manual_seed(seed)
    model=ResidualMixtureProposal(x.shape[-1],c.shape[-1],components=64,hidden_dim=64,layers=2,heads=4,
        additive_indices=idx,condition_to_sum=M,bias=b,mean_weight=.5).to(device)
    model.scaler_signature.copy_(f._proposal_scaler_signature())
    loss=fit_mixture_proposal(model,torch.as_tensor(x,dtype=torch.float32,device=device),
        torch.as_tensor(c,dtype=torch.float32,device=device),torch.as_tensor(mask,device=device),
        steps=steps,batch_size=batch_size,seed=seed)
    print(f"Residual mixture fit {steps} iterations, NLL + consistency {np.mean(loss[-50:]):.3f}",flush=True)
    return model,loss
