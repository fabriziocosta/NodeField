"""Conditional stochastic residual flow for jointly generated node sets.

A deterministic joint field can average over many realizable graph-specific
node sets. Learn a conditional transport from noise to aligned residuals
around that proposal. All nodes interact through masked self-attention; this
is independent of graph type, q dimension, and whether q is additive.
"""
from __future__ import annotations
import torch
from torch import nn

class ConditionalNodeSetFlow(nn.Module):
    def __init__(self,node_dim,condition_dim,width=96,layers=3,heads=4,dropout=.05):
        super().__init__()
        self.config=dict(node_dim=node_dim,condition_dim=condition_dim,width=width,layers=layers,heads=heads,dropout=dropout)
        self.register_buffer('feature_scale',torch.ones(node_dim));self.register_buffer('q_scale',torch.ones(condition_dim))
        self.node=nn.Linear(2*node_dim,width)
        self.context=nn.Sequential(nn.Linear(condition_dim+4,width),nn.GELU(),nn.Linear(width,width))
        layer=nn.TransformerEncoderLayer(width,heads,2*width,dropout=dropout,batch_first=True,norm_first=True,activation='gelu')
        self.net=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,node_dim))
    def forward(self,residual,t,template,q,mask):
        t=t.reshape(-1,1)
        Time=torch.cat((t,t*t,torch.sin(torch.pi*t),torch.cos(torch.pi*t)),1)
        c=self.context(torch.cat((q/self.q_scale,Time),1))
        x=torch.cat((residual,template/self.feature_scale),-1)*mask[...,None]
        h=self.net(self.node(x)+c[:,None],src_key_padding_mask=~mask)
        return self.output(h)*mask[...,None]
    @torch.no_grad()
    def sample(self,template,q,mask,*,steps=12,noise=None,seed=None,temperature=1.):
        self.eval()
        if noise is None:
            generator=torch.Generator(device=template.device).manual_seed(int(seed)) if seed is not None else None
            noise=torch.randn(template.shape,device=template.device,dtype=template.dtype,generator=generator)
        x=noise*float(temperature)*mask[...,None];dt=1./steps
        for i in range(steps):
            t=template.new_full((len(template),),i*dt)
            velocity=self(x,t,template,q,mask)
            midpoint=x+.5*dt*velocity
            x=x+dt*self(midpoint,t+.5*dt,template,q,mask)
        return (template+x*self.feature_scale)*mask[...,None]
