"""Differentiable, permutation-invariant reverse mapping from node sets to conditions.

The estimator sees only node features and presence masks; domain-specific
labels, motif slots, graph edges, and the target condition are not inputs.
"""
from __future__ import annotations
import torch
from torch import nn

class NodeSetConditionEstimator(nn.Module):
    def __init__(self,node_dim,condition_dim,width=96,layers=2,heads=4):
        super().__init__();self.config=dict(node_dim=node_dim,condition_dim=condition_dim,width=width,layers=layers,heads=heads)
        self.register_buffer('x_mean',torch.zeros(node_dim));self.register_buffer('x_std',torch.ones(node_dim))
        self.register_buffer('q_mean',torch.zeros(condition_dim));self.register_buffer('q_std',torch.ones(condition_dim))
        self.input=nn.Sequential(nn.Linear(node_dim,width),nn.GELU(),nn.Linear(width,width))
        if layers:
            layer=nn.TransformerEncoderLayer(width,heads,2*width,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
            self.context=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        else:self.context=None
        self.output=nn.Sequential(nn.Linear(3*width+1,2*width),nn.LayerNorm(2*width),nn.GELU(),nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,condition_dim))
    def fit_normalizers(self,x,mask,q):
        with torch.no_grad():
            active=x[mask];self.x_mean.copy_(active.mean(0));self.x_std.copy_(active.std(0,unbiased=False).clamp_min(.02));self.q_mean.copy_(q.mean(0));self.q_std.copy_(q.std(0,unbiased=False).clamp_min(1e-6))
        return self
    def pooled_features(self,x,mask):
        h=self.input(torch.where(mask[...,None],(x-self.x_mean)/self.x_std,0.))
        if self.context is not None:h=self.context(h,src_key_padding_mask=~mask)
        m=mask[...,None];n=m.sum(1).clamp_min(1);avg=(h*m).sum(1)/n
        variance=((h-avg[:,None]).square()*m).sum(1)/n
        maximum=h.masked_fill(~m,float('-inf')).amax(1)
        return torch.cat((avg,(variance+1e-6).sqrt(),maximum,n.float().log1p()),dim=-1)
    def normalized_prediction(self,x,mask):return self.output(self.pooled_features(x,mask))
    def forward(self,x,mask):return self.normalized_prediction(x,mask)*self.q_std+self.q_mean
