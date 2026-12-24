"""Learned conditional support on the same permutation-invariant node field.

Unlike reverse regression, this score models whether a graph-condition pair
looks like observed data. Positive graph-q pairs, known mismatched conditions
and weak generic edit provenance are possible supervision. No domain-specific
checker is required. Both the q regression and the support map remain
differentiable with respect to node vectors.
"""
from __future__ import annotations
import torch
from torch import nn

class NodeSetSupportEstimator(nn.Module):
    def __init__(self,reverse_encoder,width=96,dropout=.1,*,freeze_reverse=True):
        super().__init__();self.reverse=reverse_encoder
        self.config=dict(reverse_config=reverse_encoder.config,width=width,dropout=dropout,freeze_reverse=freeze_reverse)
        if freeze_reverse:self.reverse.requires_grad_(False)
        d=reverse_encoder.config['condition_dim'];w=reverse_encoder.config['width']
        self.head=nn.Sequential(nn.Linear(3*w+1+4*d,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(dropout),
                                nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,1))
    def features(self,x,mask,q):
        pooled=self.reverse.pooled_features(x,mask)
        pred=self.reverse.output(pooled);target=(q-self.reverse.q_mean)/self.reverse.q_std
        delta=pred-target
        return torch.cat((pooled,target,pred,delta.abs(),delta.square()),dim=-1)
    def from_features(self,f):return self.head(f).squeeze(-1)
    def forward(self,x,mask,q):return self.from_features(self.features(x,mask,q))
    def nonnegative_error(self,x,mask,q):
        return torch.nn.functional.softplus(-self(x,mask,q))
