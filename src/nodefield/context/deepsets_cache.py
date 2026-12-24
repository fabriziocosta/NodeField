"""Cached per-node nonlinear features for a frozen attention-free set encoder.

A DeepSets encoder pools independent row features: mean, variance and max.
Identical actual node vectors in a batch of local graph edits reuse their
nonlinear feature values. This is the learned counterpart of incremental
sum pooling. Attention-based encoders are deliberately not cached this way,
because changing one node can affect every other node's hidden state.
"""
from __future__ import annotations
from collections import OrderedDict
import numpy as np
import torch

class CachedDeepSetsInference:
    def __init__(self,model,max_rows=32768):
        if model.context is not None:raise ValueError('Independent-row cache requires an attention-free set map')
        self.model=model.eval();self.cache=OrderedDict();self.max_rows=int(max_rows);self.hits=0;self.misses=0

    @torch.no_grad()
    def __call__(self,x,mask):
        if x.device.type!='cpu':return self.model(x,mask)
        x=x.detach();arr=x.numpy();m=mask.numpy();rows=arr[m];keys=[row.tobytes() for row in rows]
        missing={};found={}
        for key,row in zip(keys,rows):
            if key in found or key in missing:self.hits+=1
            elif key in self.cache:
                self.hits+=1;found[key]=self.cache[key];self.cache.move_to_end(key)
            else:self.misses+=1;missing[key]=row
        if missing:
            active=torch.from_numpy(np.stack(list(missing.values())))
            enc=self.model.input((active-self.model.x_mean)/self.model.x_std)
            for key,value in zip(missing,enc):
                value=value.clone();found[key]=value;self.cache[key]=value
                if len(self.cache)>self.max_rows:self.cache.popitem(last=False)
        h=x.new_zeros((*x.shape[:2],self.model.config['width']))
        h[mask]=torch.stack([found[k] for k in keys])
        m3=mask[...,None];n=m3.sum(1).clamp_min(1);avg=(h*m3).sum(1)/n
        var=((h-avg[:,None]).square()*m3).sum(1)/n;mx=h.masked_fill(~m3,float('-inf')).amax(1)
        pooled=torch.cat((avg,(var+1e-6).sqrt(),mx,n.float().log1p()),dim=-1)
        return self.model.output(pooled)*self.model.q_std+self.model.q_mean
