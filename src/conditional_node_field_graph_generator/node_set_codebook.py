"""Optional empirical support projection for generated node vectors.

A dictionary of actual training node vectors gives a domain-neutral
alternative to unrestricted gradient steps. Select observed vectors closest
to each proposed node, then improve the *whole set's* reverse-condition
residual by discrete coordinate updates. No graph grammar is consulted.
"""
from __future__ import annotations
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

class NodeSetCodebook:
    def __init__(self,training_vectors,scale=None,max_vectors=None,seed=991):
        x=np.unique(np.asarray(training_vectors,np.float32),axis=0)
        if max_vectors is not None and len(x)>max_vectors:
            x=x[np.random.default_rng(seed).choice(len(x),max_vectors,replace=False)]
        self.vectors=x;self.scale=np.ones(x.shape[-1],np.float32) if scale is None else np.maximum(np.asarray(scale,np.float32),1e-6)
        self.index=NearestNeighbors(algorithm='brute',metric='euclidean',n_jobs=1).fit(x/self.scale)

    def candidates(self,x,k):
        ids=self.index.kneighbors(np.asarray(x,np.float32)/self.scale,n_neighbors=min(k,len(self.vectors)),return_distance=False)
        return self.vectors[ids]

    @torch.no_grad()
    def project(self,x,condition_map,target,condition_scale,*,k=8,steps=5,anchor=.05,support_loss=None,support_weight=.1):
        """One unpadded set at a time; every returned row is an observed vector."""
        x=np.asarray(x,np.float32);choices=self.candidates(x,k)
        z=choices[:,0].copy();q=torch.as_tensor(target,dtype=torch.float32)[None];scale=torch.as_tensor(condition_scale,dtype=torch.float32)
        def score(batch):
            v=torch.as_tensor(batch,dtype=torch.float32);mask=torch.ones(v.shape[:2],dtype=torch.bool)
            err=((condition_map(v,mask)-q)/scale).square().mean(1)
            displacement=torch.as_tensor(((batch-x[None])/self.scale)**2).mean((1,2))
            total=err+anchor*displacement
            if support_loss is not None:total=total+support_weight*support_loss(v,mask,q.expand(len(v),-1))
            return total.numpy()
        for _ in range(steps):
            # Score all one-node substitutions in one batch, with fixed
            # dictionary and exact learned condition evaluation.
            candidate=np.repeat(z[None],len(x)*choices.shape[1]+1,axis=0)
            i=np.repeat(np.arange(len(x)),choices.shape[1]);j=np.tile(np.arange(choices.shape[1]),len(x))
            candidate[1+np.arange(len(i)),i]=choices[i,j]
            best=int(score(candidate).argmin())
            if best==0:break
            new=candidate[best]
            if np.array_equal(new,z):break
            z=new
        return z
