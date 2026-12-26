"""Linear orthogonal projection with an explicit budget per raw feature family."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class BlockTruncatedSVD:
    """Fit independent SVD bases on disjoint column blocks.

    Keeping a budget for each family prevents the highest-variance feature
    block from consuming the entire latent representation. This is still an
    ordinary linear projection; summing projected node vectors commutes
    exactly with projecting the sum.
    """
    def __init__(self, n_components, *, block_sizes, fractions=None, random_state=None):
        self.n_components=int(n_components)
        self.block_sizes=tuple(int(x) for x in block_sizes)
        self.fractions=(np.ones(len(self.block_sizes)) if fractions is None
                        else np.asarray(fractions,dtype=float))
        if (not self.block_sizes or min(self.block_sizes)<1
                or self.fractions.shape!=(len(self.block_sizes),)
                or not np.isfinite(self.fractions).all() or np.any(self.fractions<=0)
                or self.n_components<len(self.block_sizes)):
            raise ValueError("Supply positive block sizes, fractions and at least one component per block")
        self.fractions=self.fractions/self.fractions.sum()
        self.random_state=random_state

    def _allocation(self, rows):
        caps=np.minimum(self.block_sizes,rows)
        total=min(self.n_components,int(caps.sum()))
        allotted=np.ones(len(caps),dtype=int)
        ideal=total*self.fractions
        while allotted.sum()<total:
            gain=np.where(allotted<caps,ideal-allotted,-np.inf)
            i=int(gain.argmax())
            allotted[i]+=1
        return allotted

    def fit(self, x, y=None):
        x=csr_matrix(x)
        if x.shape[1]!=sum(self.block_sizes) or x.shape[0]<2:
            raise ValueError("Input matrix does not match the declared feature blocks")
        self.allocation_=self._allocation(x.shape[0])
        boundaries=np.r_[0,np.cumsum(self.block_sizes)]
        model_list=[];components=[];variances=[];singular_values=[]
        for i,(lo,hi,k) in enumerate(zip(boundaries[:-1],boundaries[1:],self.allocation_)):
            # sklearn requires at least two input features for TruncatedSVD.
            block=x[:,lo:hi]
            if hi-lo==1:
                basis=np.ones((1,1),dtype=np.float32)
                vector=block.toarray()
                variance=vector.var(axis=0);singular=np.linalg.norm(vector,axis=0)
                model=None
            else:
                model=TruncatedSVD(n_components=int(k),random_state=self.random_state).fit(block)
                basis=model.components_;variance=model.explained_variance_;singular=model.singular_values_
            matrix=np.zeros((len(basis),x.shape[1]),dtype=basis.dtype)
            matrix[:,lo:hi]=basis
            components.append(matrix);variances.extend(variance);singular_values.extend(singular)
            model_list.append(model)
        self.models_=tuple(model_list)
        self.components_=np.concatenate(components,axis=0)
        self.explained_variance_=np.asarray(variances)
        self.singular_values_=np.asarray(singular_values)
        mean=np.asarray(x.mean(axis=0)).ravel()
        mean_sq=np.asarray(x.multiply(x).mean(axis=0)).ravel()
        total_variance=np.maximum(0,mean_sq-mean*mean).sum()
        self.explained_variance_ratio_=self.explained_variance_/max(float(total_variance),1e-12)
        self.n_features_in_=x.shape[1]
        return self

    def transform(self, x):
        return np.asarray(csr_matrix(x)@self.components_.T)
