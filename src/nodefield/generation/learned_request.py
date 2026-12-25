"""Learn graph-size and optional category-count plans from opaque conditions."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from nodefield.generation.learned_inventory import _round_total
from nodefield.pipeline import RequestPlan


class LearnedRequestPlanner:
    """Predict a feasible inventory without assuming any q coordinate semantics.

    Fit on paired observed graph counts. Small condition vectors optionally
    receive polynomial features; high-dimensional conditions use regularized
    linear regression. Training batches may use their actual observed sizes
    rather than treating the predictor's errors as ground-truth sizes.
    """
    def __init__(self,capacity,*,degree=2,alpha=1e-5):
        self.capacity=int(capacity);self.degree=int(degree);self.alpha=float(alpha)
        if self.capacity<1 or self.degree not in (1,2) or self.alpha<=0:
            raise ValueError("Invalid learned planner settings")

    def fit(self,conditions,node_counts,edge_counts,inventory=None):
        q=np.asarray(conditions,dtype=float)
        n=np.asarray(node_counts,dtype=int);e=np.asarray(edge_counts,dtype=int)
        if q.ndim!=2 or len(q)<2 or n.shape!=(len(q),) or e.shape!=(len(q),) or not np.isfinite(q).all():
            raise ValueError("Expected finite paired condition/count rows")
        if np.any(n<1) or np.any(n>self.capacity) or np.any(e<n-1) or np.any(e>n*(n-1)//2):
            raise ValueError("Observed graph inventory is not feasible/connected")
        y=np.column_stack((n,e))
        self.n_types=0
        if inventory is not None:
            inv=np.asarray(inventory,dtype=float)
            if inv.ndim!=2 or len(inv)!=len(n) or np.any(inv<0) or not np.allclose(inv.sum(1),n):
                raise ValueError("Invalid observed category inventories")
            self.n_types=inv.shape[1]
            y=np.column_stack((y,inv))
        transforms=[StandardScaler()]
        if self.degree==2 and q.shape[1]<=16:
            transforms.append(PolynomialFeatures(degree=2,include_bias=False))
        self.model=make_pipeline(*transforms,Ridge(alpha=self.alpha)).fit(q,y)
        self.minimum_nodes=int(n.min());self.condition_dim=q.shape[1]
        return self

    def _predict(self,q):
        q=np.atleast_2d(np.asarray(q,dtype=np.float32))
        if q.shape[1]!=self.condition_dim or not np.isfinite(q).all():
            raise ValueError("Unexpected condition shape")
        return q,self.model.predict(q)

    def _inventory(self,pred,n):
        return (np.stack([_round_total(v,k) for v,k in zip(pred[:,2:],n)])
                if self.n_types else None)

    def __call__(self,conditions):
        q,pred=self._predict(conditions)
        n=np.clip(np.rint(pred[:,0]).astype(int),self.minimum_nodes,self.capacity)
        e=np.clip(np.rint(pred[:,1]).astype(int),n-1,n*(n-1)//2)
        return RequestPlan(n,e,self._inventory(pred,n),reverse_target=q)

    def training_plan(self,conditions,node_counts,edge_counts):
        q,pred=self._predict(conditions)
        n=np.asarray(node_counts,dtype=int);e=np.asarray(edge_counts,dtype=int)
        return RequestPlan(n,e,self._inventory(pred,n),reverse_target=q)
