"""Learn stable count constraints from arbitrary discrete node/edge categories.

A representation of the data's conditional inventory, not a graph grammar.
Repeated inputs reveal which linear combinations of category counts are stable.
Equivalent rows in the within-condition covariance nullspace identify sets of
labels whose combined counts do not fluctuate. A polynomial regressor is
selected by class-disjoint CV, and hard constraints are only exposed for
near-perfectly predictable aggregate counts.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import KFold

def _round_total(pred,total):
    """Nearest nonnegative integer counts whose sum is exactly total."""
    p=np.asarray(pred,float);z=np.zeros(len(p),int)
    for _ in range(int(total)):
        z[(2*(z-p)+1).argmin()]+=1
    return z

def _fit_polynomial(q,y,seed=81):
    q=np.asarray(q,float);y=np.asarray(y,float)
    if len(q)<5:raise ValueError('At least five distinct conditions required')
    kf=KFold(min(5,len(q)),shuffle=True,random_state=seed)
    def create(degree):
        return make_pipeline(StandardScaler(),PolynomialFeatures(degree,include_bias=False),LinearRegression())
    scores={}
    for degree in (1,2):
        pred=np.empty_like(y)
        for a,b in kf.split(q):
            model=create(degree).fit(q[a],y[a]);pred[b]=model.predict(q[b])
        scores[degree]=(float(np.mean(np.abs(pred-y))),float(np.mean(np.abs(pred-y)<.49)))
    chosen=min(scores,key=lambda d:(scores[d][0]+1e-9*d,d))
    return create(chosen).fit(q,y),chosen,scores[chosen]

class LearnedLabelInventory:
    """Learn category group totals and optionally inter-group edge totals.

    The grouping itself is entirely learned from repeated q training records.
    No semantic group names or labels-to-motif mapping are accepted.
    """
    def fit(self,q,labels,mask,adjacency=None,n_labels=None,n_edge_types=None):
        q=np.asarray(q,float);labels=np.asarray(labels,int);mask=np.asarray(mask,bool)
        n_labels=int(n_labels if n_labels is not None else labels[mask].max()+1)
        self.n_labels=n_labels
        hist=np.stack([np.bincount(x[m],minlength=n_labels) for x,m in zip(labels,mask)])
        uq,inv=np.unique(q,axis=0,return_inverse=True)
        mean=np.stack([hist[inv==i].mean(0) for i in range(len(uq))])
        if len(hist)<2*len(uq):raise ValueError('Repeated graphs per training condition needed')
        residual=hist-mean[inv]
        _,s,v=np.linalg.svd(residual,full_matrices=False)
        null=v[s<=max(1e-8,s[0]*1e-8 if len(s) else 1e-8)].T
        projector=null@null.T
        groups=[]
        for k in range(n_labels):
            match=next((g for g in groups if np.linalg.norm(projector[k]-projector[g[0]])<1e-7),None)
            if match is None:groups.append([k])
            else:match.append(k)
        self.groups=tuple(tuple(g) for g in groups)
        self.label_group=np.zeros(n_labels,int)
        for i,g in enumerate(groups):self.label_group[g]=i
        grouped=np.stack([hist[:,g].sum(1) for g in groups],axis=1)
        y=np.stack([grouped[inv==i].mean(0) for i in range(len(uq))])
        self.model,self.degree,self.cv=_fit_polynomial(uq,y)
        self.stable_groups=bool(np.max(np.abs(grouped-y[inv]))<1e-7 and self.cv[1]>=.98)
        self.pair_model=None;self.pair_groups=list(zip(*np.triu_indices(len(groups))))
        self.edge_type_prob=None
        if adjacency is not None:
            adj=np.asarray(adjacency,int)
            n_edge_types=int(n_edge_types if n_edge_types is not None else adj.max())
            counts=np.zeros((len(q),len(self.pair_groups)),float)
            pair_ix={p:i for i,p in enumerate(self.pair_groups)}
            type_counts=np.ones((len(groups),len(groups),n_edge_types))*.25
            for i,(x,m,a) in enumerate(zip(labels,mask,adj)):
                groups_for_nodes=self.label_group[x]
                for u,v in zip(*np.where(np.triu(a,1)>0)):
                    if not(m[u] and m[v]):continue
                    j,k=sorted((groups_for_nodes[u],groups_for_nodes[v]));counts[i,pair_ix[(j,k)]]+=1
                    type_counts[j,k,a[u,v]-1]+=1
                    if j!=k:type_counts[k,j,a[u,v]-1]+=1
            py=np.stack([counts[inv==i].mean(0) for i in range(len(uq))])
            self.pair_model,self.pair_degree,self.pair_cv=_fit_polynomial(uq,py)
            self.stable_pairs=bool(np.max(np.abs(counts-py[inv]))<1e-7 and self.pair_cv[1]>=.98)
            self.edge_type_prob=type_counts/type_counts.sum(-1,keepdims=True)
            observed=type_counts-.25
            # Only infer a hard type compatibility rule when at least 20
            # actual observations all agree. Otherwise leave all types open.
            deterministic=(observed.sum(-1)>=20)&((observed>0).sum(-1)==1)
            self.allowed_edge_types=np.where(deterministic[...,None],observed>0,True)
        return self

    def predict_groups(self,q,n):
        return _round_total(self.model.predict(np.atleast_2d(q))[0],n)

    def predict_pairs(self,q,e):
        if self.pair_model is None:return None
        pred=_round_total(self.pair_model.predict(np.atleast_2d(q))[0],e)
        return dict(zip(self.pair_groups,pred.tolist()))

    def assign(self,probabilities,q):
        """MAP allocation with learned group totals; choose actual category within group."""
        p=np.asarray(probabilities,float)
        if not self.stable_groups:return p.argmax(-1)
        counts=self.predict_groups(q,len(p));slots=np.repeat(np.arange(len(self.groups)),counts)
        best=np.stack([np.asarray(g)[p[:,g].argmax(1)] for g in self.groups],axis=1)
        cost=-np.log(np.maximum(p[np.arange(len(p))[:,None],best],1e-12))
        row,col=linear_sum_assignment(cost[:,slots]);ans=np.empty(len(p),int);ans[row]=best[row,slots[col]]
        return ans

    def adjust_edge_types(self,probabilities,labels,strength=1.,*,hard=False):
        """Augment conditional edge-type likelihood with learned empirical priors."""
        if self.edge_type_prob is None or not strength:return probabilities
        p=np.asarray(probabilities,float).copy();g=self.label_group[np.asarray(labels)]
        prior=self.edge_type_prob[g[:,None],g[None,:]]**strength
        if hard and hasattr(self,'allowed_edge_types'):prior=prior*self.allowed_edge_types[g[:,None],g[None,:]]
        r=p[...,1:]*prior
        total=r.sum(-1,keepdims=True);fallback=prior/np.maximum(prior.sum(-1,keepdims=True),1e-15)
        p[...,1:]=np.where(total>0,r/np.maximum(total,1e-15),fallback)*(1-p[...,0:1])
        return p
