"""Infer size and chemical inventory from a graph NSPPK vector alone."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import os
import numpy as np
import pandas as pd
from scipy.sparse import vstack,hstack,csr_matrix
from sklearn.preprocessing import normalize,StandardScaler,MaxAbsScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from joblib import Parallel,delayed,parallel_config
from nsppk import NSPPK

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    GRAPH_KERNEL,read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,
)
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_vector_statistics
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS,typed_graph,encode_graph_chunk

TARGETS=("size",*ELEMENTS,"single","double","triple")
MODES=("direction_forest","raw_forest","raw_ridge","raw_neighbor","absolute_ridge")


def inventory(case):
    bonds=case.adjacency[np.triu_indices(len(case.atoms),1)]
    return np.r_[len(case.atoms),np.bincount(case.atoms,minlength=len(ELEMENTS)),
                 np.bincount(bonds,minlength=4)[1:]].astype(float)


def round_count_distribution(values,total):
    total=int(total);a=np.maximum(np.asarray(values,dtype=float),0)
    if total<0 or not len(a):raise ValueError("Invalid inventory total")
    if not np.any(a):a=np.ones(len(a))
    raw=total*a/a.sum();out=np.floor(raw).astype(int)
    rank=np.argsort(-(raw-out),kind="stable");out[rank[:total-out.sum()]]+=1
    assert out.sum()==total
    return out


def discrete_inventory(pred,n=None):
    pred=np.asarray(pred,float);n=int(np.clip(np.rint(pred[0] if n is None else n),6,20))
    atoms=round_count_distribution(pred[1:1+len(ELEMENTS)],n)
    b=pred[1+len(ELEMENTS):]
    ne=int(np.clip(np.rint(np.maximum(b,0).sum()),n-1,min(n*(n-1)//2,3*n)))
    bonds=round_count_distribution(b,ne)
    return n,atoms,bonds


class InventoryHead:
    """Train-only multivariate predictor; inference accepts raw vector only."""
    def __init__(self,mode="raw_forest",workers=1,seed=914):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode;self.workers=workers;self.seed=seed

    def fit(self,q,y):
        q=csr_matrix(q,dtype=np.float32);self.y=np.asarray(y,float)
        direction=normalize(q)
        self.stats=StandardScaler().fit(raw_vector_statistics(q))
        if self.mode in ("direction_forest","raw_forest"):
            self.svd=TruncatedSVD(n_components=64,random_state=self.seed)
            z=self.svd.fit_transform(direction)
            self.scaler=StandardScaler().fit(z);self.scaler.scale_=np.maximum(self.scaler.scale_,.015)
            x=self.scaler.transform(z)
            if self.mode=="raw_forest":x=np.c_[x,self.stats.transform(raw_vector_statistics(q))]
            self.est=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,max_depth=20,max_features=.8,
                    n_jobs=self.workers,random_state=self.seed).fit(x,self.y)
        elif self.mode in ("raw_ridge","absolute_ridge"):
            if self.mode=="absolute_ridge":
                self.raw_scale=MaxAbsScaler().fit(q)
                base=self.raw_scale.transform(q)
            else:base=direction
            x=hstack([base,csr_matrix(self.stats.transform(raw_vector_statistics(q)))],format="csr")
            self.est=Ridge(alpha=1.,solver="lsqr").fit(x,self.y)
        elif self.mode=="raw_neighbor":
            self.bank=q
            self.bank_norm2=np.asarray(q.multiply(q).sum(axis=1)).ravel()
        return self

    def predict(self,q):
        q=csr_matrix(q,dtype=np.float32);direction=normalize(q)
        if self.mode in ("direction_forest","raw_forest"):
            x=self.scaler.transform(self.svd.transform(direction))
            if self.mode=="raw_forest":x=np.c_[x,self.stats.transform(raw_vector_statistics(q))]
            return self.est.predict(x)
        if self.mode in ("raw_ridge","absolute_ridge"):
            base=self.raw_scale.transform(q) if self.mode=="absolute_ridge" else direction
            x=hstack([base,csr_matrix(self.stats.transform(raw_vector_statistics(q)))],format="csr")
            return self.est.predict(x)
        result=[];k=min(32,len(self.y))
        for begin in range(0,q.shape[0],32):
            z=q[begin:begin+32]
            dist=np.maximum(0,np.asarray(z.multiply(z).sum(axis=1))+self.bank_norm2[None,:]
                              -2*(z@self.bank.T).toarray())
            ids=np.argpartition(dist,k-1,axis=1)[:,:k]
            selected=np.take_along_axis(dist,ids,axis=1)
            weights=1/np.maximum(np.sqrt(selected),1e-3)
            result.append((self.y[ids]*weights[...,None]).sum(1)/weights.sum(1)[:,None])
        return np.concatenate(result,axis=0)


def discrete_predictions(pred):
    result=[]
    for p in pred:
        n,atoms,bonds=discrete_inventory(p)
        result.append(np.r_[n,atoms,bonds])
    return np.asarray(result)


def metrics(pred,y):
    pred=discrete_predictions(pred)
    error=np.abs(pred-y)
    return dict(size_mae=float(error[:,0].mean()),size_exact=float((error[:,0]==0).mean()),
                atom_l1=float(error[:,1:1+len(ELEMENTS)].sum(1).mean()),
                bond_l1=float(error[:,1+len(ELEMENTS):].sum(1).mean()))


def run(manifest_path,output,sizes,workers,seed,modes=MODES):
    m=read_json_gz(manifest_path)
    train_smiles=m["train"][:max(sizes)]
    rng=np.random.default_rng(seed+17)
    unseen=[s for s in m["heldout"] if s not in m["targets"]]
    # Fixed larger held-out set for inventory evaluation; query subset identical
    # to the generation experiment. Selection is independent of model scores.
    extended=[unseen[i] for i in rng.choice(len(unseen),min(512,len(unseen)),replace=False)]
    all_smiles=train_smiles+m["targets"]+extended
    cases=executor_map(parse_case,all_smiles,workers);assert all(x is not None for x in cases)
    groups=np.array(executor_map(scaffold_group,cases[:len(train_smiles)],workers))
    test_groups=set(executor_map(scaffold_group,cases[len(train_smiles):],workers))
    assert not set(groups)&test_groups
    start=time.perf_counter()
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(cases[0].atoms,cases[0].adjacency)])
    chunks=[cases[i:i+128] for i in range(0,len(cases),128)]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        vectors=Parallel(n_jobs=workers,batch_size=1)(delayed(encode_graph_chunk)(
            [(c.atoms,c.adjacency) for c in chunk],kernel) for chunk in chunks)
    q=vstack(vectors).tocsr().astype(np.float32)
    print(f"Inventory experiment encoded {len(cases):,} graphs in {time.perf_counter()-start:.1f}s",flush=True)
    y=np.stack([inventory(c) for c in cases])
    hold=q[len(train_smiles):];hold_y=y[len(train_smiles):]
    rows=[];predictions=[];selected={}
    for size in sizes:
        X=q[:size];Y=y[:size];g=groups[:size]
        it,iv=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(X,Y,g))
        if len(iv)>512:iv=rng.choice(iv,512,replace=False)
        choices=[]
        for mode in modes:
            now=time.perf_counter()
            head=InventoryHead(mode,workers,seed).fit(X[it],Y[it])
            v=metrics(head.predict(X[iv]),Y[iv])
            risk=v["size_mae"]+.3*v["atom_l1"]+.3*v["bond_l1"]
            choices.append((risk,mode))
            rows.append(dict(train_size=size,method=mode,split="development",n=len(iv),**v,risk=risk))
            print(f"size={size} {mode} dev {v} in {time.perf_counter()-now:.1f}s",flush=True)
        selected[size]=min(choices)[1]
        for mode in modes:
            head=InventoryHead(mode,workers,seed).fit(X,Y)
            prediction=head.predict(hold)
            for split,indices in (("fixed_queries",np.arange(len(m["targets"]))),
                ("broader_heldout",np.arange(len(m["targets"]),len(hold_y)))):
                rows.append(dict(train_size=size,method=mode,split=split,n=len(indices),**metrics(prediction[indices],hold_y[indices]),risk=None))
            if mode==selected[size]:
                for i,(p,a) in enumerate(zip(prediction,hold_y)):
                    predictions.append(dict(train_size=size,method=mode,query=i,smiles=(m["targets"]+extended)[i],
                                            predicted=discrete_predictions([p])[0].tolist(),actual=a.tolist()))
        write_json_gz(output,dict(metadata=dict(seed=seed,source_manifest=str(manifest_path.name),target_columns=TARGETS,
            train_sizes=list(sizes),selected_on_development=selected,fixed_queries=m["targets"],broader_heldout=extended,
            graph_kernel=GRAPH_KERNEL),rows=rows,predictions=predictions))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/inventory-prediction.json.gz"))
    p.add_argument("--sizes",type=int,nargs="+",default=[1000,4000,16000])
    p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    p.add_argument("--seed",type=int,default=914)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    args=p.parse_args();run(args.cohort,args.output,args.sizes,args.workers,args.seed,args.modes)
