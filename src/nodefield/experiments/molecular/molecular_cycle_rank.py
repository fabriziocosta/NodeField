"""Predict the independent cycle count from a graph-level NSPPK vector.

For connected graphs the cycle rank is E-N+1. Learn it directly rather than
subtract separately rounded inventory predictions. Only training graphs
are used to fit or select the estimator; query structure is metric-only.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,hstack,vstack
from sklearn.preprocessing import normalize,StandardScaler,MaxAbsScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupShuffleSplit
from joblib import Parallel,delayed,parallel_config
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,GRAPH_KERNEL
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,encode_graph_chunk,ELEMENTS
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_vector_statistics
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import InventoryHead,inventory,discrete_predictions

MODES=("direction_ridge","raw_ridge","raw_logistic","raw_forest")

def cycle_rank(c):
    return int(np.count_nonzero(np.triu(c.adjacency,1))-len(c.atoms)+1)

class CycleRankHead:
    def __init__(self,mode="raw_ridge",seed=914,workers=1):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode;self.seed=seed;self.workers=workers

    def _features(self,q,fit=False):
        q=csr_matrix(q,dtype=np.float64)
        stat=raw_vector_statistics(q)
        if fit:self.stats=StandardScaler().fit(stat)
        stats=self.stats.transform(stat)
        if self.mode=="direction_ridge":
            return hstack([normalize(q),csr_matrix(stats)],format="csr")
        # Absolute feature mass is useful: cycle rank is an extensive graph
        # quantity, not determined by direction alone.
        if fit:self.scale=MaxAbsScaler().fit(q)
        raw=self.scale.transform(q)
        if self.mode=="raw_forest":
            if fit:self.svd=TruncatedSVD(n_components=min(96,q.shape[0]-1,q.shape[1]-1),random_state=self.seed).fit(raw)
            return np.c_[self.svd.transform(raw),stats]
        return hstack([raw,csr_matrix(stats)],format="csr")

    def fit(self,q,y):
        y=np.asarray(y,int);self.max_rank=int(y.max())
        if np.any(y<0):raise ValueError("Cycle rank requires connected graphs")
        x=self._features(q,True)
        if self.mode.endswith("ridge"):
            self.est=Ridge(alpha=1.,solver="lsqr").fit(x,y)
        elif self.mode=="raw_forest":
            self.est=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,max_features=.8,
                         n_jobs=self.workers,random_state=self.seed).fit(x,y)
        else:
            self.est=LogisticRegression(C=5.,max_iter=350,random_state=self.seed).fit(x,y)
        return self

    def predict(self,q):
        p=self.est.predict(self._features(q))
        return np.clip(np.rint(p),0,self.max_rank).astype(int)

def metrics(p,y):
    p,y=np.asarray(p),np.asarray(y)
    return dict(mae=float(np.abs(p-y).mean()),exact=float((p==y).mean()),
                mean_pred=float(p.mean()),mean_true=float(y.mean()),
                tree_pred=float((p==0).mean()),tree_true=float((y==0).mean()),
                cyclic_recall=float((p[y>0]>0).mean()) if (y>0).any() else None)

def run(cohort,output,size,workers,seed):
    m=read_json_gz(cohort);rng=np.random.default_rng(seed+17)
    unseen=[s for s in m["heldout"] if s not in m["targets"]]
    held=[unseen[i] for i in rng.choice(len(unseen),min(512,len(unseen)),replace=False)]
    train=m["train"][:size];queries=m["targets"]+held
    cases=executor_map(parse_case,train+queries,workers)
    groups=np.asarray(executor_map(scaffold_group,cases[:size],workers))
    assert not set(groups)&set(executor_map(scaffold_group,cases[size:],workers))
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(cases[0].atoms,cases[0].adjacency)])
    chunks=[cases[i:i+128] for i in range(0,len(cases),128)]
    t=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        q=vstack(Parallel(n_jobs=workers,batch_size=1)(delayed(encode_graph_chunk)(
            [(c.atoms,c.adjacency) for c in chunk],kernel) for chunk in chunks)).tocsr()
    print(f"Encoded {len(cases):,} graphs in {time.perf_counter()-t:.1f}s",flush=True)
    y=np.array([cycle_rank(c) for c in cases]); x=q[:size];yt=y[:size]
    it,iv=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(x,yt,groups))
    if len(iv)>512:iv=rng.choice(iv,512,replace=False)
    rows=[];choices=[]
    for mode in MODES:
        t=time.perf_counter()
        h=CycleRankHead(mode,seed,workers).fit(x[it],yt[it])
        v=metrics(h.predict(x[iv]),yt[iv]);rows.append(dict(method=mode,split="development",n=len(iv),**v))
        choices.append((v["mae"],-v["exact"],mode))
        print(mode,v,f"{time.perf_counter()-t:.1f}s",flush=True)
    selected=min(choices)[2];predictions={}
    for mode in MODES:
        h=CycleRankHead(mode,seed,workers).fit(x,yt)
        predictions[mode]=h.predict(q[size:])
    inv=InventoryHead("raw_ridge",workers,seed).fit(x,np.stack([inventory(c) for c in cases[:size]]))
    p=discrete_predictions(inv.predict(q[size:]))
    predictions["inventory_difference"]=p[:,1+len(ELEMENTS):].sum(1)-p[:,0]+1
    for mode,p in predictions.items():
        for split,i in (("fixed_queries",np.arange(len(m["targets"]))),
                         ("broader_heldout",np.arange(len(m["targets"]),len(queries)))):
            rows.append(dict(method=mode,split=split,n=len(i),**metrics(p[i],y[size:][i])))
    out=dict(metadata=dict(train_size=size,seed=seed,selected=selected,queries=queries,graph_kernel=GRAPH_KERNEL),
             rows=rows,predictions=[dict(smiles=s,actual=int(y[size+i]),**{k:int(v[i]) for k,v in predictions.items()}) for i,s in enumerate(queries)])
    write_json_gz(output,out)
    print("Selected",selected,flush=True)
    for r in rows:
        if r["split"]=="broader_heldout":print(r,flush=True)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cycle-rank.json.gz"))
    p.add_argument("--size",type=int,default=16000);p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    p.add_argument("--seed",type=int,default=914);a=p.parse_args();run(a.cohort,a.output,a.size,a.workers,a.seed)
