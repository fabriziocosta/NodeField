"""Nested train-size curve for direct raw-NSPPK count extraction.

Train only on known graphs; evaluate all scaffold-heldout queries. A single
multioutput linear model estimates graph size, independent cycle rank, atom
type counts and bond type counts. Round coherently, conditioning integer
inventories on the inferred size and edge count, never the true ones.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,hstack,vstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MaxAbsScaler,StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from joblib import Parallel,delayed,parallel_config
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,parse_case,scaffold_group,executor_map,GRAPH_KERNEL
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,encode_graph_chunk,ELEMENTS
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory
from conditional_node_field_graph_generator.experiments.molecular_cycle_rank import cycle_rank
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_vector_statistics

def project_integer_counts(values,total):
    """Nearest nonnegative integer vector with given sum in squared distance."""
    v=np.asarray(values,float);total=int(total)
    if total<0 or not len(v) or not np.isfinite(v).all():raise ValueError("Invalid count projection")
    result=np.zeros(len(v),int)
    for _ in range(total):result[np.argmax(v-result)]+=1
    return result

def joint_discrete(raw):
    rows=[]
    for p in raw:
        n=int(np.clip(np.rint(p[0]),6,20));rank=int(np.clip(np.rint(p[-1]),0,n*(n-1)//2-n+1))
        e=n-1+rank
        atoms=project_integer_counts(p[1:1+len(ELEMENTS)],n)
        bonds=project_integer_counts(p[1+len(ELEMENTS):-1],e)
        rows.append(np.r_[n,atoms,bonds,rank])
    return np.asarray(rows)

def metrics(p,y):
    e=np.abs(p-y);k=len(ELEMENTS)
    return dict(size_exact=float((e[:,0]==0).mean()),size_mae=float(e[:,0].mean()),
               rank_exact=float((e[:,-1]==0).mean()),rank_mae=float(e[:,-1].mean()),
               atom_l1=float(e[:,1:k+1].sum(1).mean()),bond_l1=float(e[:,k+1:-1].sum(1).mean()),
               atom_exact=float((e[:,1:k+1].sum(1)==0).mean()),bond_exact=float((e[:,k+1:-1].sum(1)==0).mean()),
               all_exact=float((e.sum(1)==0).mean()))

class CountHead:
    def __init__(self,alpha):self.alpha=alpha
    def transform(self,q,fit=False):
        q=csr_matrix(q,dtype=np.float64);stats=raw_vector_statistics(q)
        if fit:self.scale=MaxAbsScaler().fit(q);self.stats=StandardScaler().fit(stats)
        return hstack([self.scale.transform(q),csr_matrix(self.stats.transform(stats))],format="csr")
    def fit(self,q,y):
        self.est=Ridge(alpha=self.alpha,solver="lsqr",tol=1e-6,max_iter=3000).fit(self.transform(q,True),y)
        return self
    def predict(self,q):return joint_discrete(self.est.predict(self.transform(q)))

def run(cohort,out,sizes,workers,seed):
    m=read_json_gz(cohort);n=max(sizes)
    train=m["train"][:n];held=m["heldout"]
    assert len(train)==n
    cases=executor_map(parse_case,train+held,workers)
    groups=np.array(executor_map(scaffold_group,cases[:n],workers))
    assert not set(groups)&set(executor_map(scaffold_group,cases[n:],workers))
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(cases[0].atoms,cases[0].adjacency)])
    chunks=[cases[i:i+128] for i in range(0,len(cases),128)];t=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        q=vstack(Parallel(n_jobs=workers,batch_size=1)(delayed(encode_graph_chunk)(
          [(c.atoms,c.adjacency) for c in chunk],kernel) for chunk in chunks)).tocsr()
    print(f"Encoded {len(cases):,} in {time.perf_counter()-t:.1f}s",flush=True)
    y=np.stack([np.r_[inventory(c),cycle_rank(c)] for c in cases])
    rows=[];pred=[];selected={};rng=np.random.default_rng(seed)
    fixed_idx=np.array([held.index(s) for s in m["targets"]])
    for size in sizes:
        x=q[:size];yt=y[:size];g=groups[:size]
        it,iv=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(x,yt,g))
        if len(iv)>512:iv=rng.choice(iv,512,replace=False)
        choices=[]
        for alpha in (1.,.1,.01):
            t=time.perf_counter();h=CountHead(alpha).fit(x[it],yt[it])
            v=metrics(h.predict(x[iv]),yt[iv]);rows.append(dict(train_size=size,alpha=alpha,split="development",n=len(iv),**v))
            risk=v["size_mae"]+v["rank_mae"]+.3*(v["atom_l1"]+v["bond_l1"])
            choices.append((risk,alpha));print(size,alpha,v,f"{time.perf_counter()-t:.1f}s",flush=True)
        alpha=min(choices)[1];selected[size]=alpha
        h=CountHead(alpha).fit(x,yt);pp=h.predict(q[n:])
        for split,ix in (("fixed_queries",fixed_idx),("all_heldout",np.arange(len(held)))):
            v=metrics(pp[ix],y[n:][ix]);rows.append(dict(train_size=size,alpha=alpha,split=split,n=len(ix),**v))
            print(size,alpha,split,v,flush=True)
        pred.extend(dict(train_size=size,smiles=s,actual=a.tolist(),predicted=p.tolist()) for s,a,p in zip(held,y[n:],pp))
        write_json_gz(out,dict(metadata=dict(sizes=sizes,selected_alpha=selected,seed=seed,holdout_count=len(held),
            features=["size",*ELEMENTS,"single","double","triple","cycle_rank"],fixed_targets=m["targets"]),rows=rows,predictions=pred))
    print("COMPLETE absolute count curve",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_extended/cohort.json.gz"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_nsppk_extended/absolute-count-curve.json.gz"))
    p.add_argument("--sizes",type=int,nargs="+",default=[1000,4000,16000,30000])
    p.add_argument("--workers",type=int,default=8);p.add_argument("--seed",type=int,default=914)
    a=p.parse_args();run(a.cohort,a.output,a.sizes,a.workers,a.seed)
