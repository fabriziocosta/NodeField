"""Globalized additive-root multiset selection on the same saved query banks.

Relax integer multiplicities to product-of-simplex weights with exact atom
counts, solve the continuous raw NSPPK least-squares problem approximately
by Frank-Wolfe, then round within each atom type, polish by coordinate
exchange, and allow coordinated two-node exchanges. The continuous
relaxation is a lower-bound guide, not a claim of actual graph realization.
"""
from __future__ import annotations
import argparse,os,time,warnings
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.sparse import csr_matrix,eye,hstack,vstack
from scipy.optimize import milp,Bounds,LinearConstraint
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz
from conditional_node_field_graph_generator.experiments.replay_molecular_root_neighbors import find_bank_rows
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import eval_root_dictionary
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_root_dictionary

def raw_residual(B,sel,q):
    return np.asarray(B[sel].sum(0)).ravel()-q

def frank_wolfe(B,q,bank_labels,labels,initial,steps=120):
    """Product-of-simplex relaxation; exact per-label multiplicities."""
    w=np.bincount(initial,minlength=B.shape[0]).astype(float)
    groups=np.unique(labels);counts=np.array([(labels==a).sum() for a in groups])
    ids=[np.flatnonzero(bank_labels==a) for a in groups]
    total=np.asarray(B.T@w).ravel()
    lower_bound=0.
    for _ in range(steps):
        residual=total-q
        gradient=np.asarray(B@residual).ravel()
        chosen=np.array([x[np.argmin(gradient[x])] for x in ids],int)
        vertex=np.zeros_like(w);vertex[chosen]=counts
        v=np.asarray(B.T@vertex).ravel();d=v-total
        den=np.square(d).sum()
        # Convexity gives a rigorous lower bound from the Frank-Wolfe
        # duality gap, for the relaxed squared-L2 objective.
        current=float(np.square(residual).sum());gap=max(0.,-2*float(np.sum(residual*d)))
        lower_bound=max(lower_bound,current-gap,0.)
        if den<=1e-15 or gap<=1e-12:break
        alpha=float(np.clip(-np.sum(residual*d)/den,0,1))
        if alpha<1e-12:break
        w=(1-alpha)*w+alpha*vertex;total=total+alpha*d
    return w,float(np.linalg.norm(total-q)/np.linalg.norm(q)),float(np.sqrt(lower_bound)/np.linalg.norm(q))

def round_weights(w,bank_labels,labels,rng,deterministic=False):
    out=[]
    for a in np.unique(labels):
        ix=np.flatnonzero(bank_labels==a);count=int((labels==a).sum())
        p=np.maximum(w[ix],0);p=p*count/max(p.sum(),1e-12)
        floor=np.floor(p+1e-9).astype(int);selected=np.repeat(ix,floor)
        remain=count-len(selected)
        if remain<0:raise RuntimeError("Rounded relaxed weights exceeded requested count.")
        if remain:
            frac=np.maximum(p-floor,0.)
            if deterministic:j=np.argsort(-frac)[:remain]
            elif np.count_nonzero(frac>0)>=remain:j=rng.choice(len(ix),remain,replace=False,p=frac/frac.sum())
            else:j=rng.choice(len(ix),remain,replace=True,p=p/p.sum())
            selected=np.r_[selected,ix[j]]
        out.extend(selected.tolist())
    return np.asarray(out,int)

def coordinate_exchange(B,q,bank_labels,labels,initial,rng,passes=8):
    selected=np.asarray(initial,int).copy()
    choices=[np.flatnonzero(bank_labels==t) for t in labels]
    norm=np.asarray(B.multiply(B).sum(1)).ravel()
    r=raw_residual(B,selected,q)
    for _ in range(passes):
        changes=0
        for i in rng.permutation(len(labels)):
            old=selected[i];oldvec=B[old].toarray().ravel();rest=r-oldvec;ix=choices[i]
            cost=norm[ix]+2*np.asarray(B[ix]@rest).ravel()
            j=int(ix[np.argmin(cost)])
            if cost.min()<norm[old]+2*float(np.asarray(B[old]@rest).item())-1e-8:
                r=rest+B[j].toarray().ravel();selected[i]=j;changes+=1
        if not changes:break
    return selected,r

def pair_exchange(B,q,bank_labels,labels,initial,steps=12,top=6):
    selected=np.asarray(initial,int).copy();r=raw_residual(B,selected,q)
    norms=np.asarray(B.multiply(B).sum(1)).ravel()
    for _ in range(steps):
        deltas=[];slots=[];candidates=[];linear=[]
        for i,t in enumerate(labels):
            old=selected[i];oldv=B[old].toarray().ravel();rest=r-oldv
            ix=np.flatnonzero(bank_labels==t)
            cost=norms[ix]+2*np.asarray(B[ix]@rest).ravel()
            picks=ix[np.argsort(cost)[:top]]
            v=B[picks].toarray()-oldv[None,:]
            deltas.append(v);slots.extend([i]*len(picks));candidates.extend(picks)
            linear.extend((v*v).sum(1)+2*(v*r[None,:]).sum(1))
        D=np.concatenate(deltas);slots=np.asarray(slots);candidates=np.asarray(candidates);lin=np.asarray(linear)
        joint=lin[:,None]+lin[None,:]+2*(D@D.T)
        joint[(slots[:,None]==slots[None,:])]=np.inf
        a,b=np.unravel_index(np.argmin(joint),joint.shape)
        if joint[a,b]>=-1e-8:break
        selected[slots[a]]=candidates[a];selected[slots[b]]=candidates[b]
        r=raw_residual(B,selected,q)
    return selected,r

def restricted_integer_fit(B,q,bank_labels,labels,best,w,time_limit=5.):
    """Weighted-L1 MILP over active relaxed roots and promising alternatives.

    Exact atom multiplicities, integer root selection, explicit residual
    slacks. Use the relaxed support plus the current root set and local
    alternatives as a restricted column pool. The resulting integer set
    is subsequently polished using the actual raw L2 objective.
    """
    residual=raw_residual(B,best,q);norm=np.asarray(B.multiply(B).sum(1)).ravel()
    candidates=list(np.flatnonzero(w>1e-7))+list(best)
    for i,t in enumerate(labels):
        ix=np.flatnonzero(bank_labels==t);rest=residual-B[best[i]].toarray().ravel()
        scores=norm[ix]+2*np.asarray(B[ix]@rest).ravel()
        candidates.extend(ix[np.argsort(scores)[:12]].tolist())
    ix=np.unique(candidates);A=B[ix];m=len(ix);D=B.shape[1]
    groups=np.unique(labels);counts=np.array([(labels==a).sum() for a in groups])
    atom_matrix=csr_matrix(np.stack([(bank_labels[ix]==a).astype(float) for a in groups]))
    mat=vstack([hstack([A.T,eye(D),-eye(D)]),
                hstack([atom_matrix,csr_matrix((len(groups),2*D))])]).tocsr()
    rhs=np.r_[q,counts]
    weights=np.maximum(np.abs(residual),1.);weights=weights/weights.mean()
    ub=np.r_[[np.count_nonzero(labels==t) for t in bank_labels[ix]],np.full(2*D,np.inf)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected*")
        result=milp(np.r_[np.zeros(m),weights,weights],integrality=np.r_[np.ones(m),np.zeros(2*D)],
                    bounds=Bounds(np.zeros(m+2*D),ub),constraints=LinearConstraint(mat,rhs,rhs),
                    options={"time_limit":float(time_limit),"mip_rel_gap":.05,"threads":1})
    if result.x is None or np.max(np.abs(result.x[:m]-np.rint(result.x[:m])))>1e-5:return best,False
    n=np.rint(result.x[:m]).astype(int);selected=np.repeat(ix,n)
    if len(selected)!=len(labels) or not np.array_equal(np.sort(bank_labels[selected]),labels):return best,False
    return selected[np.argsort(bank_labels[selected],kind="stable")],True

def optimize(B,q,bank_labels,labels,initial,seed,*,rounds=8,use_milp=False):
    B=csr_matrix(B,dtype=np.float64);q=np.asarray(q,dtype=np.float64)
    rng=np.random.default_rng(seed);w,relax,lower=frank_wolfe(B,q,bank_labels,labels,initial)
    best,br=coordinate_exchange(B,q,bank_labels,labels,initial,rng)
    candidates=[round_weights(w,bank_labels,labels,rng,True)]
    candidates.extend(round_weights(w,bank_labels,labels,rng) for _ in range(rounds-1))
    for x in candidates:
        sel,r=coordinate_exchange(B,q,bank_labels,labels,x,rng)
        if np.square(r).sum()<np.square(br).sum():best,br=sel,r
    # Coordinated exchanges can move out of the one-coordinate local optimum.
    best,br=pair_exchange(B,q,bank_labels,labels,best)
    milp_feasible=False
    if use_milp:
        integer,milp_feasible=restricted_integer_fit(B,q,bank_labels,labels,best,w)
        if milp_feasible:
            integer,r=coordinate_exchange(B,q,bank_labels,labels,integer,rng)
            integer,r=pair_exchange(B,q,bank_labels,labels,integer)
            if np.square(r).sum()<np.square(br).sum():best,br=integer,r
    norm=np.linalg.norm(q);ini=float(np.linalg.norm(raw_residual(B,initial,q))/norm);end=float(np.linalg.norm(br)/norm)
    assert end<=ini+1e-8
    return best,dict(initial_root_l2=ini,continuous_root_l2=relax,relaxation_lower_bound=lower,root_sum_l2=end,milp_feasible=milp_feasible)

def run(source,out,variants,budget,workers,rounds,draws,neighbors=False,use_milp=False):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    with (source/"root-banks.pkl").open("rb") as f:d=load_trusted_artifact(f)
    path=source/"evaluation-model.pkl"
    jobs=[]
    for p,t,r in d["tasks"]:
        if r["variant"] not in variants or r["draw"]>=draws:continue
        q,atoms,z,degree,bonds,edges,a0,*_=p
        if a0 is not None:raise ValueError("Expected root-selected node proposal.")
        bank=d["banks"][r["target_id"]];initial=find_bank_rows(z,bank,atoms,degree)
        jobs.append((p,t,r,bank,initial))
    request_seed=d["seed"]
    def match(job):
        p,t,r,bank,initial=job;q,atoms,z,degree,bonds,edges,a0,*_=p
        sel,diag=optimize(bank["bank"],q,bank["labels"],atoms,initial,request_seed+r["target_id"]*100+r["draw"],rounds=rounds,use_milp=use_milp)
        raw=bank["bank"][sel];deg=np.asarray(raw[:,1].toarray()).ravel();z=bank["embeddings"][sel]
        suffix=("_milp" if use_milp else "_globalized")+("_neighbors" if neighbors else "")
        req={**r,**diag,"variant":r["variant"]+suffix}
        if neighbors:
            return (q,atoms,z,deg,bonds,edges,None,bank["neighbors"][sel],False),t,req
        return (q,atoms,z,deg,bonds,edges,None),t,req
    # Avoid serializing the entire saved dictionary for each worker.
    # Jobs carry only their query-specific bank; the optimization is
    # bounded and cheap enough to do here when memory pressure is high.
    tasks=[];now=time.perf_counter()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        stream=Parallel(n_jobs=min(workers,8),prefer="threads",return_as="generator_unordered")(delayed(match)(job) for job in jobs)
        for i,task in enumerate(stream,1):
            tasks.append(task)
            if i%8==0 or i==len(jobs):print(f"Global root matching {i}/{len(jobs)} in {time.perf_counter()-now:.1f}s",flush=True)
    tasks.sort(key=lambda task:(task[2]["variant"],task[2]["target_id"],task[2]["draw"]))
    variants=[v+("_milp" if use_milp else "_globalized")+("_neighbors" if neighbors else "") for v in variants]
    del jobs,d
    import psutil,gc;gc.collect()
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    print(f"Global root decode {len(tasks)} / {w} workers",flush=True)
    rows=[];now=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        if w==1:
            with path.open("rb") as f:gen=load_trusted_artifact(f)
            stream=(eval_root_dictionary(gen,p,t,r,budget,914+r["target_id"]*draws+r["draw"]) for p,t,r in tasks)
        else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as="generator_unordered")(
            delayed(evaluate_root_dictionary)(p,t,r,budget,914+r["target_id"]*draws+r["draw"]) for p,t,r in tasks)
        for i,x in enumerate(stream,1):
            rows.extend(x)
            if i%8==0 or i==len(tasks):print(f"Root decode {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    meta=read_json_gz(source/"challenge.json.gz")["metadata"]
    meta=dict(meta,variants=variants,draws=draws,budget=budget,rounds=rounds)
    write_json_gz(out/"challenge.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE {len(rows)} outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--variants",nargs="+",default=["root_sum"]);p.add_argument("--workers",type=int,default=8)
    p.add_argument("--budget",type=int,default=64);p.add_argument("--rounds",type=int,default=8);p.add_argument("--draws",type=int,default=1)
    p.add_argument("--neighbors",action="store_true")
    p.add_argument("--milp",action="store_true")
    a=p.parse_args();run(a.source,a.output,a.variants,a.budget,a.workers,a.rounds,a.draws,a.neighbors,a.milp)
