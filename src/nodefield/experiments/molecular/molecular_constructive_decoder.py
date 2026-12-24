"""Fast opt-in connected, valence-constrained graph construction.

This is an approximate alternative to the all-pair MILP, not an equivalent
optimizer. It never consumes target adjacency, only the learned pair scores,
atom assignments, predicted degrees, exact NSPPK-derived edge count and soft
bond inventory. Each proposal builds a connected single-bond spanning tree
under valence capacities, adds cycles, then greedily upgrades bond orders.
Multiple seeded starts reduce sensitivity to the greedy ordering; score and
chemistry validation select the best feasible result.

It can be used as an explicit fallback or fast proposal when the MILP becomes
unaffordable. Hard required degree/neighbor-inventory restrictions belong to
the original exact decoder; this simpler interface does not accept them.
"""
from __future__ import annotations

import numpy as np

from conditional_node_field_graph_generator.domains.molecular_features import MAX_VALENCE


def _tree_from_rank(n, i, j, rank, valence):
    """Connected forest construction with an invariant on remaining capacity."""
    parent=np.arange(n);size=np.ones(n,int)
    component_slack=valence.copy()
    remaining=valence.copy();chosen=np.zeros(len(i),bool)
    components=n
    def root(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]];v=parent[v]
        return v
    # An edge skipped because it would close an isolated saturated component
    # may become viable after one component grows; scan again if needed.
    while components>1:
        progress=False
        for k in rank:
            u,v=int(i[k]),int(j[k])
            if not remaining[u] or not remaining[v] or chosen[k]:
                continue
            x,y=root(u),root(v)
            if x==y:
                continue
            slack=component_slack[x]+component_slack[y]-2
            if components>2 and slack<=0:
                continue
            chosen[k]=True
            remaining[u]-=1;remaining[v]-=1
            if size[x]<size[y]:x,y=y,x
            parent[y]=x;size[x]+=size[y];component_slack[x]=slack
            components-=1;progress=True
            if components==1:
                return chosen,remaining
        if not progress:
            return None,None
    return chosen,remaining


def _soft_cost(orders, i,j,odds,degree_target,bond_prior,n):
    k=np.flatnonzero(orders)
    degrees=np.bincount(np.r_[i[k],j[k]],minlength=n)
    cost=-float(odds[k,orders[k]-1].sum())+.75*float(np.abs(degrees-degree_target).sum())
    if bond_prior is not None:
        cost+=.75*float(np.abs(np.bincount(orders,minlength=4)[1:]-bond_prior).sum())
    return cost


def construct_typed_graph(atoms,prob,degree_target,edge_target,*,required_edge_count=None,
                          bond_count_prior=None,restarts=6,seed=914):
    """Return a valid connected heuristic graph, or (atoms, None).

    For exact edge count this will never relax the requested N/E, including
    on failure. Learned atom labels remain immutable, as in the MILP.
    """
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule
    atoms=np.asarray(atoms,dtype=int);n=len(atoms)
    if n<2:return atoms,None
    if not isinstance(restarts,(int,np.integer)) or restarts<1:
        raise ValueError("restarts must be positive")
    i,j=np.triu_indices(n,1);m=len(i)
    p=np.asarray(prob,dtype=float)
    if p.shape!=(m,4) or not np.isfinite(p).all():
        raise ValueError("Expected finite nonbond/single/double/triple pair probabilities")
    valence=MAX_VALENCE[atoms].copy()
    d=np.asarray(degree_target,dtype=float)
    if d.shape!=(n,) or not np.isfinite(d).all():
        raise ValueError("Expected one finite degree target per atom")
    d=np.clip(d,1,valence)
    if not np.isfinite(edge_target):raise ValueError("Expected finite edge target")
    if bond_count_prior is not None:
        bond_count_prior=np.asarray(bond_count_prior,dtype=float)
        if bond_count_prior.shape!=(3,) or not np.isfinite(bond_count_prior).all() or np.any(bond_count_prior<0):
            raise ValueError("Expected three nonnegative predicted bond counts")
    if required_edge_count is not None:
        if (not np.isfinite(required_edge_count) or int(required_edge_count)!=required_edge_count
                or not n-1<=required_edge_count<=m):
            raise ValueError("Required edge count must be an integer compatible with connectivity and graph size")
        e=int(required_edge_count)
    else:
        target=max(n-1,float(edge_target))
        if bond_count_prior is not None:target=.5*target+.5*float(bond_count_prior.sum())
        e=int(np.clip(np.rint(target),n-1,m))
    if e>valence.sum()//2:return atoms,None
    odds=np.log(np.maximum(p[:,1:],1e-6))-np.log(np.maximum(p[:,:1],1e-6))
    allowed=np.arange(1,4)[None]<=np.minimum(valence[i],valence[j])[:,None]
    existence=np.log(np.maximum(np.sum(np.where(allowed,p[:,1:],0.),axis=1),1e-6))-np.log(np.maximum(p[:,0],1e-6))
    rng=np.random.default_rng(seed)
    best=None;best_cost=np.inf
    for attempt in range(restarts):
        # The first pass is deterministic best-first; later starts explore
        # near ties and alternate the soft degree prior strength.
        noise=0. if attempt==0 else .12*(1+attempt//2)*rng.gumbel(size=m)
        degree_bonus=.18*(d[i]+d[j]) if attempt%2==0 else .04*(d[i]+d[j])
        rank=np.argsort(-(existence+degree_bonus+noise),kind="stable")
        chosen,left=_tree_from_rank(n,i,j,rank,valence)
        if chosen is None:continue
        deg=valence-left
        # Add precisely E-(N-1) cycles. Degree improvement and learned
        # edge existence guide the ranking, but valence is always hard.
        for _ in range(e-n+1):
            possible=(~chosen)&(left[i]>0)&(left[j]>0)
            options=np.flatnonzero(possible)
            if not len(options):break
            gain=np.abs(deg-d)-np.abs(deg+1-d)
            score=existence[options]+.75*(gain[i[options]]+gain[j[options]])
            if attempt:score+=.12*rng.gumbel(size=len(options))
            k=options[np.argmax(score)]
            chosen[k]=True;left[i[k]]-=1;left[j[k]]-=1;deg[i[k]]+=1;deg[j[k]]+=1
        if chosen.sum()!=e:continue
        orders=chosen.astype(np.int8)
        k=np.flatnonzero(chosen);u,v=i[k],j[k]
        # Starting from singles gives a connected, valence-feasible topology.
        # Choose beneficial direct 1->2 / 1->3 / 2->3 upgrades under remaining
        # endpoint capacities and the original typed-edge soft objective.
        counts=np.bincount(orders,minlength=4)[1:].astype(float)
        while True:
            best_gain=0.;selected=None
            previous=orders[k].astype(int)
            for new in (2,3):
                delta=new-previous
                ok=(delta>0)&(left[u]>=delta)&(left[v]>=delta)
                candidates=np.flatnonzero(ok)
                if not len(candidates):continue
                gain=odds[k[candidates],new-1]-odds[k[candidates],previous[candidates]-1]
                if bond_count_prior is not None:
                    old_bucket=previous[candidates]-1
                    gain+=.75*(np.abs(counts[old_bucket]-bond_count_prior[old_bucket])-
                                np.abs(counts[old_bucket]-1-bond_count_prior[old_bucket])+
                                abs(counts[new-1]-bond_count_prior[new-1])-
                                abs(counts[new-1]+1-bond_count_prior[new-1]))
                index=int(np.argmax(gain))
                if float(gain[index])>best_gain+1e-10:
                    best_gain=float(gain[index]);selected=(int(candidates[index]),new)
            if selected is None:break
            pos,new=selected;edge=k[pos];old=int(orders[edge]);delta=new-old
            orders[edge]=new;left[u[pos]]-=delta;left[v[pos]]-=delta
            counts[old-1]-=1;counts[new-1]+=1
        a=np.zeros((n,n),dtype=np.int8);a[i,j]=orders;a[j,i]=orders
        if molecule(atoms,a,allow_aromatic=True) is None:
            continue
        cost=_soft_cost(orders,i,j,odds,d,bond_count_prior,n)
        if cost<best_cost:
            best=a;best_cost=cost
    return atoms,best


def solve_adaptive_typed_graph(atoms,prob,degree_target,edge_target,*,required_edge_count,
                               bond_count_prior=None,time_limit=4.,candidate_limit=8,
                               size_threshold=20,restarts=6,seed=914,diagnostics=None):
    """Opt-in size-adaptive initialization, keeping valid solver outcomes.

    Up to size_threshold, use the ordinary all-pair MILP. Above it, use its
    screened top-k + full-fallback policy. Only when that solver produces no
    exact-N/E chemically valid graph, invoke the constructive decoder. The
    final fallback is approximate but never relaxes the graph constraints.

    The MILP budget is shared by its screened/full stages; HiGHS startup or
    presolve may slightly exceed its time limit. Constructive fallback is
    additional bounded work. Diagnostics separates the two costs.
    """
    import time
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph,molecule
    n=len(atoms)
    if required_edge_count is None or not np.isfinite(required_edge_count) or int(required_edge_count)!=required_edge_count:
        raise ValueError("Adaptive typed decoding requires one exact inferred edge count")
    e=int(required_edge_count)
    t=time.perf_counter();info={}
    selected="all_pairs" if n<=size_threshold else "screened"
    kw=dict(required_edge_count=e,bond_count_prior=bond_count_prior,time_limit=time_limit,diagnostics=info)
    if selected=="screened":kw["candidate_limit"]=candidate_limit
    atoms,a=solve_typed_graph(atoms,prob,degree_target,edge_target,**kw)
    solver_seconds=time.perf_counter()-t
    def invalid_reason(matrix):
        if matrix is None:return "no_valid_milp_incumbent"
        if len(matrix)!=n or np.count_nonzero(np.triu(matrix,1))!=e:return "incorrect_required_counts"
        if molecule(atoms,matrix,allow_aromatic=True) is None:return "invalid_chemistry"
        return None
    reason=invalid_reason(a);fallback_seconds=0.
    if reason is not None:
        now=time.perf_counter()
        atoms,a=construct_typed_graph(atoms,prob,degree_target,edge_target,required_edge_count=e,
                                      bond_count_prior=bond_count_prior,restarts=restarts,seed=seed)
        fallback_seconds=time.perf_counter()-now
        if invalid_reason(a) is not None:a=None
    if diagnostics is not None:
        diagnostics.update(policy="adaptive",n=int(n),edge_count=e,solver_mode=selected,
                           solver_seconds=solver_seconds,screened_full_fallback=bool(info.get("fallback_used",False)),
                           candidate_pairs=info.get("candidate_pairs"),total_pairs=info.get("total_pairs"),
                           milp_calls=int(info.get("milp_calls",0)),constructive_called=reason is not None,
                           constructive_reason=reason,constructive_seconds=fallback_seconds,
                           final_valid=a is not None,seconds=time.perf_counter()-t)
    return atoms,a
