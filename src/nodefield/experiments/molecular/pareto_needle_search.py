"""Persistent molecular neighborhood search and cost-aware oracle evaluation."""
from __future__ import annotations

from collections import Counter,deque
from dataclasses import dataclass,replace
import time
import numpy as np

from nodefield.domains.molecular.mutation import MolecularNeighborhood,MolecularMutationSettings
from nodefield.domains.molecular.adapter import canonical_molecular_identity
from .needle_search import (
    SearchSettings,SearchResult,SearchRound,ScoredMolecule,mean_condition,
    DescriptorOracle,_SeededDeduplicator,
)


@dataclass(frozen=True)
class ParetoSearchSettings:
    mutation: MolecularMutationSettings=MolecularMutationSettings()
    exploration_weight: float=0.
    inventory_diversity: float=0.
    screen_factor: int=1
    surrogate_ridge: float=.005
    surrogate_max_rows: int=192
    exploration_fraction: float=.25
    neural_initial_rounds: int=0
    restart_patience: int=0
    pca_dimensions: int=16
    pca_sigma: float=.25
    acquisition: str="random"
    restart_mode: str="centroid"
    surrogate_blend: float=.65

    def __post_init__(self):
        if (self.exploration_weight<0 or self.inventory_diversity<0 or self.screen_factor<1
                or self.surrogate_ridge<=0 or self.surrogate_max_rows<4
                or not 0<=self.exploration_fraction<=1 or min(self.neural_initial_rounds,self.restart_patience)<0):
            raise ValueError("Invalid Pareto search settings")
        if self.acquisition not in ("random","uncertainty") or self.restart_mode not in ("centroid","surrogate") or not 0<=self.surrogate_blend<=1:
            raise ValueError("Invalid acquisition or neural restart mode")


def inventory_key(point):
    return (tuple(sorted(Counter(d["label"] for _,d in point.graph.nodes(data=True)).items())),
            point.graph.number_of_edges())


class PersistentExplorer:
    """Best-first neighborhood search with persistent no-replacement streams.

    Every valid canonical molecular identity, including infeasible and
    unscored reserve candidates, is suppressed thereafter. Parent streams
    remain available until exhausted instead of restarting each generation.
    """
    def __init__(self,initial,config,seed,feasibility=None):
        self.config=config
        self.rng=np.random.default_rng(seed)
        self.feasibility=feasibility
        self.seen={p.smiles for p in initial}
        self.streams={}
        self.inventory={}
        self.scale=max(float(np.std([p.distance for p in initial])),1e-4)

    def select(self,archive,n,excluded=()):
        selected=[]
        keys=set(excluded)
        inv=Counter()
        for _ in range(n):
            best=None;best_priority=None
            for p in archive:
                if p.smiles in keys:continue
                stream=self.streams.get(p.smiles)
                if stream is not None and stream.exhausted:continue
                expanded=stream.attempts if stream is not None else 0
                inv_key=self.inventory.get(p.smiles)
                if inv_key is None:
                    inv_key=inventory_key(p);self.inventory[p.smiles]=inv_key
                priority=(p.distance+self.scale*self.config.exploration_weight*np.log1p(expanded/12)
                          +self.scale*self.config.inventory_diversity*inv[inv_key])
                score=(priority,p.distance,p.smiles)
                if best_priority is None or score<best_priority:
                    best,best_priority=p,score
            if best is None:break
            selected.append(best);keys.add(best.smiles);inv[self.inventory[best.smiles]]+=1
        return selected

    def _neighborhood(self,p):
        if p.smiles not in self.streams:
            self.streams[p.smiles]=MolecularNeighborhood(p.graph,self.config.mutation,self.rng)
        return self.streams[p.smiles]

    def sample(self,archive,*,n_samples,max_attempts,elite_size=3):
        parents=self.select(archive,min(elite_size,3))
        active=deque((p,self._neighborhood(p)) for p in parents)
        seen_parent={p.smiles for p in parents}
        stats=Counter(attempts=0,invalid=0,duplicates=0,infeasible=0,feasible=0)
        pending=[];accepted=[]
        def flush():
            if not pending:return
            graphs=[g for _,g in pending]
            mask=(np.ones(len(graphs),dtype=bool) if self.feasibility is None
                  else np.asarray(self.feasibility.predict(graphs)))
            if mask.shape!=(len(graphs),) or mask.dtype!=np.bool_:
                raise ValueError("Feasibility must return one Boolean per proposal")
            stats["infeasible"]+=int((~mask).sum())
            stats["feasible"]+=int(mask.sum())
            accepted.extend(p for p,keep in zip(pending,mask) if keep)
            pending.clear()
        while len(accepted)<n_samples and stats["attempts"]<max_attempts:
            if not active:
                parents2=self.select(archive,min(elite_size,3),excluded=seen_parent)
                if not parents2:break
                for p in parents2:
                    seen_parent.add(p.smiles);active.append((p,self._neighborhood(p)))
            p,neighborhood=active.popleft()
            state=neighborhood.next_state()
            if state is None:
                continue
            active.append((p,neighborhood))
            stats["attempts"]+=1
            valid=neighborhood.validated(state)
            if valid is None:
                stats["invalid"]+=1;continue
            key,graph=valid
            if key in self.seen:
                stats["duplicates"]+=1;continue
            self.seen.add(key)
            pending.append((key,graph))
            if len(pending)>=min(16,n_samples-len(accepted)):flush()
        flush()
        return accepted,dict(stats),tuple(p.smiles for p in parents)


class OracleRanker:
    """Learn a scalar oracle from *observed* descriptors and scores only.

    For cosine distance, unit descriptors make similarity linear; estimate
    its coefficients with a regularized dual solve around the visible mean.
    A small bounded archive keeps fitting fast. No hidden descriptor access.
    """
    def __init__(self,initial,ridge=.005,max_rows=192):
        self.ridge=ridge;self.max_rows=max_rows
        anchor=mean_condition(initial).astype(float)
        self.prior=anchor/np.linalg.norm(anchor)
        self.coef=self.prior.copy()

    @staticmethod
    def normalize(x):
        x=np.atleast_2d(np.asarray(x,dtype=float))
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

    def fit(self,archive):
        from scipy.linalg import cho_factor,cho_solve
        if len(archive)>self.max_rows:
            ordered=sorted(range(len(archive)),key=lambda i:archive[i].distance)
            best=ordered[:self.max_rows//3]
            best_set=set(best)
            remaining=[i for i in range(len(archive)) if i not in best_set]
            idx=np.linspace(0,len(remaining)-1,self.max_rows-len(best),dtype=int)
            selected=[archive[i] for i in best+[remaining[i] for i in idx]]
        else:selected=archive
        x=self.normalize(np.stack([p.descriptor for p in selected]))
        y=1-np.asarray([p.distance for p in selected])
        K=x@x.T
        K.flat[::len(K)+1]+=self.ridge
        residual=y-x@self.prior
        self._x=x
        self._factor=cho_factor(K,check_finite=False)
        self.coef=self.prior+x.T@cho_solve(self._factor,residual,check_finite=False)
        return self

    def predict(self,descriptors):
        return 1-self.normalize(descriptors)@self.coef

    def uncertainty(self,descriptors):
        """Posterior residual in the normalized descriptor span."""
        from scipy.linalg import cho_solve
        x=self.normalize(descriptors)
        k=self._x@x.T
        variance=1-np.sum(k*cho_solve(self._factor,k,check_finite=False),axis=0)
        return np.sqrt(np.clip(variance,0,1))

    def proposed_condition(self,anchor,*,min_nodes,max_nodes,blend=.65):
        """A plausible raw count vector from the estimated cosine direction.

        The unknown target's norm is not identifiable from cosine scores.
        Use the visible/elite anchor's scale and repair only the count prefix.
        The resulting vector is a proposal, not an oracle-scored molecule.
        """
        anchor=np.asarray(anchor,dtype=np.float64)
        positive=np.maximum(self.coef,0)
        nrm=np.linalg.norm(positive)
        if nrm<=1e-12:return anchor.astype(np.float32)
        normalized=positive/nrm
        scale=np.linalg.norm(anchor)
        if normalized[0]>1e-8:scale=float(np.clip(anchor[0]/normalized[0],.5*scale,2*scale))
        q=(1-blend)*anchor+blend*scale*normalized
        n=int(np.clip(np.rint(q[0]),min_nodes,max_nodes))
        e=int(np.clip(np.rint(q[1]/2),n-1,n*(n-1)//2))
        q[0],q[1]=n,2*e
        return q.astype(np.float32)


def pareto_search_needle(model,available,oracle,settings:SearchSettings,config:ParetoSearchSettings,
                         *,strategy="persistent",chart=None,verbose=1):
    """Persistent search with an external-oracle budget per round.

    Optional neural initialization and stagnation restarts see only visible
    or previously scored candidates. Screening scores a learned surrogate
    on re-embedded candidates, not the hidden oracle. Raw attempts, descriptor
    encodings, actual unique oracle queries and wall time are separate costs.
    """
    if (config.screen_factor>1 or config.restart_mode=="surrogate") and settings.distance!="cosine":
        raise ValueError("The current descriptor-linear ranker assumes cosine feedback")
    if config.neural_initial_rounds>=settings.rounds:
        raise ValueError("Neural initialization must leave local search rounds")
    if config.neural_initial_rounds and chart is None:
        raise ValueError("Neural initialization requires the training PCA chart")
    initial=tuple(sorted(available,key=lambda p:p.distance))
    if len(initial)!=settings.k-settings.m or len({p.smiles for p in initial})!=len(initial):
        raise ValueError("Expected distinct visible seed molecules")
    archive=list(initial);generated=[];history=[]
    feasibility=model.ensure_feasibility() if settings.use_feasibility else None
    explorer=PersistentExplorer(initial,config,settings.seed,feasibility)
    ranker=OracleRanker(initial,config.surrogate_ridge,config.surrogate_max_rows) if config.screen_factor>1 or config.restart_mode=="surrogate" else None
    reserve=[];total_calls=total_attempts=0;stale=0
    if config.neural_initial_rounds:
        from .pca_needle_search import pca_search_needle,PCASearchSettings
        seed_result=pca_search_needle(model,initial,oracle,
             replace(settings,rounds=config.neural_initial_rounds,proposal_draws=1),chart,
             PCASearchSettings(config.pca_dimensions,config.pca_sigma),strategy="cma",verbose=0)
        history.extend(seed_result.rounds)
        generated.extend(p for row in history for p in row.generated)
        archive.extend(generated);explorer.seen.update(p.smiles for p in generated)
        total_calls=history[-1].oracle_calls;total_attempts=history[-1].proposals
    from tqdm.auto import tqdm
    for round_number in tqdm(range(len(history)+1,settings.rounds+1),desc=strategy,disable=not verbose):
        start=time.perf_counter()
        best_before=min(archive,key=lambda p:p.distance)
        condition=mean_condition(sorted(archive,key=lambda p:p.distance)[:settings.elite_size])
        restart=config.restart_patience and stale>=config.restart_patience
        new=[];encoded=0;local_attempts=neural_attempts=0;stats={}
        parents=()
        if restart:
            # A generic neural restart uses the initial centroid, with no
            # hidden target and a fresh proposal seed. All returned graphs
            # must be globally unique, including the pending reserve.
            deduper=_SeededDeduplicator(model.domain_adapter.make_deduplicator,archive)
            q=(ranker.fit(archive).proposed_condition(condition,min_nodes=config.mutation.min_nodes,
                    max_nodes=config.mutation.max_nodes,blend=config.surrogate_blend)
                if config.restart_mode=="surrogate" else mean_condition(initial))
            sampled=model.generate_samples(q,n_samples=settings.samples,
                max_attempts=settings.samples*settings.attempts_per_sample,
                batch_size=settings.batch_size,proposal_draws=1,
                use_feasibility=settings.use_feasibility,deduplicator=deduper,
                seed=(settings.seed+round_number*104729)%(2**31-1),verbose=0)
            neural_attempts=sampled.attempts
            accepted=[]
            for c in sampled.candidates:
                key=canonical_molecular_identity(c.graph)
                if key not in explorer.seen:
                    explorer.seen.add(key);accepted.append((key,c.graph))
            condition=q;stale=0
        else:
            target_pool=config.screen_factor*settings.samples
            need=max(0,target_pool-len(reserve))
            accepted,stats,parents=explorer.sample(archive,n_samples=need,
                max_attempts=settings.samples*settings.attempts_per_sample,
                elite_size=settings.elite_size)
            local_attempts=stats["attempts"]
        if accepted:
            desc=model.domain_adapter.descriptor([g for _,g in accepted]);encoded=len(desc)
            reserve.extend((key,g,d.copy()) for (key,g),d in zip(accepted,desc))
        rank_correlation=None
        if reserve:
            count=min(settings.samples,len(reserve))
            if ranker is not None and len(reserve)>count:
                candidate_descriptors=np.stack([p[2] for p in reserve])
                ranker.fit(archive)
                pred=ranker.predict(candidate_descriptors)
                order=np.argsort(pred,kind="stable")
                exploit=max(1,count-int(count*config.exploration_fraction))
                chosen=list(order[:exploit]);rest=order[exploit:]
                if count>exploit:
                    if config.acquisition=="uncertainty":
                        uncertainty=ranker.uncertainty(candidate_descriptors[rest])
                        chosen.extend(rest[np.lexsort((pred[rest],-uncertainty))[:count-exploit]].tolist())
                    else:
                        chosen.extend(explorer.rng.choice(rest,count-exploit,replace=False).tolist())
            else:
                chosen=list(range(count));pred=None
            selected=[reserve[i] for i in chosen]
            chosen_set=set(chosen)
            reserve=[v for i,v in enumerate(reserve) if i not in chosen_set]
            distances=np.asarray(oracle(np.stack([p[2] for p in selected])))
            if distances.shape!=(len(selected),) or not np.isfinite(distances).all():
                raise ValueError("Expected one finite oracle score per selected molecule")
            if pred is not None and len(selected)>2 and np.std(distances)>1e-12 and np.std(pred[chosen])>1e-12:
                rank_correlation=float(np.corrcoef(pred[chosen],distances)[0,1])
            new=[ScoredMolecule(key,d,float(score),g,round_number)
                 for (key,g,d),score in zip(selected,distances)]
        archive.extend(new);generated.extend(new)
        best=min(archive,key=lambda p:p.distance)
        stale=0 if best.distance<best_before.distance-1e-9 else stale+1
        total_calls+=len(new);total_attempts+=local_attempts+neural_attempts
        history.append(SearchRound(round_number,condition,parents,tuple(new),best,
            min(generated,key=lambda p:p.distance) if generated else None,
            total_attempts,total_calls,time.perf_counter()-start,
            dict(stats,local_proposals=local_attempts,neural_proposals=neural_attempts,
                local_returned=0 if restart else len(new),encoded_candidates=encoded,
                reserve_count=len(reserve),stale=stale,neighborhoods=len(explorer.streams),rank_correlation=rank_correlation,
                exhausted=sum(x.exhausted for x in explorer.streams.values()),restart=bool(restart))))
        # Exhaustion is safe: do not loop forever if no local candidate remains.
        if not new and not reserve and not local_attempts and not neural_attempts and not config.restart_patience:break
    return SearchResult(strategy,initial,tuple(history))


def pareto_trial_record(problem,result,settings,trial):
    from .needle_reporting import trial_record
    row=trial_record(problem,result,settings,trial)
    for d,r in zip(row["rounds"],result.rounds):
        for k in ("attempts","invalid","duplicates","infeasible","feasible","encoded_candidates",
                  "reserve_count","stale","neighborhoods","exhausted","restart","rank_correlation"):
            d[k]=r.sampling.get(k)
    return row
