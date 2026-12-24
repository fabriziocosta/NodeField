"""Alternate root-sum matching and actual graph realization.

An additive root set need not be a realizable graph. Start from a decoded
molecule, retain its coherent node representation as a soft prior, project
the node multiset towards the original raw NSPPK query using the local
root dictionary, decode again and re-embed. Accept only improve­ments in
the graph-level conditional objective. Compare to equivalent additional
re-embedding budget from the same starting molecule.
"""
from __future__ import annotations
import argparse,os,time
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import match_root_sum
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model

METHODS=("initial","more_reencoding","alternating_1","alternating_2")

def cost(row):
    if not row["valid"]:return float("inf")
    return 2*row["raw_relative_l2"]**2+.25*row["violations"]/row["realized_n"]

def inventory_candidates(base,bank_labels,limit=3):
    """Small composition neighborhood at fixed exact node count."""
    base=np.asarray(base,int)
    choices=[base.copy()]
    available=np.unique(bank_labels)
    for i in np.flatnonzero(base):
        for j in available:
            if i==j:continue
            x=base.copy();x[i]-=1;x[j]+=1;choices.append(x)
    return choices

def align_inventory_prior(atoms,embeddings,counts):
    """Preserve type correspondence when possible, then match remaining slots."""
    from scipy.optimize import linear_sum_assignment
    slots=np.repeat(np.arange(len(counts)),counts)
    # Stable, type-conserving assignment for an alternative inventory.
    cost=(np.asarray(atoms)[:,None]!=slots[None,:]).astype(float)
    row,col=linear_sum_assignment(cost)
    out=np.empty_like(embeddings);out[col]=embeddings[row]
    return out

def evaluate(gen,bank,p,target,req,start,budget,seed,prior_weight,allow_inventory_alternatives=False):
    q,_,z0,_,_,_,_,*extra=p
    # Initial best graph selected by observable descriptor/feasibility
    # score only. Never use held-out Morgan similarity or identity.
    initial=dict(start,method="initial")
    if not initial["valid"]:return [dict(initial,method=m) for m in METHODS]
    atoms=np.asarray(initial["atoms"],int);a=np.asarray(initial["adjacency"],np.int8)
    t=time.perf_counter()
    b,e=gen.refine(atoms,a,z0,q,"graph_raw_plus_feasibility",4*budget,seed)
    extra_row=gen.score(atoms,b,z0,q,target,"more_reencoding",time.perf_counter()-t,e,req)
    if cost(extra_row)>cost(initial):extra_row=dict(initial,method="more_reencoding",evaluated=e,seconds=time.perf_counter()-t)
    results=[initial,extra_row];best=initial
    compatibility=(bank["balance"],bank["same"],bank["stubs"]) if bank["balance"] is not None else None
    for step in (1,2):
        t=time.perf_counter();a=np.asarray(best["adjacency"],np.int8);atoms=np.asarray(best["atoms"],int)
        prior=gen.encode_batch(atoms,[a],graph=False)[0][0]
        # match_root_sum slots are sorted by atom type. Align the current
        # graph's node order before assigning its coherence prior.
        # Explore a small neighborhood of the predicted atom composition
        # while preserving exact N. Only the root-sum objective and the
        # coherence prior choose an alternative, not the target graph.
        if allow_inventory_alternatives:
            inventories=inventory_candidates(bank["atom_counts"],bank["labels"])
            # Limit candidate count reproducibly by preferring modifications
            # whose local bank support is high, then optimize each root set.
            freq=np.bincount(bank["labels"],minlength=len(bank["atom_counts"]));base=bank["atom_counts"]
            inventories=sorted(inventories,key=lambda x:(np.abs(x-base).sum(),-sum(freq[np.flatnonzero(x>base)])))[:4]
        else:inventories=[bank["atom_counts"]]
        alternatives=[]
        for ai,counts in enumerate(inventories):
            matched_prior=align_inventory_prior(atoms,prior,counts)
            select,labels,ri,rf,profile=match_root_sum(q,bank["bank"],bank["labels"],counts,seed+step*101+ai,
                passes=12,exact_degree_sum=None,bank_embeddings=bank["embeddings"],prior_embeddings=matched_prior,prior_weight=prior_weight,
                compatibility=compatibility,bond_prior=bank["bond_counts"],compat_weight=.15)
            z=bank["embeddings"][select]
            rank_cost=rf**2+prior_weight*float(((z-matched_prior)**2).mean())+.015*np.abs(counts-bank["atom_counts"]).sum()
            alternatives.append((rank_cost,select,labels,ri,rf,ai,z))
        _,select,labels,ri,rf,alternative_idx,z=min(alternatives,key=lambda t:t[0])
        degrees=np.asarray(bank["bank"][select,1].toarray()).ravel()
        neigh=bank["neighbors"][select] if bank["neighbors"] is not None else None
        labels,new=gen.decode(labels,z,q,degrees,bank["bond_counts"],bank["edges"],neigh,False)
        candidates=[];evaluated=0
        if new is not None:
            for method in ("graph_raw_plus_feasibility","graph_raw_only_feasibility"):
                b,e=gen.refine(labels,new,z,q,method,budget,seed+step)
                evaluated+=e;candidates.append(gen.score(labels,b,z,q,target,"candidate",0.,e,req))
            candidate=min(candidates,key=cost)
            candidate.update(root_initial_l2=ri,root_sum_l2=rf,inventory_alternative=alternative_idx)
            if cost(candidate)<cost(best):best=candidate
        results.append(dict(best,method=f"alternating_{step}",evaluated=evaluated,seconds=time.perf_counter()-t))
    return results

def run(source,out,variants,budget,workers,prior_weight,allow_inventory_alternatives=False):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    with (source/"root-banks.pkl").open("rb") as f:d=load_trusted_artifact(f)
    data=read_json_gz(source/"challenge.json.gz");path=source/"evaluation-model.pkl"
    rows=data["rows"];groups={}
    for r in rows:groups.setdefault((r["variant"],r["target_id"],r["draw"]),[]).append(r)
    tasks=[]
    for p,t,r in d["tasks"]:
        if r["variant"] not in variants:continue
        if not r["variant"].startswith("root_sum"):raise ValueError("Alternating replay expects exact-count root sets.")
        key=(r["variant"],r["target_id"],r["draw"])
        start=min(groups[key],key=cost)
        tasks.append((d["banks"][r["target_id"]],p,t,r,start,budget,d["seed"]+r["target_id"]*d["draws"]+r["draw"],prior_weight,allow_inventory_alternatives))
    import psutil
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(500*1024**2+2*path.stat().st_size))))
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import evaluate_root_alternating
    print(f"Alternating projection on {len(tasks)} requests, {w} workers",flush=True)
    result=[];now=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        if w==1:
            with path.open("rb") as f:gen=load_trusted_artifact(f)
            stream=(evaluate(gen,*args) for args in tasks)
        else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as="generator_unordered")(delayed(evaluate_root_alternating)(*args) for args in tasks)
        for i,x in enumerate(stream,1):
            result.extend(x)
            if i%8==0 or i==len(tasks):print(f"Alternating {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    result.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    meta=dict(train_size=d["size"],targets=d["targets"],draws=d["draws"],
        variants=variants,methods=METHODS,budget_per_search=budget,prior_weight=prior_weight,
        allow_inventory_alternatives=allow_inventory_alternatives)
    if "exclusion_targets" in data["metadata"]:meta["exclusion_targets"]=data["metadata"]["exclusion_targets"]
    write_json_gz(out/"challenge.json.gz",dict(metadata=meta,rows=result))
    print(f"COMPLETE {len(result)} outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--variants",nargs="+",default=["root_sum"]);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--workers",type=int,default=8);p.add_argument("--prior-weight",type=float,default=.15)
    p.add_argument("--inventory-alternatives",action="store_true")
    a=p.parse_args();run(a.source,a.output,a.variants,a.budget,a.workers,a.prior_weight,a.inventory_alternatives)
