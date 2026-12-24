"""Paired wall-time and outcome scaling of molecular typed decoding/search.

Use two separate strata:
  * Real saved learned 30k node/atom proposal packets (<=20 heavy atoms).
  * Real scaffold-held-out molecules up to 38 heavy atoms, with ORACLE node
    coordinates and true atom inventory ONLY to stress the same frozen typed
    decoder and bounded exact search outside the trained population capacity.

The oracle arm diagnoses computational scaling, not vector-only generation
quality. All before/after searches start from the same adjacency, use the
same seed, constraints, exact score and evaluation budget. Benchmark
disables early target attainment to actually measure the fixed evaluation work. The optional
screened MILP is an approximate top-k candidate ablation, compared separately.
"""
from __future__ import annotations
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

import argparse
import ast
import csv
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

BASELINE_COMMIT = "f2ffac1"
SOURCE = Path(".artifacts/molecular_nsppk_additive_fresh_16k")
SCALERS = Path(".artifacts/molecular_field_energy_16k/scalers.pkl")
PACKETS = Path(".artifacts/molecular_joint_set_final_30k/proposal-packets.pkl")
COHORT = Path(".artifacts/molecular_size_scaling/cohort.json.gz")
OUTPUT = Path(".artifacts/molecular_size_scaling/decoder")
METHODS = ("graph_raw_only_feasibility", "graph_raw_plus_feasibility")
_EV = _HEAD = _XS = _QMAX = _REFERENCE = None


def init():
    """Load the same trained representation/typed decoder in each CPU worker."""
    global _EV, _HEAD, _XS, _QMAX, _REFERENCE
    if _EV is not None:
        return
    import torch
    from joblib.externals import cloudpickle
    from threadpoolctl import threadpool_limits
    from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead
    from conditional_node_field_graph_generator.experiments import run_molecular_nsppk_conditioning as molecular
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    with (SOURCE/"evaluation-model.pkl").open("rb") as f:
        _EV=load_trusted_artifact(f)
    with SCALERS.open("rb") as f:
        _XS, ys, signature = load_trusted_artifact(f)
    st=torch.load(SOURCE/"proposal_aware.pt",map_location="cpu",weights_only=True)
    assert bytes(st["proposal_scaler_signature"])==bytes(signature)
    sd=torch.load(SOURCE/"typed_proposal.pt",map_location="cpu",weights_only=True)
    _HEAD=TypedGraphHead(sd["node.weight"].shape[1],sd["condition.0.weight"].shape[1])
    _HEAD.load_state_dict(sd,strict=True);_HEAD.eval()
    _QMAX=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]))
    _QMAX=np.where(_QMAX>0,_QMAX,1.)
    # Reproducible original solver body, isolated from current implementation.
    code=subprocess.check_output(["git","show",f"{BASELINE_COMMIT}:scripts/run_molecular_nsppk_conditioning.py"],text=True)
    tree=ast.parse(code);ref=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="solve_typed_graph")
    scope=dict(vars(molecular));exec(compile(ast.Module(body=[ref],type_ignores=[]),"<reference MILP>","exec"),scope)
    _REFERENCE=scope["solve_typed_graph"]


def timed(fun,*args,**kwargs):
    t=time.perf_counter();value=fun(*args,**kwargs)
    return value,time.perf_counter()-t


def model_packet(case):
    import torch
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph, ELEMENTS
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    g=typed_graph(case.atoms,case.adjacency);n=len(case.atoms)
    rows,qm=_EV.raw.node_kernel.transform_with_graph([g])
    xraw=rows[0].toarray().astype(float)
    q=qm.toarray()[0].astype(np.float32)
    tq=torch.as_tensor(q[None]/_QMAX,dtype=torch.float32)
    x=torch.as_tensor(_XS.transform(xraw)[None],dtype=torch.float32)
    mask=torch.ones((1,n),dtype=torch.bool)
    # Warm both shape-specific paths; measure median of repeated inference,
    # alternating order to avoid charging initialization to one arm.
    old=_HEAD.predict(x,tq,mask,use_upper=False);new=_HEAD.predict(x,tq,mask,use_upper=True)
    err=max(float((a-b).abs().max()) for a,b in zip(old,new))
    t0,t1=[],[]
    for r in range(5):
        if r%2:
            _,t=timed(_HEAD.predict,x,tq,mask,use_upper=True);t1.append(t)
            _,t=timed(_HEAD.predict,x,tq,mask,use_upper=False);t0.append(t)
        else:
            _,t=timed(_HEAD.predict,x,tq,mask,use_upper=False);t0.append(t)
            _,t=timed(_HEAD.predict,x,tq,mask,use_upper=True);t1.append(t)
    _,deg,prob=old
    i,j=np.triu_indices(n,1)
    e=int(np.count_nonzero(case.adjacency[i,j]))
    bonds=np.bincount(case.adjacency[i,j],minlength=4)[1:]
    # We deliberately keep the true atom labels aligned to the true node
    # rows for this capacity stress test. This is not an ordinary proposal.
    p=dict(atoms=case.atoms,z=_EV.node_scaler.transform(xraw).astype(np.float32),
           q=q,degree=deg[0].numpy(),prob=prob[0,i,j].numpy(),edge_target=e,
           bonds=bonds,required_edges=e,active_n=n)
    return p,dict(head_reference_s=float(np.median(t0)),head_optimized_s=float(np.median(t1)),head_max_abs_error=err)


def solver_cost(p,a):
    """Actual MILP objective (excluding hard constraints); None if invalid."""
    if a is None:
        return None
    from conditional_node_field_graph_generator.domains.molecular_features import MAX_VALENCE
    n=len(p["atoms"]);i,j=np.triu_indices(n,1)
    prob=p["prob"];odds=np.log(np.maximum(prob[:,1:],1e-6))-np.log(np.maximum(prob[:,:1],1e-6))
    bond=np.asarray(a[i,j],int);chosen=np.flatnonzero(bond)
    d=np.clip(np.asarray(p["degree"],float),1,MAX_VALENCE[p["atoms"]])
    edge=.5*max(n-1,float(p["edge_target"]))+.5*float(np.sum(p["bonds"]))
    return float(-odds[chosen,bond[chosen]-1].sum()+.75*np.abs((a>0).sum(1)-d).sum()+
                 2.*abs(len(chosen)-edge)+.75*np.abs(np.bincount(bond,minlength=4)[1:]-p["bonds"]).sum())


def decode(p,time_limit,screened):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule, _screen_typed_pairs
    args=(p["atoms"],p["prob"],p["degree"],p["edge_target"])
    kw=dict(bond_count_prior=p["bonds"],required_edge_count=p.get("required_edges"),time_limit=time_limit)
    outs={};rows=[]
    for method in ("reference","all_pairs","screened"):
        if method=="screened":
            if screened is None:
                continue
            (atoms,a),dt=timed(solve_typed_graph,*args,**kw,candidate_limit=screened)
        else:
            (atoms,a),dt=timed(_REFERENCE if method=="reference" else solve_typed_graph,*args,**kw)
        outs[method]=a
        valid=a is not None and molecule(atoms,a,allow_aromatic=True) is not None
        rec=dict(stage="typed_milp",method=method,seconds=dt,valid=bool(valid),solver_objective=solver_cost(p,a),
                 exact_edge_count=bool(valid and np.count_nonzero(np.triu(a,1))==p.get("required_edges",p["edge_target"])),
                 actual_cosine=None,raw_relative_l2=None,reference_same_adjacency=None)
        if valid:
            q=fast_graph_transform([typed_graph(atoms,a)],_EV.raw.graph_kernel).toarray()[0]
            target=p["q"];rec.update(actual_cosine=float(np.dot(q,target)/(np.linalg.norm(q)*np.linalg.norm(target))),
                                     raw_relative_l2=float(np.linalg.norm(q-target)/np.linalg.norm(target)))
        if method!="reference" and a is not None and outs["reference"] is not None:
            rec["reference_same_adjacency"]=bool(np.array_equal(a,outs["reference"]))
        if method=="screened":
            n=len(atoms);i,j=np.triu_indices(n,1);prob=p["prob"]
            odds=np.log(np.maximum(prob[:,1:],1e-6))-np.log(np.maximum(prob[:,:1],1e-6))
            rec["screened_pairs"]=int(_screen_typed_pairs(i,j,odds,atoms,screened).sum()) if screened<n-1 else len(i)
        rows.append(rec)
    return outs,rows


def perturbed(case,seed):
    """Fallback timing start only, never an alleged vector-only generation."""
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule
    from conditional_node_field_graph_generator.reencoding import RewireMoves, MoveContext, _connected
    a=case.adjacency.copy()
    context=MoveContext(np.ones(len(a)),np.random.default_rng(seed),256)
    for move in RewireMoves(targeting=False,relabel_values=(1,2,3))(a,context):
        b=move.apply(a)
        if _connected(b) and molecule(case.atoms,b,allow_aromatic=True) is not None:
            return b
    return a


def run_task(spec,budget,time_limit,screened,skip_search):
    init()
    from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large, size_bin
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result,encode_raw_search_batch
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule
    p,case,source,request=spec
    if p is None:
        case=parse_large(case)
        p,head=model_packet(case)
    else:
        head={}
    n=len(p["atoms"]);meta=dict(source=source,request=request,smiles=case.smiles,n=n,size_bin=size_bin(n),budget=budget)
    starts,rows=decode(p,time_limit,screened)
    rows=[dict(meta,**head,**r) for r in rows]
    if skip_search:
        return rows
    a=starts["reference"];start_kind="reference_decoded"
    if a is None:
        a=starts.get("all_pairs");start_kind="optimized_decoded"
    if a is None and source=="oracle_nodes_and_atom_inventory":
        a=perturbed(case,914+request);start_kind="perturbed_oracle"
    if a is None:
        return rows
    # Check exact before/after encoding at the actual initial graph, not
    # just the clean target. End-to-end trajectory comparison below further
    # tests mutations, including nonzero learned feasibility violations.
    aa=np.asarray([a]);norm=float(np.linalg.norm(p["q"]))
    x0,c0=encode_raw_search_batch(_EV,p["atoms"],aa,p["z"].shape[-1],norm,optimized=False,graph_only=False,with_feasibility=True)
    x1,c1=encode_raw_search_batch(_EV,p["atoms"],aa,p["z"].shape[-1],norm,optimized=True,graph_only=False,with_feasibility=True,feasibility_specialized=False,pair_batch=False,aggregate_graph=False)
    objective_equal=bool(np.array_equal(x0,x1) and np.array_equal(c0,c1))
    atoms,z,q=p["atoms"],p["z"],p["q"]
    seed=914+request
    for method in METHODS:
        results={}
        # Interleave AB and BA across independent molecules.
        order=(False, True) if request%2==0 else (True, False)
        for opt in order:
            rep,dt=timed(raw_search_result,_EV,atoms,a,z,q,method,budget,seed,optimized=opt,target_loss=None,feasibility_specialized=False,pair_batch=False,aggregate_graph=False)
            vals=fast_graph_transform([typed_graph(atoms,rep.adjacency)],_EV.raw.graph_kernel).toarray()[0]
            results[opt]=rep,dt,vals
        ref=results[False][0];new=results[True][0]
        trace_same=(len(ref.trace)==len(new.trace) and
                    all((x.evaluated,x.best_loss,x.beam_loss,x.proposed,x.duplicates,x.rejected,x.aligned)==
                        (y.evaluated,y.best_loss,y.beam_loss,y.proposed,y.duplicates,y.rejected,y.aligned)
                        for x,y in zip(ref.trace,new.trace)))
        equal=bool(np.array_equal(ref.adjacency,new.adjacency))
        for opt in (False,True):
            rep,dt,vals=results[opt]
            rec=dict(meta,stage=method,method="optimized" if opt else "reference",seconds=dt,
                     objective_seconds=rep.stats.objective_seconds,proposal_seconds=rep.stats.proposal_seconds,
                     evaluated=rep.evaluated,proposed=rep.stats.proposed,rejected=rep.stats.rejected,
                     initial_loss=rep.initial_loss,final_loss=rep.final_loss,
                     reference_same_initial_encoding=objective_equal,reference_same_adjacency=equal,
                     reference_same_trace=bool(trace_same),start_kind=start_kind,
                     valid=bool(molecule(atoms,rep.adjacency,allow_aromatic=True) is not None),
                     exact_edge_count=bool(np.count_nonzero(np.triu(rep.adjacency,1))==p.get("required_edges",p["edge_target"])),
                     actual_cosine=float(np.dot(vals,q)/(np.linalg.norm(vals)*np.linalg.norm(q))),
                     raw_relative_l2=float(np.linalg.norm(vals-q)/np.linalg.norm(q)))
            rows.append(rec)
    return rows


def task_specs(per_bin,learned_per_bin):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz
    from conditional_node_field_graph_generator.experiments.molecular_size_cohort import size_bin
    from joblib.externals import cloudpickle
    counts=Counter();specs=[]
    data=read_json_gz(COHORT)
    for k,t in enumerate(data["target_metadata"]):
        if counts[t["bin"]]>=per_bin:
            continue
        counts[t["bin"]]+=1
        specs.append((None,t["smiles"],"oracle_nodes_and_atom_inventory",k))
    if learned_per_bin:
        counts=Counter()
        with PACKETS.open("rb") as f:data=load_trusted_artifact(f)
        for p,t,r in data["tasks"]:
            if r["variant"]!="joint_set_realizable_30k" or r["draw"]!=0:
                continue
            b=size_bin(len(p["atoms"]))
            if counts[b]>=learned_per_bin:
                continue
            counts[b]+=1;specs.append((p,t,"learned_30k_saved_packets",int(r["target_id"])+1000))
    return specs


def main():
    import pandas as pd
    from joblib import Parallel,delayed,parallel_config
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-bin",type=int,default=6)
    p.add_argument("--learned-per-bin",type=int,default=4)
    p.add_argument("--budget",type=int,default=64)
    p.add_argument("--time-limit",type=float,default=4.)
    p.add_argument("--screened",type=int,default=8)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--skip-search",action="store_true")
    p.add_argument("--output",type=Path,default=OUTPUT)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    specs=task_specs(a.per_bin,a.learned_per_bin)
    rows=[];start=time.perf_counter()
    meta=dict(baseline_commit=BASELINE_COMMIT,optimized_version="v1_generic_direct",budget=a.budget,time_limit=a.time_limit,
              screened=a.screened,workers=a.workers,per_bin=a.per_bin,learned_per_bin=a.learned_per_bin,
              skip_search=a.skip_search,machine=platform.platform(),sources=sorted(set(x[2] for x in specs)),
              requests=len(specs))
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    # Persist as each request completes so a timed research window can be
    # interrupted without losing finished paired measurements.
    with (a.output/"partial.jsonl").open("w") as out, parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(run_task)(s,a.budget,a.time_limit,a.screened,a.skip_search) for s in specs)
        for k,result in enumerate(stream,1):
            for r in result:out.write(json.dumps(r,allow_nan=False)+"\n")
            out.flush();rows.extend(result)
            print(f"{k}/{len(specs)} {result[0]['source']} n={result[0]['n']} in {time.perf_counter()-start:.1f}s",flush=True)
    df=pd.DataFrame(rows).sort_values(["source","request","stage","method"])
    df.to_csv(a.output/"measurements.csv",index=False)
    keys=["source","size_bin","stage","method"]
    summary=df.groupby(keys,sort=False).agg(requests=("request","count"),n_mean=("n","mean"),
        median_seconds=("seconds","median"),mean_seconds=("seconds","mean"),valid_rate=("valid","mean"),
        cosine=("actual_cosine","mean"),raw_l2=("raw_relative_l2","mean")).reset_index()
    summary.to_csv(a.output/"summary.csv",index=False)
    meta["elapsed_seconds"]=time.perf_counter()-start
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(summary.to_string(index=False),flush=True)
    print(f"COMPLETE {len(df)} measured outcomes, elapsed {time.perf_counter()-start:.1f}s",flush=True)

if __name__=="__main__":
    main()
