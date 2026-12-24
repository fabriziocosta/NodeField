"""Opt-in approximate typed-decoder comparison on actual learned large packets.

The all-pair MILP remains the reference/default. Compare a screened top-k MILP
and a constructive connected tree/cycle/bond-upgrade initializer using the
identical raw NSPPK condition, learned node rows and inferred inventories.
All initializers receive the same 64 exact node+raw+feasibility search budget.
No held-out adjacency is supplied to any initializer or search.
"""
from __future__ import annotations
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

import argparse, json, time
from pathlib import Path
from collections import Counter
import numpy as np

from conditional_node_field_graph_generator.experiments import benchmark_molecular_decoder_scaling as baseline
from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import construct_typed_graph


def score(p,a):
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule
    if a is None or molecule(p["atoms"],a,allow_aromatic=True) is None:
        return dict(valid=False,exact_counts=False,cosine=None,raw_l2=None,violations=None)
    g=typed_graph(p["atoms"],a);q=fast_graph_transform([g],baseline._EV.raw.graph_kernel).toarray()[0]
    target=p["q"]
    return dict(valid=True,exact_counts=bool(len(a)==len(p["atoms"]) and np.count_nonzero(np.triu(a,1))==p["required_edges"]),
                cosine=float(np.dot(q,target)/(np.linalg.norm(q)*np.linalg.norm(target))),
                raw_l2=float(np.linalg.norm(q-target)/np.linalg.norm(target)),
                violations=float(baseline._EV.violations(p["atoms"],[a])[0]))


def run_one(p,r,budget,time_limit,screened,restarts,decode_only):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result
    baseline.init()
    args=(p["atoms"],p["prob"],p["degree"],p["edge_target"])
    kwargs=dict(bond_count_prior=p["bonds"],required_edge_count=p["required_edges"])
    seed=int(914+r["target_id"])
    method_order=["all_pairs","screened","constructive"]
    # Rotate evaluation order across cases to reduce warm-cache/startup bias.
    method_order=method_order[seed%3:]+method_order[:seed%3]
    rows=[]
    for name in method_order:
        diag={}
        if name=="all_pairs":
            (_,a),decode_s=baseline.timed(solve_typed_graph,*args,**kwargs,time_limit=time_limit,diagnostics=diag)
        elif name=="screened":
            (_,a),decode_s=baseline.timed(solve_typed_graph,*args,**kwargs,time_limit=time_limit,candidate_limit=screened,diagnostics=diag)
        else:
            (_,a),decode_s=baseline.timed(construct_typed_graph,*args,**kwargs,restarts=restarts,seed=seed)
        initial=score(p,a)
        if initial["valid"] and not decode_only:
            rep,search_s=baseline.timed(raw_search_result,baseline._EV,p["atoms"],a,p["z"],p["q"],
                                        "graph_raw_plus_feasibility",budget,seed,optimized=True,feasibility_specialized=False,pair_batch=False,aggregate_graph=False)
            final=score(p,rep.adjacency);evaluated=rep.evaluated
        else:
            final=initial.copy();search_s=0.;evaluated=0
        row=dict(request=int(r["target_id"]),n=len(p["atoms"]),size_bin=r["target_bin"],method=name,
                 decode_seconds=decode_s,search_seconds=search_s,total_seconds=decode_s+search_s,
                 evaluated=evaluated,solver_objective=baseline.solver_cost(p,a),
                 candidate_pairs=diag.get("candidate_pairs"),milp_calls=diag.get("milp_calls"),screened_fallback_used=diag.get("fallback_used"))
        row.update({f"initial_{k}":v for k,v in initial.items()})
        row.update({f"final_{k}":v for k,v in final.items()})
        rows.append(row)
    # Explicit failure-accounting diagnostic: a heuristic that fails can
    # invoke the unchanged full decoder, not silently relax N/E. For failed
    # requests we report the measured sum of the two independent stage
    # timings as the serial fallback estimate.
    original=next(r for r in rows if r["method"]=="constructive")
    if not original["initial_valid"]:
        ref=next(r for r in rows if r["method"]=="all_pairs")
        fallback=dict(ref,method="constructive_then_milp",fallback_used=True,
                      decode_seconds=original["decode_seconds"]+ref["decode_seconds"],
                      total_seconds=original["decode_seconds"]+ref["total_seconds"])
    else:
        fallback=dict(original,method="constructive_then_milp",fallback_used=False)
    return rows+[fallback]


def main():
    import pandas as pd
    from joblib import Parallel,delayed,parallel_config
    from joblib.externals import cloudpickle
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packets",type=Path,default=Path(".artifacts/molecular_size_scaling/generation_expanded_frozen/proposal-packets.pkl"))
    ap.add_argument("--output",type=Path,default=Path(".artifacts/molecular_size_scaling/decoder/constructive"))
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--per-bin",type=int,default=8)
    ap.add_argument("--budget",type=int,default=64)
    ap.add_argument("--time-limit",type=float,default=4.)
    ap.add_argument("--screened",type=int,default=8)
    ap.add_argument("--restarts",type=int,default=6)
    ap.add_argument("--decode-only",action="store_true")
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with a.packets.open("rb") as f:d=load_trusted_artifact(f)
    args=[];counts=Counter()
    for p,_,r in d["tasks"]:
        if counts[r["target_bin"]]>=a.per_bin:continue
        counts[r["target_bin"]]+=1;args.append((p,r))
    meta=dict(source=str(a.packets),optimized_version="v1_generic_direct",budget=a.budget,screened=a.screened,restarts=a.restarts,workers=a.workers,
              time_limit=a.time_limit,decode_only=a.decode_only,requests=len(args),per_bin=dict(counts),
              fallback="measured serial time sum when constructive fails, estimated policy")
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    rows=[];started=time.perf_counter()
    with (a.output/"partial.jsonl").open("w") as f, parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(run_one)(p,r,a.budget,a.time_limit,a.screened,a.restarts,a.decode_only) for p,r in args)
        for i,rs in enumerate(stream,1):
            for r in rs:f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush();rows.extend(rs)
            print(f"{i}/{len(args)} n={rs[0]['n']} elapsed {time.perf_counter()-started:.1f}s",flush=True)
    df=pd.DataFrame(rows).sort_values(["request","method"])
    df.to_csv(a.output/"measurements.csv",index=False)
    agg=df.groupby(["size_bin","method"],sort=False).agg(
        requests=("request","count"),n_mean=("n","mean"),median_decode_seconds=("decode_seconds","median"),
        median_total_seconds=("total_seconds","median"),valid_rate=("final_valid","mean"),exact_rate=("final_exact_counts","mean"),
        initial_cos=("initial_cosine","mean"),final_cos=("final_cosine","mean"),initial_l2=("initial_raw_l2","mean"),
        final_l2=("final_raw_l2","mean"),violations=("final_violations","mean")).reset_index()
    agg.to_csv(a.output/"summary.csv",index=False)
    meta["elapsed_seconds"]=time.perf_counter()-started
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(agg.to_string(index=False),flush=True)
    print(f"COMPLETE {len(df)} outcomes {meta['elapsed_seconds']:.1f}s",flush=True)

if __name__=="__main__":
    main()
