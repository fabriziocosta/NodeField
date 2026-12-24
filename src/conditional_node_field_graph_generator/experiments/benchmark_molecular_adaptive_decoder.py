"""Matched actual expanded learned packets: all-pair vs opt-in adaptive v2.

For <=20 atoms adaptive retains all pairs. Above 20 it screens to eight
probability-ranked incident pairs plus MST, with the existing reserve for a
full MILP fallback. A constructive exact-N/E fallback is invoked *only* when
the solver cannot produce a chemically valid exact-count adjacency. Both
initializers get the same optimized-v2 64-evaluation node+raw search.
"""
from __future__ import annotations
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from conditional_node_field_graph_generator.experiments import benchmark_molecular_decoder_scaling as baseline
from conditional_node_field_graph_generator.experiments.benchmark_molecular_constructive import score
from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import solve_adaptive_typed_graph


def one(p,r,budget,limit,screened,threshold,restarts):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result
    baseline.init()
    seed=914+int(r["target_id"])
    args=(p["atoms"],p["prob"],p["degree"],p["edge_target"])
    kw=dict(required_edge_count=p["required_edges"],bond_count_prior=p["bonds"],time_limit=limit)
    rows=[];adjacencies={}
    methods=("all_pairs","adaptive") if seed%2==0 else ("adaptive","all_pairs")
    for method in methods:
        diag={}
        if method=="all_pairs":
            (_,a),dt=baseline.timed(solve_typed_graph,*args,**kw,diagnostics=diag)
        else:
            (_,a),dt=baseline.timed(solve_adaptive_typed_graph,*args,**kw,candidate_limit=screened,
                                    size_threshold=threshold,restarts=restarts,seed=seed,diagnostics=diag)
        adjacencies[method]=a
        initial=score(p,a)
        if initial["valid"]:
            rep,search=baseline.timed(raw_search_result,baseline._EV,p["atoms"],a,p["z"],p["q"],
                                      "graph_raw_plus_feasibility",budget,seed,optimized=True,target_loss=None,
                                      feasibility_specialized=True,pair_batch=True,aggregate_graph=True)
            final=score(p,rep.adjacency);evaluated=rep.evaluated
        else:
            final=initial.copy();search=0.;evaluated=0
        row=dict(request=int(r["target_id"]),n=len(p["atoms"]),size_bin=r["target_bin"],method=method,
                 decode_seconds=dt,search_seconds=search,total_seconds=dt+search,evaluated=evaluated,
                 solver_objective=baseline.solver_cost(p,a),solver_mode=diag.get("solver_mode","all_pairs"),
                 candidate_pairs=diag.get("candidate_pairs"),total_pairs=diag.get("total_pairs"),
                 milp_calls=diag.get("milp_calls"),screened_full_fallback=diag.get("screened_full_fallback",False),
                 constructive_called=diag.get("constructive_called",False),constructive_reason=diag.get("constructive_reason"),
                 constructive_seconds=diag.get("constructive_seconds",0.),
                 solver_seconds=diag.get("solver_seconds",dt))
        row.update({f"initial_{k}":v for k,v in initial.items()});row.update({f"final_{k}":v for k,v in final.items()})
        rows.append(row)
    ref=adjacencies["all_pairs"];alt=adjacencies["adaptive"]
    same=bool(ref is not None and alt is not None and np.array_equal(ref,alt))
    for row in rows:row["same_initial_adjacency"]=same
    return rows


def main():
    from joblib import Parallel,delayed,parallel_config
    from joblib.externals import cloudpickle
    import pandas as pd
    from conditional_node_field_graph_generator.experiments.summarize_molecular_decoder_scaling import initializer_summary
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packets",type=Path,default=Path(".artifacts/molecular_size_scaling/generation_expanded_frozen/proposal-packets.pkl"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_size_scaling/decoder/adaptive"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--per-bin",type=int,default=12)
    p.add_argument("--budget",type=int,default=64)
    p.add_argument("--time-limit",type=float,default=4.)
    p.add_argument("--screened",type=int,default=8)
    p.add_argument("--threshold",type=int,default=20)
    p.add_argument("--restarts",type=int,default=6)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with a.packets.open("rb") as f:d=load_trusted_artifact(f)
    specs=[];groups=Counter()
    for q,_,r in d["tasks"]:
        if groups[r["target_bin"]]>=a.per_bin:continue
        groups[r["target_bin"]]+=1;specs.append((q,r))
    meta=dict(source=str(a.packets),optimized_version="v2_specialized",budget=a.budget,time_limit=a.time_limit,
              screened=a.screened,threshold=a.threshold,restarts=a.restarts,workers=a.workers,requests=len(specs))
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    rows=[];start=time.perf_counter()
    with (a.output/"partial.jsonl").open("w") as f,parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(one)(q,r,a.budget,a.time_limit,a.screened,a.threshold,a.restarts) for q,r in specs)
        for i,rs in enumerate(stream,1):
            for r in rs:f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush();rows.extend(rs)
            print(f"{i}/{len(specs)} n={rs[0]['n']} elapsed {time.perf_counter()-start:.1f}s",flush=True)
    frame=pd.DataFrame(rows).sort_values(["request","method"]);frame.to_csv(a.output/"measurements.csv",index=False)
    agg=frame.groupby(["size_bin","method"],sort=False).agg(requests=("request","size"),valid=("final_valid","sum"),
        exact=("final_exact_counts","sum"),median_decode_s=("decode_seconds","median"),median_total_s=("total_seconds","median"),
        cosine=("final_cosine","mean"),raw_l2=("final_raw_l2","mean"),screened_full_fallbacks=("screened_full_fallback","sum"),
        constructive_fallbacks=("constructive_called","sum")).reset_index()
    agg.to_csv(a.output/"summary.csv",index=False)
    stats=initializer_summary(frame,alternatives=("adaptive",));stats.to_csv(a.output/"paired_comparison.csv",index=False)
    meta["elapsed_seconds"]=time.perf_counter()-start;(a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(agg.round(4).to_string(index=False),flush=True)
    print(stats[stats.size_bin.isin(["all","21+","33+","37-38"])].round(4).to_string(index=False),flush=True)
    print("COMPLETE",meta,flush=True)

if __name__=="__main__":main()
