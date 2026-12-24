"""Validate exact specialized feasibility and second-stage candidate scoring.

Compare fitted original five-component AbstractGraph stack, generic direct
scalar reduction (v1), and specialized standard operators (v2) on actual
decoded/re-embedded graphs and real larger NCI molecules. Independently replay
fixed-budget searches from saved expanded-model initial graphs; candidate
trajectory must remain identical, not merely similar final NSPPK vectors.
"""
from __future__ import annotations
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from conditional_node_field_graph_generator.experiments import benchmark_molecular_decoder_scaling as b


def graph_validation(output):
    import pandas as pd
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz
    from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import forbidden_count_direct,forbidden_count_specialized,molecular_violations
    b.init()
    by_group={}
    d=read_json_gz(".artifacts/molecular_size_scaling/generation_expanded_frozen/generation.json.gz")
    for r in d["rows"]:
        if r["valid"]:
            g=typed_graph(np.asarray(r["atoms"],int),np.asarray(r["adjacency"],np.int8))
            by_group.setdefault(("learned_decoded",r["target_bin"]),[]).append(g)
    nc=pd.read_csv(".artifacts/molecular_size_scaling/features/large_feature_timings.csv").drop_duplicates("smiles")
    for _,r in nc.iterrows():
        c=parse_large(r["smiles"],max_size=128)
        if c is not None:
            by_group.setdefault(("NCI real",str(r["size_bin"])),[]).append(typed_graph(c.atoms,c.adjacency))
    rows=[]
    for (dataset,size),graphs in by_group.items():
        # Compare component-wise, not merely sums where differences could cancel.
        for _,name,est in b._EV.feasibility._selected_estimators():
            old,told=b.timed(est.number_of_violations,graphs)
            direct,td=b.timed(lambda:[forbidden_count_direct(g,est) for g in graphs])
            special,ts=b.timed(lambda:[forbidden_count_specialized(g,est) for g in graphs])
            np.testing.assert_array_equal(old,direct)
            np.testing.assert_array_equal(old,special)
            rows.append(dict(dataset=dataset,size_bin=size,component=name,graphs=len(graphs),n_mean=np.mean([len(g) for g in graphs]),
                             reference_seconds=told,generic_direct_seconds=td,specialized_seconds=ts,
                             nonzero=int(np.count_nonzero(old)),maximum=float(np.max(old)),max_difference=0.))
        print("validated",dataset,size,len(graphs),flush=True)
    pd.DataFrame(rows).to_csv(output/"component_validation.csv",index=False)


def replay(p,r,initial,budget):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result
    b.init();atoms,z,q=p["atoms"],p["z"],p["q"];a=np.asarray(initial["adjacency"],np.int8)
    assert np.array_equal(atoms,initial["atoms"])
    request=int(r["target_id"]);rows=[]
    for method in ("graph_raw_only_feasibility","graph_raw_plus_feasibility"):
        results={}
        order=(False,True) if request%2==0 else (True,False)
        for v2 in order:
            rep,dt=b.timed(raw_search_result,b._EV,atoms,a,z,q,method,budget,914+request,optimized=True,
                           target_loss=None,feasibility_specialized=v2,pair_batch=v2 and method=="graph_raw_only_feasibility",
                           aggregate_graph=v2)
            results[v2]=rep,dt
        old,new=results[False][0],results[True][0]
        equal=bool(np.array_equal(old.adjacency,new.adjacency) and old.trace==new.trace)
        for v2,(rep,dt) in results.items():
            rows.append(dict(request=request,n=len(atoms),size_bin=r["target_bin"],stage=method,
                             method="v2_specialized" if v2 else "v1_generic_direct",seconds=dt,evaluated=rep.evaluated,
                             final_loss=rep.final_loss,trace_same=equal,adjacency_same=bool(np.array_equal(old.adjacency,new.adjacency)),
                             objective_seconds=rep.stats.objective_seconds,proposal_seconds=rep.stats.proposal_seconds))
    return rows


def main():
    import pandas as pd
    from joblib import Parallel,delayed,parallel_config
    from joblib.externals import cloudpickle
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=Path(".artifacts/molecular_size_scaling/decoder/v2"))
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--per-bin",type=int,default=4)
    ap.add_argument("--budget",type=int,default=64)
    ap.add_argument("--skip-components",action="store_true")
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    if not a.skip_components:graph_validation(a.output)
    packet=Path(".artifacts/molecular_size_scaling/generation_expanded_frozen/proposal-packets.pkl")
    with packet.open("rb") as f:d=load_trusted_artifact(f)
    record=read_json_gz(".artifacts/molecular_size_scaling/generation_expanded_frozen/generation.json.gz")
    initials={int(r["target_id"]):r for r in record["rows"] if r["method"]=="initial" and r["valid"]}
    specs=[];counts=Counter()
    for p,t,r in d["tasks"]:
        k=int(r["target_id"]);g=r["target_bin"]
        if k not in initials or counts[g]>=a.per_bin:continue
        counts[g]+=1;specs.append((p,r,initials[k]))
    rows=[]
    with (a.output/"partial.jsonl").open("w") as f,parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(replay)(p,r,i,a.budget) for p,r,i in specs)
        for k,rs in enumerate(stream,1):
            for r in rs:f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush();rows.extend(rs)
            print(f"replay {k}/{len(specs)} n={rs[0]['n']} elapsed {time.perf_counter()-start:.1f}s",flush=True)
    frame=pd.DataFrame(rows).sort_values(["request","stage","method"]);frame.to_csv(a.output/"measurements.csv",index=False)
    summary=frame.groupby(["size_bin","stage","method"],sort=False).agg(requests=("request","size"),
        seconds=("seconds","median"),same_trace=("trace_same","all"),same_adjacency=("adjacency_same","all")).reset_index()
    summary.to_csv(a.output/"summary.csv",index=False)
    meta=dict(requests=len(specs),budget=a.budget,workers=a.workers,elapsed_seconds=time.perf_counter()-start,
              trace_all_equal=bool(frame.trace_same.all()),adjacency_all_equal=bool(frame.adjacency_same.all()))
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(summary.to_string(index=False),flush=True);print("COMPLETE",meta,flush=True)

if __name__=="__main__":main()
