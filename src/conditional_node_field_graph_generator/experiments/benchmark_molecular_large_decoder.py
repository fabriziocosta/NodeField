"""Real larger NCI molecular decoder stress (39–122 atoms, oracle node inputs).

These molecules are beyond the trained set generator's capacity. We supply
actual training-fitted node coordinates and true atom inventory to the frozen
typed head as a controlled computational stress test, not a vector-only
generation claim. All-pair, screened and constructive initialization obey
the same exact N/E and chemical validity requirements. Fixed 64-evaluation
search tests identical starting graphs and score under two exact feature/
feasibility implementations, independently of earlier stopping.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np

from conditional_node_field_graph_generator.experiments import benchmark_molecular_decoder_scaling as b
from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import construct_typed_graph


def score(p,a):
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import molecular_violations
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule
    if a is None or molecule(p["atoms"],a,allow_aromatic=True) is None:
        return dict(valid=False,exact_counts=False,cosine=None,raw_l2=None,violations=None)
    g=typed_graph(p["atoms"],a);q=fast_graph_transform([g],b._EV.raw.graph_kernel).toarray()[0]
    t=p["q"]
    return dict(valid=True,exact_counts=bool(np.count_nonzero(np.triu(a,1))==p["required_edges"]),
                cosine=float(np.dot(q,t)/(np.linalg.norm(q)*np.linalg.norm(t))),raw_l2=float(np.linalg.norm(q-t)/np.linalg.norm(t)),
                violations=float(molecular_violations(b._EV.feasibility,[g],specialize=True)[0]))


def measures(smiles,bin_name,index,budget,limit,screened,restarts):
    from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import molecular_violations
    b.init()
    case=parse_large(smiles,max_size=128)
    if case is None:raise ValueError(f"Invalid NCI test case: {smiles}")
    p,head=b.model_packet(case);n=len(p["atoms"])
    meta=dict(dataset="NCI first-5K; oracle true nodes and atom inventory",request=index,smiles=case.smiles,n=n,
              size_bin=bin_name,budget=budget,total_pairs=n*(n-1)//2,**head)
    args=(p["atoms"],p["prob"],p["degree"],p["edge_target"])
    kw=dict(bond_count_prior=p["bonds"],required_edge_count=p["required_edges"])
    rows=[];starts={}
    for method in ("all_pairs","screened","constructive"):
        diag={}
        if method=="all_pairs":
            (_,a),dt=b.timed(solve_typed_graph,*args,**kw,time_limit=limit,diagnostics=diag)
        elif method=="screened":
            (_,a),dt=b.timed(solve_typed_graph,*args,**kw,time_limit=limit,candidate_limit=screened,diagnostics=diag)
        else:
            (_,a),dt=b.timed(construct_typed_graph,*args,**kw,restarts=restarts,seed=914+index)
        starts[method]=a
        row=dict(meta,stage="initializer",method=method,seconds=dt,solver_objective=b.solver_cost(p,a),**score(p,a))
        row.update(candidate_pairs=diag.get("candidate_pairs"),fallback_used=diag.get("fallback_used"),milp_calls=diag.get("milp_calls"))
        rows.append(row)
    first=next((k for k in starts if starts[k] is not None),None)
    if first is None:
        starts["perturbed_oracle"]=b.perturbed(case,914+index);first="perturbed_oracle"
    seed=914+index;atoms,z,q=p["atoms"],p["z"],p["q"]
    # Per-estimator exact feasibility equivalence on the actual initial graph.
    g=typed_graph(atoms,starts[first])
    ref,td=b.timed(molecular_violations,b._EV.feasibility,[g],specialize=False)
    optimized,to=b.timed(molecular_violations,b._EV.feasibility,[g],specialize=True)
    assert np.array_equal(ref,optimized),(n,ref,optimized)
    # Same starting adjacency and 64 evaluations, two exact implementation
    # levels. Use the sophisticated node+graph term and the raw-only ablation.
    for method in ("graph_raw_plus_feasibility","graph_raw_only_feasibility"):
        results={}
        for specialized in (False,True):
            rep,dt=b.timed(raw_search_result,b._EV,atoms,starts[first],z,q,method,budget,seed,
                            optimized=True,target_loss=None,feasibility_specialized=specialized,
                            pair_batch=specialized and method=="graph_raw_only_feasibility",aggregate_graph=specialized)
            results[specialized]=(rep,dt)
        old,new=results[False][0],results[True][0]
        same=bool(np.array_equal(old.adjacency,new.adjacency))
        trace_same=old.trace==new.trace
        for specialized,(rep,dt) in results.items():
            row=dict(meta,stage=method,method="specialized" if specialized else "generic_direct",
                     start_kind=first,seconds=dt,evaluated=rep.evaluated,objective_seconds=rep.stats.objective_seconds,
                     final_loss=rep.final_loss,same_final_adjacency=same,same_trace=trace_same,
                     initial_feas_generic_seconds=td,initial_feas_specialized_seconds=to,
                     **score(p,rep.adjacency))
            rows.append(row)
    # Reconstruct from the other valid proposed initializers using the fast
    # specialized node+raw score. This is a quality comparison at equal
    # search budget, not the same-trajectory implementation test above.
    for k,a in starts.items():
        if k==first or a is None:continue
        rep,dt=b.timed(raw_search_result,b._EV,atoms,a,z,q,"graph_raw_plus_feasibility",budget,seed,
                       optimized=True,target_loss=None,feasibility_specialized=True)
        rows.append(dict(meta,stage="graph_raw_plus_feasibility",method="specialized",start_kind=k,seconds=dt,
                         evaluated=rep.evaluated,objective_seconds=rep.stats.objective_seconds,final_loss=rep.final_loss,
                         **score(p,rep.adjacency)))
    return rows


def main():
    import pandas as pd
    from joblib import Parallel,delayed,parallel_config
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path(".artifacts/molecular_size_scaling/features/large_feature_timings.csv"))
    p.add_argument("--output",type=Path,default=Path(".artifacts/molecular_size_scaling/decoder/nci_large"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--budget",type=int,default=64)
    p.add_argument("--time-limit",type=float,default=4.)
    p.add_argument("--screened",type=int,default=8)
    p.add_argument("--restarts",type=int,default=6)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.source).drop_duplicates("smiles")
    selected=[]
    for bin_name,g in df.groupby("size_bin",sort=False):
        g=g.sort_values("atoms")
        if len(g)>=2:
            # Two representative real graphs near opposite ends of each bin.
            g=g.iloc[[len(g)//4,min(len(g)-1,3*len(g)//4)]].drop_duplicates("smiles")
        for _,r in g.iterrows():selected.append((r["smiles"],str(bin_name),int(r["atoms"])))
    meta=dict(dataset="NCI first-5K",oracle_nodes_and_atom_inventory=True,workers=a.workers,budget=a.budget,
              time_limit=a.time_limit,screened=a.screened,restarts=a.restarts,sizes=[x[2] for x in selected])
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    rows=[];t=time.perf_counter()
    with (a.output/"partial.jsonl").open("w") as f,parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(measures)(s,k,i,a.budget,a.time_limit,a.screened,a.restarts) for i,(s,k,_) in enumerate(selected))
        for k,res in enumerate(stream,1):
            for r in res:f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush();rows.extend(res)
            print(f"{k}/{len(selected)} n={res[0]['n']} elapsed {time.perf_counter()-t:.1f}s",flush=True)
    d=pd.DataFrame(rows).sort_values(["n","stage","method"]);d.to_csv(a.output/"measurements.csv",index=False)
    print(d[["n","stage","method","seconds","valid","cosine","raw_l2"]].round(4).to_string(index=False),flush=True)
    meta["elapsed_seconds"]=time.perf_counter()-t;(a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"COMPLETE {len(d)} outcomes",flush=True)

if __name__=="__main__":main()
