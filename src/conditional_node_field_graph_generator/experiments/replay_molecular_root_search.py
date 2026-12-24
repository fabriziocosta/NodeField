"""Matched NSPPK root-residual search replay on saved generated nodes."""
from __future__ import annotations
import argparse,time,os
from pathlib import Path
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_root_targeted_search import root_targeted_refine
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph,write_json_gz
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model

METHODS=("initial","graph_raw_only_feasibility","root_uniform","root_targeted","root_targeted_sqrt","root_targeted_node")

def evaluate_root_search(gen,p,target,req,budget,seed):
    atoms,z,q=p["atoms"],p["z"],p["q"];t=time.perf_counter()
    atoms,a=solve_typed_graph(atoms,p["prob"],p["degree"],p["edge_target"],
                            required_edge_count=p["edge_target"],bond_count_prior=p["bonds"],time_limit=4.)
    results=[gen.score(atoms,a,z,q,target,"initial",time.perf_counter()-t,0,req)]
    for method in METHODS[1:]:
        t=time.perf_counter()
        if a is None:b,e=None,0
        elif method=="graph_raw_only_feasibility":b,e=gen.refine(atoms,a,z,q,method,budget,seed)
        else:
            b,e=root_targeted_refine(gen,atoms,a,q,budget,seed,targeting=method!="root_uniform",
                sqrt_weight=1. if method=="root_targeted_sqrt" else 0.,
                node_prior=z if method=="root_targeted_node" else None,
                node_weight=.5 if method=="root_targeted_node" else 0.)
        results.append(gen.score(atoms,b,z,q,target,method,time.perf_counter()-t,e,req))
    return results

def run(source,out,variants,budget,workers):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    with (source/"proposal-packets.pkl").open("rb") as f:d=load_trusted_artifact(f)
    path=source/"evaluation-model.pkl";tasks=[(p,t,r) for p,t,r in d["tasks"] if r["variant"] in variants]
    if set(variants)!=set(r["variant"] for p,t,r in tasks):raise ValueError("Missing requested replay variants.")
    import psutil
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import evaluate_root_search_packet
    print(f"Root-residual search {len(tasks)} matched starts in {w} workers",flush=True)
    rows=[];now=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        if w==1:
            with path.open("rb") as f:gen=load_trusted_artifact(f)
            stream=(evaluate_root_search(gen,p,t,r,budget,d["seed"]+r["target_id"]*d["draws"]+r["draw"]) for p,t,r in tasks)
        else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as="generator_unordered")(
            delayed(evaluate_root_search_packet)(p,t,r,budget,d["seed"]+r["target_id"]*d["draws"]+r["draw"]) for p,t,r in tasks)
        for i,x in enumerate(stream,1):
            rows.extend(x)
            if i%8==0 or i==len(tasks):print(f"Root-residual {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    rows.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    write_json_gz(out/f"field-{d['size']}.json.gz",dict(metadata=dict(train_size=d["size"],targets=d["targets"],draws=d["draws"],
         variants=variants,methods=METHODS,budget=budget,seed=d["seed"]),rows=rows))
    print(f"COMPLETE {len(rows)} outcomes",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--variants",nargs="+",required=True);p.add_argument("--budget",type=int,default=128)
    p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    a=p.parse_args();run(a.source,a.output,a.variants,a.budget,a.workers)
