"""Evaluate a selected subset of already-generated NodeField proposals.

The local packet and evaluation model come from our own training run; no
new neural training or target information is used by the decoder. Reuse
this for parallel independent evaluation or recovering a partial experiment.
"""
from __future__ import annotations
import argparse,time,os
from pathlib import Path
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nodefield_conditioning import evaluate_field_request,METHODS
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_full_field
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import write_json_gz,read_json_gz

def run(source,output,variants,workers,cohort=None):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    with (source/"proposal-packets.pkl").open("rb") as f:d=load_trusted_artifact(f)
    path=source/"evaluation-model.pkl"
    if not path.exists():path=source/".field_eval.pkl"
    tasks=[(p,t,r) for p,t,r in d["tasks"] if not variants or r["variant"] in variants]
    variants=variants or list(d["variants"])
    if set(r["variant"] for p,t,r in tasks)!=set(variants):raise ValueError("Missing requested variants.")
    import psutil
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    print(f"Saved-packet evaluation: {len(tasks)} requests / {w} workers",flush=True)
    rows=[];t0=time.perf_counter()
    meta=dict(train_size=d["size"],targets=d["targets"],draws=d["draws"],variants=variants,methods=METHODS,
            budget=d["budget"],seed=d["seed"])
    if cohort:
        c=read_json_gz(cohort)
        if "exclusion_targets" in c:meta["exclusion_targets"]=c["exclusion_targets"]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        if w==1:
            with path.open("rb") as f:ev=load_trusted_artifact(f)
            stream=(evaluate_field_request(ev,p,t,r,d["budget"],d["seed"]+r["target_id"]*d["draws"]+r["draw"]) for p,t,r in tasks)
        else:stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as="generator_unordered")(
            delayed(evaluate_full_field)(p,t,r,d["budget"],d["seed"]+r["target_id"]*d["draws"]+r["draw"]) for p,t,r in tasks)
        for i,x in enumerate(stream,1):
            rows.extend(x)
            if i%8==0 or i==len(tasks):print(f"Packet replay {i}/{len(tasks)} in {time.perf_counter()-t0:.1f}s",flush=True)
            if i%32==0 or i==len(tasks):write_json_gz(output/"partial-field.json.gz",dict(metadata=dict(meta,complete_requests=i,expected_requests=len(tasks)),rows=rows))
    rows.sort(key=lambda r:(r["variant"],r["target_id"],r["draw"],r["method"]))
    write_json_gz(output/f"field-{d['size']}.json.gz",dict(metadata=meta,rows=rows))
    (output/"partial-field.json.gz").unlink(missing_ok=True)
    print(f"COMPLETE {len(rows)} outcomes",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--variants",nargs="+",default=None);p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    p.add_argument("--cohort",type=Path,default=None);a=p.parse_args();run(a.source,a.output,a.variants,a.workers,a.cohort)
