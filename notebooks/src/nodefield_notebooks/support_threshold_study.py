"""Evaluate graph-level minimum support on matched held-out molecular queries."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from nodefield import NodeField
from .component_ablation import latest
from .error_sources import heldout_references
from .reconstruction_supervision import saved_split
from .reporting import read_manifest


def study(output, *, train_limit=4096, queries=32, thresholds=(1,2,3,5,10,20),
          repair_queries=6, repair_budget=24, support_model=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if support_model is None:
        run=latest("molecular")
        manifest=read_manifest(run)
        model=NodeField.load(run,device="cpu")
        train=saved_split(manifest,split="train",limit=train_limit)
        print("Fit support on",len(train),"training graphs",flush=True)
        start=perf_counter()
        model.domain_adapter.workers=4
        model.fit_feasibility(train,batch_size=512,verbose=1)
        train_count=len(train)
        fit_seconds=perf_counter()-start
        model.save(output/"support_model.pkl")
    else:
        source=Path(support_model)
        original=json.loads((source.parent/"protocol.json").read_text())
        run=Path(original["source"])
        manifest=read_manifest(run)
        model=NodeField.load(source,device="cpu")
        train_count=original["train_count"]
        fit_seconds=original["fit_seconds"]
    refs=heldout_references(manifest,limit=queries,seed=28611)
    q=model.domain_adapter.conditions(refs)
    true_graphs=model.domain_adapter.graphs(refs)
    estimator=model.feasibility_estimator
    config=dict(train_count=train_count,test_queries=len(refs),thresholds=list(thresholds),
                source=str(run),fit_seconds=fit_seconds,repair_queries=repair_queries,
                repair_budget=repair_budget,seed=28611,raw_samples_per_query=4)
    (output/"protocol.json").write_text(json.dumps(config,indent=2))
    print("Generate a common raw candidate pool",flush=True)
    candidates=[];rows=[]
    for i,condition in enumerate(q):
        r=model.generate_samples(condition,n_samples=4,max_attempts=8,proposal_draws=2,
            batch_size=8,seed=28611+i,use_feasibility=False,deduplicate=True,
            feasibility_repair_budget=0,conditioning_refinement_budget=0,repair_workers=1)
        for c in r.candidates:
            candidates.append(c.graph)
            rows.append(dict(query=i,**model.domain_adapter.evaluate(condition,c)))
    raw=pd.DataFrame(rows)
    raw.to_csv(output/"raw_pool.csv",index=False)
    summary=[]
    for threshold in thresholds:
        estimator.set_min_support(threshold)
        held=estimator.predict(true_graphs)
        ok=estimator.predict(candidates)
        accepted=raw.loc[ok]
        summary.append(dict(threshold=threshold,real_retained=int(held.sum()),real_total=len(held),
            raw_accepted=int(ok.sum()),raw_total=len(ok),accepted_queries=accepted["query"].nunique(),
            valid_accepted=int(accepted.valid.sum()),valid_rate=float(accepted.valid.mean()),
            mean_l2=float(accepted.relative_l2.mean()),best_l2=float(accepted.groupby("query").relative_l2.min().mean())))
        pd.DataFrame(summary).to_csv(output/"thresholds.csv",index=False)
        print(summary[-1],flush=True)
    # Independently ablate the graded repair score on the same proposal seeds.
    repair_rows=[]
    original=model.settings.generation
    for threshold in thresholds:
        estimator.set_min_support(threshold)
        for guidance in ("local","support"):
            model.settings=replace(model.settings,generation=replace(original,repair_guidance=guidance))
            for i,condition in enumerate(q[:repair_queries]):
                t=perf_counter()
                r=model.generate_samples(condition,n_samples=2,max_attempts=6,proposal_draws=3,
                    batch_size=6,seed=28611+i,use_feasibility=True,deduplicate=True,
                    feasibility_repair_budget=repair_budget,conditioning_refinement_budget=0,repair_workers=1)
                evals=[model.domain_adapter.evaluate(condition,c) for c in r.candidates]
                repair_rows.append(dict(threshold=threshold,guidance=guidance,query=i,elapsed=perf_counter()-t,
                    **r.statistics,valid=int(sum(e["valid"] for e in evals)),
                    best_l2=min((e["relative_l2"] for e in evals),default=np.nan)))
                pd.DataFrame(repair_rows).to_csv(output/"repair.csv",index=False)
            print("DONE",threshold,guidance,flush=True)
    estimator.set_min_support(1)
    (output/"finished.json").write_text(json.dumps(dict(status="complete")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--train-limit",type=int,default=4096)
    parser.add_argument("--queries",type=int,default=32)
    parser.add_argument("--repair-queries",type=int,default=6)
    parser.add_argument("--repair-budget",type=int,default=24)
    parser.add_argument("--thresholds",type=int,nargs="+",default=(1,2,3,5,10,20))
    parser.add_argument("--support-model")
    a=parser.parse_args();study(a.output,train_limit=a.train_limit,queries=a.queries,
                                repair_queries=a.repair_queries,repair_budget=a.repair_budget,thresholds=a.thresholds,support_model=a.support_model)
