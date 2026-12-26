"""Matched comparison of NSPPK and feasibility-aligned AbstractGraph node features."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch

from nodefield import NodeField
from .embedding_dimension import run_arm
from .error_sources import heldout_references
from .reconstruction_supervision import saved_split
from .reporting import read_manifest


def compare(run,output,*,seed=291,device="mps",train_limit=2048,workers=3,variants=None):
    """Retain raw NSPPK conditioning and direct scoring; match final node dimension."""
    run=Path(run)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_manifest(run)
    base=NodeField.load(run,device="cpu")
    train=saved_split(manifest,split="train",limit=train_limit)
    val=saved_split(manifest,split="validation",limit=32)
    test=heldout_references(manifest,limit=64,seed=seed)
    protocol=dict(source=str(run.resolve()),source_sha256=manifest.get("model_sha256"),
                  train_count=len(train),validation_count=len(val),test_count=len(test),
                  seed=seed,operators=[s.name for s in base.domain_adapter.feasibility_decompositions],
                  condition="raw NSPPK",context="nonlinear",node_dim=64)
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2))
    arms=(("abstract_feasibility",64,"feasibility_abstract"),("nsppk_learned",32,"source"))
    for variant,dimension,representation in arms:
        if variants is not None and variant not in variants:
            continue
        path=output/variant
        if (path/"metrics.json").exists():continue
        run_arm(base,manifest,train,val,test,dimension=dimension,output=path,
                seed=seed,device=device,workers=workers,
                representation_mode=representation,context_mode="nonlinear")


def summary(output, *, sum_baseline=None):
    """Equal-query means from raw draws and the true-node intervention."""
    sources={p.parent.name:p.parent for p in Path(output).glob("*/metrics.json")}
    if sum_baseline is not None:
        p=Path(sum_baseline)
        if (p/"metrics.json").exists():sources["nsppk_sum"]=p
    result=[]
    for label,path in sources.items():
        meta=json.loads((path/"metrics.json").read_text())
        row=dict(variant=label,**meta)
        for group,file in (("generated","test_draws.csv"),("true","test_true_nodes.csv"),("validation","validation_draws.csv")):
            table=pd.read_csv(path/file)
            means=table.groupby("query")
            for key in ("relative_l2","valid","feasible","violations","decoded","head_edge_ap","head_label_accuracy","exact_topology","relative_context_error"):
                row[f"{group}_{key}"]=float(means[key].mean().mean())
            row[f"{group}_any_feasible"]=float(means.feasible.max().mean())
        result.append(row)
    return pd.DataFrame(result)


def paired(output, *, replicates=4000, seed=591):
    """Paired query-cluster bootstrap: AbstractGraph minus NSPPK learned-context arm."""
    variants=("abstract_feasibility","nsppk_learned")
    files=[Path(output)/v/"test_draws.csv" for v in variants]
    if not all(p.exists() for p in files):
        return pd.DataFrame()
    rng=np.random.default_rng(seed)
    metrics=["relative_l2","valid","feasible","violations"]
    a,b=[pd.read_csv(p).groupby("query")[metrics].mean() for p in files]
    rows=[]
    for metric in metrics:
        changes=(a[metric]-b[metric]).dropna().to_numpy()
        draws=rng.choice(changes,size=(replicates,len(changes)),replace=True).mean(1)
        lo,hi=np.quantile(draws,[.025,.975])
        rows.append(dict(metric=metric,queries=len(changes),difference=changes.mean(),lower=lo,upper=hi))
    return pd.DataFrame(rows)


def fragment_diagnostic(output, *, seed=303, draws=3, device="cpu"):
    """A new repeat of raw sampling, measuring each feasibility decomposition separately."""
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    path=Path(output)
    meta=json.loads((path/"protocol.json").read_text())
    manifest=read_manifest(meta["source"])
    refs=heldout_references(manifest,limit=meta["test_count"],seed=meta["seed"])
    rows=[]
    for variant in ("nsppk_learned","abstract_feasibility"):
        arm=path/variant
        if not (arm/"metrics.json").exists():
            continue
        model=NodeField.load(arm/"model.pkl",device=device)
        q=np.repeat(model.domain_adapter.conditions(refs),draws,axis=0)
        proposals=model.propose(q,seed=seed)
        decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=1)
        candidates=decoder.decode_many(proposals)
        indices=[i for i,c in enumerate(candidates) if c is not None]
        support=model.ensure_feasibility()
        values=support.violations([candidates[i].graph for i in indices])
        for col,name in enumerate(support.estimator_names):
            for i,value in zip(indices,values[:,col]):
                rows.append(dict(variant=variant,query=i//draws,draw=i%draws,
                                 decomposition=name,violations=float(value)))
    frame=pd.DataFrame(rows)
    frame.to_csv(path/"fragment_diagnostic.csv",index=False)
    return frame


def temperature_sweep(output, *, variants=("abstract_feasibility","nsppk_learned"),
                      temperatures=(.25,.5,1.), device="cpu"):
    """Select a sampler temperature on validation support; compare new raw test draws."""
    from .flow_study import evaluate_draws
    path=Path(output)
    meta=json.loads((path/"protocol.json").read_text())
    manifest=read_manifest(meta["source"])
    val=saved_split(manifest,split="validation",limit=meta["validation_count"])
    test=heldout_references(manifest,limit=meta["test_count"],seed=meta["seed"])
    out=path/"temperature"
    out.mkdir(exist_ok=True)
    for variant in variants:
        arm=path/variant
        if not (arm/"metrics.json").exists():continue
        directory=out/variant;directory.mkdir(exist_ok=True)
        if (directory/"selected_test.csv").exists():continue
        model=NodeField.load(arm/"model.pkl",device=device)
        records=[]
        for temp in temperatures:
            model.backbone.set_integration(temperature=temp)
            rows,div,timing=evaluate_draws(model,val,draws=2,seed=meta["seed"]+20)
            rows["temperature"]=temp
            rows.to_csv(directory/f"validation_{temp}.csv",index=False)
            means=rows.groupby("query")
            records.append(dict(temperature=temp,feasible=means.feasible.mean().mean(),
                violations=means.violations.mean().mean(),valid=means.valid.mean().mean(),
                relative_l2=means.relative_l2.mean().mean(),**timing))
        table=pd.DataFrame(records).sort_values(["feasible","violations","relative_l2"],ascending=[False,True,True])
        table.to_csv(directory/"validation.csv",index=False)
        best=float(table.iloc[0].temperature)
        model.backbone.set_integration(temperature=best)
        rows,_,_=evaluate_draws(model,test,draws=3,seed=meta["seed"]+20)
        rows["temperature"]=best
        rows.to_csv(directory/"selected_test.csv",index=False)
        print(variant, table.to_string(index=False), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--variants",nargs="+",default=None)
    args=p.parse_args();torch.set_num_threads(2)
    compare(args.run,args.output,variants=args.variants)
