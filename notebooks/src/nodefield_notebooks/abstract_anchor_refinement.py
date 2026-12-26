"""Matched field continuation and decoder tests for a fitted pair-anchor model."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch

from nodefield import NodeField, FeasibilityLearningSettings
from .error_sources import heldout_references
from .flow_study import evaluate_draws
from .reconstruction_supervision import saved_split,replay_batches
from .reporting import read_manifest


def _study_data(arm, *, train_limit=None):
    arm=Path(arm)
    protocol=json.loads((arm.parent/"protocol.json").read_text())
    manifest=read_manifest(protocol["source"])
    local=dict(manifest,config=json.loads((arm/"config.json").read_text()))
    limit=protocol["train_count"] if train_limit is None else min(train_limit,protocol["train_count"])
    train=saved_split(manifest,split="train",limit=limit)
    val=saved_split(manifest,split="validation",limit=protocol["validation_count"])
    offset=protocol.get("test_offset",0)
    test=heldout_references(manifest,limit=protocol["test_count"]+offset,
                            seed=protocol.get("reference_seed",291))[offset:]
    return protocol,local,train,val,test


def refine_field(arm,output,*,weights=(0.,.2),steps=800,head_steps=200,seed=919,
                 device="mps",workers=4,train_limit=None,graph_weight=None):
    """Equal-update continuation: imitation versus actual node feasibility feedback.

    Starting from the same fitted flow and trained representation, hold the
    support estimator fixed. The feasibility teacher is fitted exclusively
    on the original real training partition and never sees held-out graphs.
    All arms use the same new training batches and head adaptation budget.
    """
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,train,val,test=_study_data(arm,train_limit=train_limit)
    initial=NodeField.load(arm/"model.pkl",device="cpu")
    batches=replay_batches(initial,manifest,train,batch_size=128)
    v_batches=replay_batches(initial,manifest,val,batch_size=128)
    (output/"protocol.json").write_text(json.dumps(dict(initial=str(arm.resolve()),
        train_count=len(train),validation_count=len(val),test_count=len(test),
        weights=list(weights),steps=steps,head_steps=head_steps,seed=seed,
        graph_weight=graph_weight,source=protocol["source"],
        support_training_count=initial.feasibility_estimator.training_count),indent=2))
    for weight in weights:
        path=output/f"weight_{weight:g}";path.mkdir(exist_ok=True)
        if (path/"metrics.json").exists():continue
        model=NodeField.load(arm/"model.pkl",device=device)
        cfg=(FeasibilityLearningSettings(weight=weight,warmup_steps=0,refresh_interval=200,
             conditions_per_refresh=32,draws=2,readout_steps=80,workers=workers,
             validation_conditions=min(32,len(val))) if weight else None)
        settings=replace(model.settings.training,head_steps=0,node_steps=steps,seed=seed,
            patience=None,restore_best=False,validation_interval=200,feasibility_learning=cfg,
            graph_weight=model.settings.training.graph_weight if graph_weight is None else graph_weight)
        model.settings=replace(model.settings,training=settings,
                               generation=replace(model.settings.generation,use_feasibility=False))
        bat=lambda:(b.to(device) for b in batches)
        valid=lambda:(b.to(device) for b in v_batches)
        print("Continue",weight,flush=True)
        start=perf_counter()
        history=model.fit(bat,validation_batches=valid,verbose=1)
        field_time=perf_counter()-start
        pd.DataFrame(history).to_csv(path/"field_training.csv",index=False)
        # Adapt both heads on actual resulting proposals with matching budget.
        start=perf_counter()
        head=model.fit_head_on_samples(bat,steps=head_steps,generated_fraction=.5,
            max_examples=min(len(train),2048),validation_batches=valid,verbose=1)
        head_time=perf_counter()-start
        pd.DataFrame(head).to_csv(path/"head_training.csv",index=False)
        row=dict(weight=weight,field_seconds=field_time,head_seconds=head_time)
        for split,refs,draws in (("validation",val,2),("test",test,3)):
            rows,div,timing=evaluate_draws(model,refs,draws=draws,seed=protocol["seed"]+10)
            rows.to_csv(path/f"{split}_draws.csv",index=False)
            div.to_csv(path/f"{split}_diversity.csv",index=False)
            row.update({f"{split}_{k}":v for k,v in timing.items()})
        model.save(path/"model.pkl")
        (path/"metrics.json").write_text(json.dumps(row,indent=2))
        if device=="mps":torch.mps.empty_cache()


def sweep_distance_fusion(arm,output,*,weights=(0.,.25,.5,.75,1.),device="cpu"):
    """Blend edge existence with distance-one probabilities, select on validation only."""
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/"model.pkl",device=device)
    domain=protocol["domain"];error="relative_l2" if domain=="molecular" else "structural_error"
    valid="valid" if domain=="molecular" else "exact"
    rows=[]
    for weight in weights:
        model.head.set_distance_fusion(weight)
        table,_,timing=evaluate_draws(model,val,draws=2,seed=protocol["seed"]+30)
        means=table.groupby("query")
        rows.append(dict(weight=weight,feasible=means.feasible.mean().mean(),valid=means[valid].mean().mean(),
                         error=means[error].mean().mean(),violations=means.violations.mean().mean(),**timing))
        table.to_csv(output/f"validation_{weight:g}.csv",index=False)
    val_table=pd.DataFrame(rows).sort_values(["feasible","error","violations"],ascending=[False,True,True])
    val_table.to_csv(output/"validation.csv",index=False)
    selected=float(val_table.iloc[0].weight)
    for weight in sorted(set((0.,selected))):
        model.head.set_distance_fusion(weight)
        table,div,_=evaluate_draws(model,test,draws=3,seed=protocol["seed"]+30)
        table.to_csv(output/f"test_{weight:g}.csv",index=False)
        div.to_csv(output/f"test_{weight:g}_diversity.csv",index=False)
    (output/"selected.json").write_text(json.dumps(dict(weight=selected,domain=domain,
        error=error,valid=valid,source=str(arm.resolve())),indent=2))
    print(val_table.to_string(index=False),flush=True)


def refinement_summary(output,*,error,valid):
    rows=[]
    for path in sorted(Path(output).glob("weight_*/metrics.json")):
        row=json.loads(path.read_text())
        for split in ("validation","test"):
            table=pd.read_csv(path.parent/f"{split}_draws.csv")
            group=table.groupby("query")
            for k in (error,valid,"feasible","violations","head_edge_ap"):
                row[f"{split}_{k}"]=float(group[k].mean().mean())
            row[f"{split}_any_valid"]=float(group[valid].max().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_repair_budget(arms,output,*,reference_arm,queries=32,budget=24,seed=1394):
    """One identical-budget raw draw per held-out request; learned repair only.

    The graph-level metrics are measured on the repaired candidate when the
    hard Boolean support gate passes; otherwise retain the raw graph for error
    reporting, with accepted=False. No chemistry oracle guides the search.
    """
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    from tqdm.auto import tqdm
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,_,_,_,references=_study_data(reference_arm,train_limit=1)
    references=references[:queries]
    for name,path in arms.items():
        model=NodeField.load(Path(path)/'model.pkl',device='cpu')
        adapter=model.domain_adapter
        adapter.workers=1
        transformer=adapter.node_transformer
        while transformer is not None:
            for attr in ('workers','n_jobs'):
                if hasattr(transformer,attr):
                    setattr(transformer,attr,1)
            transformer=getattr(transformer,'node_transformer',None)
        cond=adapter.conditions(references)
        start=perf_counter()
        proposals=model.propose(cond,seed=seed)
        with FeasibilityRepair.resolve(model,budget,model.ensure_feasibility().predict,seed,workers=1) as repair:
            candidates=repair.decode_many(proposals)
            rows=[]
            for i,(q,c) in enumerate(tqdm(zip(cond,candidates),total=len(cond),desc=name)):
                begin=perf_counter()
                raw=adapter.evaluate(q,c)
                raw_feasible=c is not None and bool(repair.keep([c])[0])
                before=repair.evaluations
                fixed=repair.recover(q,c) if c is not None and not raw_feasible else None
                final=fixed if fixed is not None else c
                row=dict(query=i,raw_feasible=raw_feasible,accepted=raw_feasible or fixed is not None,
                         repaired=fixed is not None,repair_evaluations=repair.evaluations-before,
                         repair_seconds=perf_counter()-begin)
                row.update({f'raw_{k}':v for k,v in raw.items()})
                row.update(adapter.evaluate(q,final))
                rows.append(row)
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)
        print(name,dict(seconds=perf_counter()-start,accepted=sum(r['accepted'] for r in rows),
                       attempts=repair.attempted,scored=repair.evaluations),flush=True)
    (output/'protocol.json').write_text(json.dumps(dict(arms={k:str(v) for k,v in arms.items()},
        reference_arm=str(reference_arm),queries=len(references),budget=budget,seed=seed,
        source=protocol['source']),indent=2))


def continue_flow_rollout(arm,output,*,weights=(0.,.3,.8),steps=800,head_steps=200,
                          rollout_steps=2,seed=1441,device='mps',workers=3,train_limit=None):
    """Matched continuation comparing teacher-forced flow with its own rollout.

    Start from the same trained flow and head. All arms retain ordinary flow
    matching, use identical real training batches and optimizer updates, and
    adapt the head with the same budget. The added differentiable trajectory
    starts only from the inference prior; no real node state enters it.
    Runtime is measured because on-policy training costs more per step.
    """
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,train,val,test=_study_data(arm,train_limit=train_limit)
    initial=NodeField.load(arm/'model.pkl',device='cpu')
    initial.domain_adapter.workers=workers
    batches=replay_batches(initial,manifest,train,batch_size=128)
    validation=replay_batches(initial,manifest,val,batch_size=128)
    meta=dict(protocol,initial=str(arm.resolve()),train_count=len(train),weights=list(weights),
              steps=steps,head_steps=head_steps,rollout_steps=rollout_steps,continuation_seed=seed)
    (output/'protocol.json').write_text(json.dumps(meta,indent=2))
    for weight in weights:
        path=output/f'weight_{weight:g}';path.mkdir(exist_ok=True)
        if (path/'metrics.json').exists():continue
        model=NodeField.load(arm/'model.pkl',device=device)
        settings=replace(model.settings.training,head_steps=0,node_steps=steps,seed=seed,
            patience=None,restore_best=False,validation_interval=200,feasibility_learning=None,
            rollout_weight=weight,rollout_steps=rollout_steps)
        model.settings=replace(model.settings,training=settings,
                               generation=replace(model.settings.generation,use_feasibility=False))
        bat=lambda:(b.to(device) for b in batches)
        valid=lambda:(b.to(device) for b in validation)
        print('Rollout continuation',weight,flush=True)
        start=perf_counter()
        history=model.fit(bat,validation_batches=valid,verbose=1)
        field_time=perf_counter()-start
        pd.DataFrame(history).to_csv(path/'field_training.csv',index=False)
        start=perf_counter()
        head=model.fit_head_on_samples(bat,steps=head_steps,generated_fraction=.5,
            max_examples=min(len(train),2048),validation_batches=valid,verbose=1)
        head_time=perf_counter()-start
        pd.DataFrame(head).to_csv(path/'head_training.csv',index=False)
        row=dict(weight=weight,rollout_steps=rollout_steps,field_seconds=field_time,head_seconds=head_time,
                 train_count=len(train),steps=steps)
        for split,refs,draws in (('validation',val,2),('test',test,3)):
            records,div,timing=evaluate_draws(model,refs,draws=draws,seed=protocol['seed']+10)
            records.to_csv(path/f'{split}_draws.csv',index=False)
            div.to_csv(path/f'{split}_diversity.csv',index=False)
            row.update({f'{split}_{k}':v for k,v in timing.items()})
        model.save(path/'model.pkl')
        (path/'config.json').write_text((arm/'config.json').read_text())
        (path/'metrics.json').write_text(json.dumps(row,indent=2))
        print('Completed',row,flush=True)
        if device=='mps':torch.mps.empty_cache()
