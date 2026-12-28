"""Time-bounded, paired NodeField component ablations (no held-out fitting).

Run as a module with --output and --seconds. Completed arms are written
atomically to their own directories, so results survive interruption. The
short study intentionally uses fixed training updates and reports actual cost.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import json
import traceback

import networkx as nx
import numpy as np
import pandas as pd
import torch

from nodefield import NodeField, GraphAdapter, TrainingSettings, GenerationSettings, DecoderPreferenceSettings
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches
from nodefield.training.feasibility_learning import FeasibilityLearningSettings
from nodefield.domains.artificial.component_quality import ArtificialParameterQualityCondition
from nodefield.domains.artificial.study import artificial_measurements
from .artificial_data import artificial_corpus
from .artificial_quality import augmented_artificial_corpus, fit_artificial_parameter_condition
from .error_sources import heldout_references
from .reconstruction_supervision import saved_split
from .flow_study import evaluate_draws
from .reporting import read_manifest


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=str))
    tmp.replace(path)


def latest(domain):
    root=Path(".artifacts/runs")/domain
    return root/json.loads((root/"latest.json").read_text())["run"]


def support_measure(model, q, candidate, ref):
    g=candidate.graph
    a=model.domain_adapter
    row=dict(a.evaluate(q,candidate))
    row.update(error=float(model._score(q,[candidate])[0]),
               feasible=bool(model.feasibility_estimator.predict([g])[0]),
               violations=float(model.feasibility_estimator.number_of_violations([g])[0]),
               exact_typed=nx.is_isomorphic(ref,g,node_match=lambda a,b:a["label"]==b["label"],
                                           edge_match=lambda a,b:a["label"]==b["label"]))
    return row


INFERENCE_ARMS = [
    ("full",{}), ("no_refine",dict(refine=0)), ("no_repair",dict(repair=0)),
    ("no_gate",dict(gate=False,repair=0)), ("no_gate_no_refine",dict(gate=False,repair=0,refine=0)),
    ("gate_repair",dict(guidance="gate")), ("count_repair",dict(guidance="count")),
    ("no_latent_correction",dict(correct_context=False)), ("greedy_decoder",dict(strategy="greedy")),
    ("no_degree_penalty",dict(degree_weight=0.)), ("existence_odds",dict(typed_odds=False)),
    ("no_rank",dict(rank_candidates=False)), ("no_dedup",dict(deduplicate=False)),
    ("no_hard_inventory",dict(enforce_node_inventory=False,enforce_edge_inventory=False)),
    ("relocation_only",dict(repair_moves=("relocate",),refinement_moves=("relocate",))),
    ("swap_only",dict(repair_moves=("swap",),refinement_moves=("swap",))),
]


def inference_study(out, deadline, *, device, queries=8, query_offset=0,
                    domains=("molecular","artificial"), arms=None):
    mol=latest("molecular"); mm=read_manifest(mol)
    quality=Path(".artifacts/experiments/graph_condition/quality_generator_additive_40k")
    am={"dataset":json.loads((quality/"protocol.json").read_text())["split"]}
    sources=[("molecular",mol,mm),("artificial",quality/"quality_mixed"/"model.pkl",am)]
    for domain,path,manifest in sources:
        if domain not in domains: continue
        if perf_counter()>deadline: return
        model=NodeField.load(path,device=device)
        refs=heldout_references(manifest,limit=queries+query_offset,seed=28401)[query_offset:]
        if len(refs)!=queries:
            raise ValueError(f"Expected {queries} held-out references after offset {query_offset}, got {len(refs)}")
        q=model.domain_adapter.conditions(refs)
        graphs=model.domain_adapter.graphs(refs)
        g0=model.settings.generation; d0=model.decoder
        for arm,overrides in INFERENCE_ARMS:
            if arms is not None and arm not in arms: continue
            dest=out/"inference"/domain/arm
            if (dest/"complete.json").exists(): continue
            if perf_counter()>deadline: return
            dest.mkdir(parents=True,exist_ok=True)
            write_json(out/"progress.json",dict(stage="inference",domain=domain,arm=arm))
            print("INFERENCE",domain,arm,flush=True)
            gate=overrides.get("gate",True)
            repair=overrides.get("repair",24)
            refine=overrides.get("refine",24)
            deduplicate=overrides.get("deduplicate",True)
            model.settings=replace(model.settings,generation=replace(g0,draws=3,
                repair_guidance=overrides.get("guidance","local"),
                **{k:v for k,v in overrides.items() if k in ("correct_context","rank_candidates","repair_moves","refinement_moves")}))
            model.decoder=replace(d0,**{k:v for k,v in overrides.items()
                if k in ("strategy","degree_weight","typed_odds","enforce_node_inventory","enforce_edge_inventory")})
            rows=[];summaries=[]
            for i,condition in enumerate(q):
                t=perf_counter()
                r=model.generate_samples(condition,n_samples=2,max_attempts=6,proposal_draws=3,batch_size=6,
                    seed=28401+query_offset+i,use_feasibility=gate,deduplicate=deduplicate,
                    feasibility_repair_budget=repair,conditioning_refinement_budget=refine,repair_workers=1)
                elapsed=perf_counter()-t
                # Independently measure exact distinct returns even with deduplication off.
                unique=[]
                for c in r.candidates:
                    if not any(nx.is_isomorphic(c.graph,g,node_match=lambda a,b:a["label"]==b["label"],
                                                edge_match=lambda a,b:a["label"]==b["label"]) for g in unique):
                        unique.append(c.graph)
                summaries.append(dict(query=i,elapsed=elapsed,distinct_returned=len(unique),**r.statistics))
                for draw,c in enumerate(r.candidates):
                    rows.append(dict(query=i,draw=draw,**support_measure(model,condition,c,graphs[i])))
                pd.DataFrame(summaries).to_csv(dest/"queries.csv",index=False)
                pd.DataFrame(rows).to_csv(dest/"draws.csv",index=False)
            write_json(dest/"complete.json",dict(domain=domain,arm=arm,queries=len(q),overrides=overrides,
                      repair=repair,refine=refine,seed=28401+query_offset,query_offset=query_offset))
            print("DONE",domain,arm,flush=True)
        del model


def _fixed_molecular():
    run=latest("molecular"); manifest=read_manifest(run)
    source=NodeField.load(run,device="cpu")
    train=saved_split(manifest,split="train",limit=1024)
    val=saved_split(manifest,split="validation",limit=32)
    test=heldout_references(manifest,limit=32,seed=28402)
    provenance=dict(manifest["dataset"],train_count=len(train),validation_count=len(val),heldout_count=len(test))
    corpus=Corpus(lambda:iter(train),lambda:iter(test),provenance,lambda:iter(val))
    a=deepcopy(source.domain_adapter)
    a.workers=4;a.feasibility_estimator=None;a.graph_condition_regressor=None
    return a,corpus,corpus,train,val,test,32,"sum",1.


def _fixed_artificial(*, mixed=True):
    source=NodeField.load(latest("artificial"),device="cpu").domain_adapter
    real=artificial_corpus("custom",split="condition-disjoint",seed=721,
        cycle_sizes=range(3,7),path_lengths=range(1,4),branching_factors=range(2,5),
        branch_lengths=range(1,4),num_cycles=(1,2),train_per_class=20,
        max_train_count=512,evaluation_target=32)
    pos=list(real.train());val=list(real.validation());test=list(real.heldout())
    positive=Corpus(lambda:iter(pos),lambda:iter(test),real.provenance,lambda:iter(val))
    mix=augmented_artificial_corpus(positive,degraded_to_pristine=3. if mixed else 0.,
        perturbations=("edge_swap","node_delete"),max_swap_distance=4,seed=758)
    # Materialize once; all arms use exactly the same graphs and order.
    train=list(mix.train())
    corpus=Corpus(lambda:iter(train),lambda:iter(test),mix.provenance,lambda:iter(val))
    provider=ArtificialParameterQualityCondition(5)
    fit_artificial_parameter_condition(provider,positive_corpus=positive,workers=4)
    a=GraphAdapter(condition_provider=provider,node_labels=source.node_labels,edge_labels=source.edge_labels,
        node_representation="abstract",node_transformer=deepcopy(source.node_transformer),
        node_scaling="minmax",feedback="direct",node_inventory="auto",edge_inventory="auto",
        feasibility_decompositions=source.feasibility_decompositions,feasibility_unlabeled=True,
        feasibility_cache_unlabeled=True,evaluator=artificial_measurements,workers=4)
    a.node_transformer.workers=4
    capacity=real.provenance["max_nodes"]
    return a,corpus,positive,train,val,test,capacity,"nonlinear",.25


TRAIN_ARMS = ("full","no_graph_loss","no_context_training","no_feasibility_learning",
              "no_pair_distance","regression_matched","preference_only","no_preference",
              "no_adaptation_no_preference","real_only_adaptation")


def training_study(out,deadline, *, device,seed=28403,domains=("molecular","artificial"), arms=TRAIN_ARMS):
    for domain in domains:
        if perf_counter()>deadline:return
        dest=out/"training"/domain/f"seed_{seed}"
        dest.mkdir(parents=True,exist_ok=True)
        if all((dest/arm/"complete.json").exists() for arm in arms):continue
        write_json(out/"progress.json",dict(stage="prepare_training",domain=domain,seed=seed))
        a,corpus,positive,train,val,test,capacity,mode,temp=(_fixed_molecular() if domain=="molecular" else _fixed_artificial(mixed=domain!="artificial_clean"))
        settings=TrainingSettings(head_steps=200,node_steps=320,seed=seed,graph_weight=.035,
            reverse_weight=0. if mode=="sum" else .005,patience=None,restore_best=False,
            validation_interval=160,learning_rate=.001)
        cfg=ExperimentConfig("ablation",capacity=capacity,embedding_dim=32,width=96,layers=3,heads=4,
            batch_size=64,representation_examples=min(len(train),512),reverse_steps=200,
            context_mode=mode,pair_distance_weight=.7,seed=seed,device=device,cache_encoded=True,
            training=settings,generation=GenerationSettings(draws=3,seed=seed))
        t=perf_counter()
        initial,batches=prepare_experiment(a,corpus,cfg,verbose=1)
        vb=prepare_validation_batches(a,corpus,cfg)
        initial.fit_feasibility(positive.train(),verbose=1)
        initial.save(dest/"initial.pkl")
        write_json(dest/"protocol.json",dict(config=asdict(cfg),dataset=corpus.provenance,
            preparation_seconds=perf_counter()-t,anchor_updates=320,flow_updates=240,
            adaptation_updates=100,preference_updates=30,draws=3,test_queries=len(test)))
        del initial
        fcfg=FeasibilityLearningSettings(weight=.2,warmup_steps=100,refresh_interval=110,
             conditions_per_refresh=12,draws=2,readout_steps=30,validation_conditions=8,workers=2)
        for arm in arms:
            if perf_counter()>deadline:return
            folder=dest/arm
            if (folder/"complete.json").exists():continue
            folder.mkdir(exist_ok=True)
            write_json(out/"progress.json",dict(stage="training",domain=domain,seed=seed,arm=arm))
            print("TRAIN",domain,seed,arm,flush=True)
            t=perf_counter()
            # Reuse exactly the full arm's stage checkpoints for downstream ablations.
            if arm in ("preference_only","no_adaptation_no_preference","real_only_adaptation","no_preference"):
                checkpoint="adapted" if arm=="no_preference" else "flow"
                m=NodeField.load(dest/"full"/f"{checkpoint}.pkl",device=device)
                inherited=json.loads((dest/"full"/"complete.json").read_text())
                times={k:v for k,v in inherited["times"].items() if k in ("head_anchor","flow") or (checkpoint=="adapted" and k=="adapt")}
            else:
                m=NodeField.load(dest/"initial.pkl",device=device)
                if arm=="no_pair_distance":m.head.pair_distance_weight=0.
                st=replace(settings,graph_weight=0. if arm=="no_graph_loss" else settings.graph_weight,
                    reverse_weight=0. if arm=="no_context_training" else settings.reverse_weight,
                    project_context=arm!="no_context_training",
                    feasibility_learning=None if arm=="no_feasibility_learning" else fcfg)
                m.settings=replace(m.settings,training=st)
                # The field sees matching supervision; keep training and validation budgets fixed.
                m.fit(batches,validation_batches=vb,verbose=0)
                times={"head_anchor":perf_counter()-t}
                t=perf_counter()
                if arm=="regression_matched":
                    m.settings=replace(m.settings,training=replace(st,head_steps=0,node_steps=240,feasibility_learning=None))
                    m.fit(batches,validation_batches=vb,verbose=0)
                else:
                    m.fit_flow(batches,node_steps=240,flow_steps=4,temperature=temp,anchor_noise=.5,validation_batches=vb)
                times["flow"]=perf_counter()-t
                if arm=="full":m.save(folder/"flow.pkl")
            t=perf_counter()
            if arm not in ("preference_only","no_adaptation_no_preference","no_preference"):
                m.fit_head_on_samples(batches,steps=100,generated_fraction=0. if arm=="real_only_adaptation" else .5,
                    max_examples=min(256,len(train)),sample_refresh_interval=50,validation_batches=vb,seed=seed)
                times["adapt"]=perf_counter()-t
            if arm=="full":m.save(folder/"adapted.pkl")
            t=perf_counter()
            if arm not in ("no_preference","no_adaptation_no_preference"):
                err=m.domain_adapter.condition_provider.error if domain.startswith("artificial") else None
                history=m.fit_decoder(batches,steps=0,preference_settings=DecoderPreferenceSettings(
                    steps=30,max_examples=96,validation_examples=min(24,len(val))),condition_error=err,validation_batches=vb,seed=seed)
                pd.DataFrame(history).to_csv(folder/"preferences.csv",index=False)
                times["preference"]=perf_counter()-t
            m.save(folder/"model.pkl")
            t=perf_counter();rows,div,_=evaluate_draws(m,test,draws=3,seed=28404)
            rows.to_csv(folder/"draws.csv",index=False);div.to_csv(folder/"diversity.csv",index=False)
            times["evaluation"]=perf_counter()-t
            write_json(folder/"complete.json",dict(domain=domain,seed=seed,arm=arm,times=times,queries=len(test),
                       training_seconds=sum(v for k,v in times.items() if k!="evaluation")))
            print("DONE TRAIN",domain,seed,arm,times,flush=True)
            del m
            if device=="mps":torch.mps.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--seconds",type=int,default=6200)
    p.add_argument("--device",default="mps");p.add_argument("--queries",type=int,default=8)
    p.add_argument("--phase",choices=("all","inference","training"),default="all")
    p.add_argument("--seed",type=int,default=28403)
    p.add_argument("--query-offset",type=int,default=0)
    p.add_argument("--inference-domains",nargs="+",choices=("molecular","artificial"),default=("molecular","artificial"))
    p.add_argument("--inference-arms",nargs="+",choices=tuple(name for name,_ in INFERENCE_ARMS))
    p.add_argument("--domains",nargs="+",choices=("molecular","artificial","artificial_clean"),default=("molecular","artificial","artificial_clean"))
    p.add_argument("--arms",nargs="+",choices=TRAIN_ARMS,default=TRAIN_ARMS)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    deadline=perf_counter()+args.seconds
    try:
        # Training first; infer with the remaining budget. The frozen checkpoints
        # are independent of the new small-data training experiment.
        if args.phase in ("all","training"):
            domains=tuple(d for d in args.domains if d!="artificial_clean")
            training_study(out,deadline,device=args.device,seed=args.seed,domains=domains,arms=args.arms)
            if "artificial_clean" in args.domains:
                training_study(out,deadline,device=args.device,seed=args.seed,domains=("artificial_clean",),arms=("full",))
        if args.phase in ("all","inference"):inference_study(out,deadline,device=args.device,queries=args.queries,query_offset=args.query_offset,domains=args.inference_domains,arms=args.inference_arms)
        write_json(out/"finished.json",dict(status="complete_or_deadline",phase=args.phase))
    except BaseException:
        write_json(out/"failed.json",dict(traceback=traceback.format_exc()))
        raise


if __name__=="__main__":main()
