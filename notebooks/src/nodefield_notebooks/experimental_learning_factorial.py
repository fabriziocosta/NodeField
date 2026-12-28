"""Matched larger-budget study of experimental learning components.

Each seed/domain shares the same training, validation and test examples,
representation and initial weights. Two anchor branches differ only in
interleaved feasibility learning. Each receives identical flow and decoder
adaptation budgets, then branches into an unchanged decoder, additional
imitation with matched update count, or independently verified preferences.
Test results never select a checkpoint or a hyperparameter.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import json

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
from .component_ablation import write_json
from .error_sources import heldout_references
from .reconstruction_supervision import saved_split
from .flow_study import evaluate_draws
from .reporting import read_manifest


def dataset(domain, source, *, train_count, workers, test_count=64, validation_count=64):
    manifest = read_manifest(source)
    source_adapter = NodeField.load(source, device="cpu").domain_adapter
    if domain == "molecular":
        train = saved_split(manifest, split="train", limit=train_count)
        val = saved_split(manifest, split="validation", limit=validation_count)
        # Keep the original 64 references and append disjoint references from
        # the same scaffold-held-out partition for a larger evaluation.
        test = heldout_references(manifest, limit=min(64,test_count), seed=28733)
        if test_count > len(test):
            from .molecular_data import heldout_molecules
            pool = heldout_molecules(manifest["dataset"], pool_size=max(
                manifest["dataset"]["heldout_count"], 2*test_count))
            seen = {r.smiles for r in test}
            for j in np.random.default_rng(28735).permutation(len(pool)):
                candidate = pool[j]
                if candidate.smiles not in seen:
                    test.append(candidate); seen.add(candidate.smiles)
                if len(test) == test_count:
                    break
        if len(train) < train_count or len(test) < min(32,test_count) or len(val) < min(32,validation_count):
            raise ValueError("Insufficient molecular split size")
        provenance = dict(manifest["dataset"], train_count=len(train),
                          validation_count=len(val), heldout_count=len(test))
        corpus = Corpus(lambda: iter(train), lambda: iter(test), provenance, lambda: iter(val))
        adapter = deepcopy(source_adapter)
        adapter.workers = workers
        adapter.feasibility_estimator = None
        adapter.graph_condition_regressor = None
        return adapter, corpus, corpus, test, len(train), 32, "sum", 1.
    clean = artificial_corpus("custom", split="condition-disjoint", seed=721,
        cycle_sizes=range(3,7), path_lengths=range(1,5), branching_factors=range(2,6),
        branch_lengths=range(1,5), num_cycles=(1,2), train_per_class=max(20,train_count),
        max_train_count=train_count, evaluation_target=max(test_count,validation_count))
    pos, val, test = map(list, (clean.train(), clean.validation(), clean.heldout()))
    if len(pos) != train_count:
        raise ValueError("Artificial train count was not met")
    # Preserve every unseen parameter class even at the first rung.
    # Higher rungs repeat conditions, not assumptions of independence.
    positive = Corpus(lambda: iter(pos), lambda: iter(test), clean.provenance, lambda: iter(val))
    mixed = augmented_artificial_corpus(positive, degraded_to_pristine=3.,
        perturbations=("edge_swap","node_delete"), max_swap_distance=4, seed=758)
    train = list(mixed.train())
    corpus = Corpus(lambda: iter(train), lambda: iter(test), mixed.provenance, lambda: iter(val))
    provider = ArtificialParameterQualityCondition(5)
    fit_artificial_parameter_condition(provider, positive_corpus=positive, workers=workers)
    adapter = GraphAdapter(condition_provider=provider, node_labels=source_adapter.node_labels,
        edge_labels=source_adapter.edge_labels, node_representation="abstract",
        node_transformer=deepcopy(source_adapter.node_transformer), node_scaling="minmax",
        feedback="direct", node_inventory="auto", edge_inventory="auto",
        feasibility_decompositions=source_adapter.feasibility_decompositions,
        feasibility_unlabeled=True, feasibility_cache_unlabeled=True,
        evaluator=artificial_measurements, workers=workers)
    adapter.node_transformer.workers = workers
    return adapter, corpus, positive, test, len(pos), clean.provenance["max_nodes"], "nonlinear", .25


def evaluate(model, refs, out, *, draws, seed, training_times, stage):
    out.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    rows, diversity, dec = evaluate_draws(model, refs, draws=draws, seed=seed)
    rows.to_csv(out/"draws.csv", index=False)
    diversity.to_csv(out/"diversity.csv", index=False)
    write_json(out/"complete.json", dict(stage=stage, queries=len(refs), draws=draws,
        seed=seed, training_times=training_times, evaluation_seconds=perf_counter()-t, **dec))
    print("DONE", out, training_times, flush=True)


def run(out, *, domain, source, seed, train_count, workers, device, deadline,
        head_steps, anchor_steps, flow_updates, adaptation_steps, preference_steps, preference_examples,
        test_count=64, validation_count=64, representation_examples=1024,
        width=96, field_width=None, feasibility_arms=(0,1), reference_initial=None):
    out.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    def status(stage, **rest):
        write_json(out/"progress.json", dict(domain=domain, seed=seed, stage=stage,
            elapsed=perf_counter()-t, **rest))
        print(stage, rest, flush=True)
    status("prepare")
    adapter, corpus, positive, refs, positives, capacity, mode, temp = dataset(
        domain, source, train_count=train_count, workers=workers,
        test_count=test_count, validation_count=validation_count)
    settings=TrainingSettings(head_steps=head_steps, node_steps=anchor_steps, seed=seed,
        graph_weight=.035, reverse_weight=0. if mode=="sum" else .005,
        patience=None, restore_best=False, validation_interval=400, learning_rate=.001)
    cfg=ExperimentConfig("experimental-learning-factorial", capacity=capacity,
        embedding_dim=32, width=width, field_width=field_width, layers=3, heads=4, batch_size=64,
        representation_examples=representation_examples, reverse_steps=400, context_mode=mode,
        pair_distance_weight=.7, seed=seed, device=device, cache_encoded=True,
        training=settings, generation=GenerationSettings(draws=4, seed=seed))
    torch.manual_seed(seed)
    initial,batches=prepare_experiment(adapter,corpus,cfg,verbose=1)
    # Capacity pilots preserve the identical initialization of the module
    # not being widened, rather than changing it through RNG consumption.
    if reference_initial is not None:
        if domain != "molecular" or width == (field_width or width):
            raise ValueError("Reference initialization requires a single widened molecular module")
        ref=NodeField.load(reference_initial,device=device)
        if width == 96:
            initial.head.load_state_dict(ref.head.state_dict())
        elif field_width == 96:
            initial.backbone.load_state_dict(ref.backbone.state_dict())
        else:
            raise ValueError("One module must retain width 96")
        del ref
    vb=prepare_validation_batches(adapter,corpus,cfg)
    initial.fit_feasibility(positive.train(),verbose=1)
    initial.feasibility_estimator.set_min_support(3)
    initial.save(out/"initial.pkl")
    write_json(out/"protocol.json", dict(config=asdict(cfg),dataset=corpus.provenance,
        source=str(source), pristine=positives, minimum_support=3,
        preparation_seconds=perf_counter()-t, flow_updates=flow_updates,
        adaptation_steps=adaptation_steps, preference_steps=preference_steps,
        preference_examples=preference_examples, test_draws=4, test_queries=len(refs),
        seed=seed, fixed_updates=True, test_seed=28734,
        feasibility_arms=list(feasibility_arms), reference_initial=reference_initial))
    del initial
    if domain == "artificial":
        pd.DataFrame({"query": range(len(refs)),
            "group": [str(tuple(g.graph["training_condition"][:5])) for g in refs]
        }).to_csv(out/"query_groups.csv",index=False)
    fcfg=FeasibilityLearningSettings(weight=.2,warmup_steps=200,refresh_interval=200,
        conditions_per_refresh=48,draws=2,readout_steps=80,validation_conditions=32,workers=workers)
    for f in feasibility_arms:
        if perf_counter()>deadline: break
        branch=out/f"feasibility_{f}"
        branch.mkdir(exist_ok=True)
        m=NodeField.load(out/"initial.pkl",device=device)
        m.settings=replace(m.settings,training=replace(settings,feasibility_learning=fcfg if f else None))
        status("head_anchor", feasibility=f)
        torch.manual_seed(seed)
        start=perf_counter(); hist=m.fit(batches,validation_batches=vb,verbose=1)
        pd.DataFrame(hist).to_csv(branch/"anchor_history.csv",index=False)
        times={"head_anchor":perf_counter()-start}
        # Check before the flow can obscure anchor-stage effects, using the same fixed small cohort.
        m.save(branch/"anchor.pkl")
        evaluate(m,refs[:32],branch/"anchor",draws=2,seed=28734,training_times=times,stage="anchor")
        if perf_counter()>deadline: break
        status("flow",feasibility=f)
        start=perf_counter()
        m.fit_flow(batches,node_steps=flow_updates,flow_steps=4,temperature=temp,
                   anchor_noise=.5,validation_batches=vb,verbose=1)
        times["flow"]=perf_counter()-start
        status("adapt",feasibility=f)
        start=perf_counter()
        m.fit_head_on_samples(batches,steps=adaptation_steps,generated_fraction=.5,
            max_examples=1024,sample_refresh_interval=100,validation_batches=vb,seed=seed,verbose=1)
        times["adapt"]=perf_counter()-start
        m.save(branch/"adapted.pkl")
        status("evaluate_baseline",feasibility=f)
        evaluate(m,refs,branch/"no_preference",draws=4,seed=28734,training_times=times,stage="adapted")
        del m
        if perf_counter()>deadline: break
        status("preferences",feasibility=f)
        m=NodeField.load(branch/"adapted.pkl",device=device)
        start=perf_counter()
        err=m.domain_adapter.condition_provider.error if domain=="artificial" else None
        hist=m.fit_decoder(batches,steps=0,preference_settings=DecoderPreferenceSettings(
            steps=preference_steps,max_examples=preference_examples,validation_examples=48),
            condition_error=err,validation_batches=vb,seed=seed,verbose=1)
        pref_times=dict(times,preference=perf_counter()-start)
        p=branch/"preference";p.mkdir(exist_ok=True)
        pd.DataFrame(hist).to_csv(p/"training_history.csv",index=False)
        m.save(p/"model.pkl")
        status("evaluate_preferences",feasibility=f)
        evaluate(m,refs,p,draws=4,seed=28734,training_times=pref_times,stage="preference")
        del m
        if perf_counter()>deadline: break
        status("matched_imitation",feasibility=f)
        m=NodeField.load(branch/"adapted.pkl",device=device)
        start=perf_counter()
        m.fit_head_on_samples(batches,steps=preference_steps,generated_fraction=.5,
            max_examples=preference_examples,validation_batches=vb,seed=seed,verbose=1)
        imitation_times=dict(times,extra_imitation=perf_counter()-start)
        p=branch/"matched_imitation";p.mkdir(exist_ok=True)
        m.save(p/"model.pkl")
        evaluate(m,refs,p,draws=4,seed=28734,training_times=imitation_times,stage="matched_imitation")
        del m
        if device=="mps": torch.mps.empty_cache()
    completed=all((out/f"feasibility_{f}"/p/"complete.json").exists()
                  for f in feasibility_arms for p in ("no_preference","preference","matched_imitation"))
    write_json(out/"finished.json",dict(status="complete" if completed else "deadline",elapsed=perf_counter()-t))
    return completed,perf_counter()-t


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True);p.add_argument("--source",required=True)
    p.add_argument("--domain",choices=("molecular","artificial"),required=True)
    p.add_argument("--train-count",type=int,required=True);p.add_argument("--seed",type=int,default=28701)
    p.add_argument("--seconds",type=int,default=6400);p.add_argument("--device",default="cpu")
    p.add_argument("--workers",type=int,default=3);p.add_argument("--threads",type=int,default=3)
    p.add_argument("--head-steps",type=int,default=600);p.add_argument("--anchor-steps",type=int,default=1600)
    p.add_argument("--flow-updates",type=int,default=1200);p.add_argument("--adaptation-steps",type=int,default=300)
    p.add_argument("--preference-steps",type=int,default=200);p.add_argument("--preference-examples",type=int,default=384)
    p.add_argument("--test-count",type=int,default=64);p.add_argument("--validation-count",type=int,default=64)
    p.add_argument("--representation-examples",type=int,default=1024)
    p.add_argument("--width",type=int,default=96)
    p.add_argument("--field-width",type=int)
    p.add_argument("--feasibility-arms",type=int,nargs="+",choices=(0,1),default=(0,1))
    p.add_argument("--reference-initial",help="Copy the unchanged module from a width-96 initial checkpoint")
    p.add_argument("--replicate-if-time",action="store_true")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    deadline=perf_counter()+a.seconds
    kwargs=vars(a).copy()
    for k in ("output","seconds","seed","threads","replicate_if_time"): kwargs.pop(k)
    kwargs["source"]=Path(kwargs["source"])
    root=Path(a.output)
    complete,elapsed=run(root/f"seed_{a.seed}",seed=a.seed,deadline=deadline,**kwargs)
    if complete and a.replicate_if_time and deadline-perf_counter()>1.15*elapsed:
        run(root/f"seed_{a.seed+10}",seed=a.seed+10,deadline=deadline,**kwargs)
    write_json(root/"finished.json",dict(status="complete" if complete else "deadline"))

if __name__=="__main__":
    main()
