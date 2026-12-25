"""Matched molecular node representation comparison with fixed raw NSPPK intent.

Compare exact additive NSPPK, the same node representation with a learned
reverse context, and a labeled AbstractGraph node transform with that same
learned context. Counts, conditions, training examples, graph architecture,
decoder, inference budget, and feasibility support are held fixed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from nodefield import NodeField
from nodefield.domains.molecular.study import MolecularStudy, molecular_corpus
from nodefield.experiments.runner import (
    ExperimentConfig, prepare_experiment, prepare_validation_batches,
)
from nodefield.experiments.shared.reflection_study_evaluation import (
    evaluate_stages, summarize, paired_comparison,
)
from nodefield.pipeline import GenerationSettings, TrainingSettings
from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer


def labeled_transformer(workers=4):
    return labeled_abstract_node_transformer(workers=workers)


def write_report(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
    tmp.replace(path)


def run(csv, output, *, train_count=4096, validation_count=128, test_count=100,
        min_size=10,max_size=18,seed=1082, split_seed=914, device="mps",workers=4,
        head_steps=1000,node_steps=2400,reverse_steps=1000,draws=4):
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    corpus=molecular_corpus(csv,train_count=train_count,heldout_count=test_count,
             validation_count=validation_count,validation_fraction=.15,
             min_size=min_size,max_size=max_size,seed=split_seed,streaming=False)
    train=list(corpus.train());val=list(corpus.validation());test=list(corpus.heldout())
    provenance=dict(corpus.provenance)
    # Every variant receives exactly the same source graphs; the common
    # support estimator is fitted on the original training graphs only.
    references=SimpleNamespace(domain="molecular",validation_examples=val,test_examples=test,
                               training_identities={c.smiles for c in train})
    seeds=(seed+51,seed+52)
    report=dict(provenance=provenance,settings=dict(train_count=len(train),
         validation_count=len(val),test_count=len(test),seed=seed,split_seed=split_seed,
         head_steps=head_steps,node_steps=node_steps,reverse_steps=reverse_steps,draws=draws,
         test_seeds=seeds,workers=workers,device=device),arms={},evaluations={})
    support=None
    for name,mode,custom in (("nsppk_sum","sum",False),
                             ("nsppk_learned","nonlinear",False),
                             ("abstract_learned","nonlinear",True)):
        domain=MolecularStudy(workers=workers,node_transformer=labeled_transformer(workers) if custom else None)
        cfg=ExperimentConfig("molecular_representation_"+name,capacity=max_size,
          embedding_dim=32,width=128,layers=3,heads=4,batch_size=64,
          representation_examples=min(2048,len(train)),reverse_steps=reverse_steps,
          context_mode=mode,seed=seed,device=device,cache_encoded=True,
          training=TrainingSettings(head_steps=head_steps,node_steps=node_steps,
                     learning_rate=1e-3,graph_weight=.035,reverse_weight=.005 if mode!="sum" else 0.,
                     seed=seed,patience=8,validation_interval=max(32,len(train)//64),restore_best=True),
          generation=GenerationSettings(draws=draws,latent_noise=.015,seed=seed,use_feasibility=False))
        print("Preparing",name,flush=True);tick=time.perf_counter()
        model,batches=prepare_experiment(domain,corpus,cfg)
        vbatch=prepare_validation_batches(domain,corpus,cfg)
        prep=time.perf_counter()-tick
        if support is None:
            print("Fit common Boolean feasibility",flush=True)
            support=domain.fit_feasibility(train,batch_size=2048,verbose=0)
        else:
            domain.feasibility_estimator=support
        print("Training",name,flush=True);tick=time.perf_counter()
        hist=model.fit(batches,validation_batches=vbatch,verbose=1)
        duration=time.perf_counter()-tick
        model.to("cpu")
        # Keep explicit model snapshots, not latest pointers.
        model_path=model.save(output/f"{name}.pkl")
        report["arms"][name]=dict(config=asdict(cfg),prepare_seconds=prep,train_seconds=duration,
           history=hist,checkpoint_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest())
        references.validation_conditions=domain.conditions(val)
        references.test_conditions=domain.conditions(test)
        if name=="nsppk_sum":
            heldout_conditions=references.test_conditions.copy()
        elif not np.array_equal(heldout_conditions,references.test_conditions):
            raise AssertionError("Representation changed the raw conditioning vectors")
        # Fixed test policy, no model selection on heldout.
        report["evaluations"][name]=[]
        for s in seeds:
            report["evaluations"][name].append(evaluate_stages(model,references,panel="test",
               seed=s,draws=draws,use_feasibility=True,workers=workers))
        write_report(output/"report.json.gz",report)
        print(summarize(report["evaluations"],"molecular").to_string(index=False),flush=True)
    for reference in ("nsppk_sum","nsppk_learned"):
        print(paired_comparison(report["evaluations"],"molecular",
               score_arm="abstract_learned",reference_arm=reference).to_string(index=False),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-count",type=int,default=4096);p.add_argument("--validation-count",type=int,default=128)
    p.add_argument("--test-count",type=int,default=100);p.add_argument("--min-size",type=int,default=10)
    p.add_argument("--max-size",type=int,default=18);p.add_argument("--seed",type=int,default=1082)
    p.add_argument("--split-seed",type=int,default=914);p.add_argument("--device",default="mps")
    p.add_argument("--workers",type=int,default=4);p.add_argument("--head-steps",type=int,default=1000)
    p.add_argument("--node-steps",type=int,default=2400);p.add_argument("--reverse-steps",type=int,default=1000)
    p.add_argument("--draws",type=int,default=4)
    args=p.parse_args();torch.set_num_threads(4)
    run(**vars(args))

if __name__=="__main__":
    main()
