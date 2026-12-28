"""Small-data test of real-only vs component-augmented molecular training."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch

from nodefield import NodeField, GraphAugmentationSettings, augment_graphs, TrainingSettings, GenerationSettings
from nodefield.graph_adapter import identity_graph, NSPPKCondition
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches, _batch
from nodefield.domains.molecular.study import molecular_graph
from nodefield.domains.molecular.adapter import molecule_from_graph
from nodefield.utils.graph_hashing import topology_hash
from .reconstruction_supervision import saved_split
from .error_sources import heldout_references
from .flow_study import evaluate_draws
from .reporting import read_manifest
from .component_ablation import write_json


def component_decomposition():
    """The existing AbstractGraph molecular generative example's decomposition."""
    from abstractgraph.operators import add, compose, cycle, intersection_edges, name, tree
    return compose(intersection_edges(),add(compose(name("cycle"),cycle()),compose(name("tree"),tree())))


class TrainingScaffoldGate:
    """The original split rule, applied without consulting held-out examples."""

    def __init__(self, provenance):
        self.seed=provenance["seed"]
        self.validation_fraction=provenance["validation_fraction"]
        self.unmeasurable=0
        self.heldout_partition=0
        self.validation_partition=0

    def __call__(self, graph):
        from rdkit import rdBase
        from rdkit.Chem.Scaffolds import MurckoScaffold
        # This is ONLY split assignment, not a chemistry repair rule. If an
        # independent scaffold cannot be measured, disjointness is unproven.
        mol=molecule_from_graph(graph)
        if mol is None:
            self.unmeasurable+=1
            return False
        try:
            with rdBase.BlockLogs():
                scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except RuntimeError:
            self.unmeasurable+=1
            return False
        if not scaffold:
            scaffold=topology_hash(graph)
        key=hashlib.blake2b(f"{self.seed}:{scaffold}".encode(),digest_size=8).digest()
        if int.from_bytes(key,"little")%5==0:
            self.heldout_partition+=1
            return False
        val_key=hashlib.blake2b(f"{self.seed}:validation:{scaffold}".encode(),digest_size=8).digest()
        if int.from_bytes(val_key,"little")/2**64<self.validation_fraction:
            self.validation_partition+=1
            return False
        return True


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    t=perf_counter()
    def status(stage,**kwargs):
        write_json(out/"progress.json",dict(stage=stage,elapsed=perf_counter()-t,**kwargs))
        print(stage,kwargs,flush=True)
    status("prepare")
    manifest=read_manifest(Path(args.source));provenance=manifest["dataset"]
    train=list(map(molecular_graph,saved_split(manifest,split="train",limit=args.real_count)))
    val=list(map(molecular_graph,saved_split(manifest,split="validation",limit=args.validation_count)))
    test=list(map(molecular_graph,heldout_references(manifest,limit=args.test_count,seed=28733)))
    if len(train)!=args.real_count:raise ValueError("Not enough original training graphs")
    source=NodeField.load(args.source,device="cpu")
    adapter=deepcopy(source.domain_adapter);del source
    adapter.to_graph=identity_graph
    adapter.condition_provider=NSPPKCondition()
    adapter.feasibility_estimator=None
    adapter.graph_condition_regressor=None
    adapter.workers=args.workers
    corpus=Corpus(lambda:iter(train),lambda:iter(test),
                  dict(provenance,train_count=len(train),validation_count=len(val),heldout_count=len(test)),lambda:iter(val))
    settings=TrainingSettings(head_steps=args.head_steps,node_steps=args.anchor_steps,seed=args.seed,
        graph_weight=.035,reverse_weight=0.,patience=None,restore_best=False,validation_interval=200,learning_rate=.001)
    cfg=ExperimentConfig("component-augmentation-study",capacity=32,embedding_dim=32,width=96,layers=3,
        heads=4,batch_size=64,representation_examples=len(train),reverse_steps=400,context_mode="sum",
        pair_distance_weight=.7,seed=args.seed,device="cpu",cache_encoded=True,training=settings,
        generation=GenerationSettings(draws=4,seed=args.seed))
    torch.manual_seed(args.seed)
    initial,_=prepare_experiment(adapter,corpus,cfg,verbose=1)
    vb=prepare_validation_batches(adapter,corpus,cfg)
    initial.fit_feasibility(train,verbose=1)
    support=initial.feasibility_estimator
    support.set_min_support(args.min_support)
    initial.save(out/"initial.pkl")
    status("augment")
    gate=TrainingScaffoldGate(provenance)
    aug=augment_graphs(train,decomposition_function=component_decomposition(),
        condition_provider=adapter.condition_provider,feasibility_estimator=support,
        settings=GraphAugmentationSettings(
            augmentation_factor=args.augmentation_factor,max_total_attempts=args.max_attempts,
            max_attempts_per_candidate=8,batch_size=64,
            min_nodes=provenance["min_size"],max_nodes=provenance["max_size"],
            workers=args.workers,seed=args.seed),partition_accepts=gate,verbose=1)
    stats={k:v for k,v in vars(aug).items() if k not in {"graphs","conditions"}}
    stats.update(accepted=aug.accepted,achieved_factor=aug.achieved_factor,
                 min_support=args.min_support,split_rejections=vars(gate),
                 elapsed=perf_counter()-t)
    write_json(out/"augmentation.json",stats)
    print("AUGMENTATION",stats,flush=True)
    from joblib import dump
    dump(aug.graphs,out/"augmented_graphs.joblib",compress=3)
    np.save(out/"observed_conditions.npy",aug.conditions)
    write_json(out/"protocol.json",dict(args=vars(args),config=asdict(cfg),provenance=corpus.provenance,
               shared_real_representation=True,shared_initialization=True,minimum_support=args.min_support))
    if aug.accepted < max(16,len(train)//8):
        write_json(out/"finished.json",dict(status="insufficient_augmentation",elapsed=perf_counter()-t))
        return
    if args.generate_only:
        write_json(out/"finished.json",dict(status="generated_only",elapsed=perf_counter()-t))
        return
    # Match the total number of examples in each epoch, including repeats
    # of the original graphs. Keep all genuine training examples in both.
    rng=np.random.default_rng(args.seed)
    duplicates=[train[i%len(train)] for i in range(aug.accepted)]
    order=rng.permutation(len(train)+aug.accepted)
    alternatives={"repeated_real":train+duplicates,"augmented":train+aug.graphs}
    del initial
    for name,examples in alternatives.items():
        status("train",arm=name)
        m=NodeField.load(out/"initial.pkl",device="cpu")
        rows=[examples[i] for i in order]
        batches=[_batch(m.domain_adapter,rows[i:i+cfg.batch_size],cfg) for i in range(0,len(rows),cfg.batch_size)]
        factory=lambda:iter(batches)
        start=perf_counter();torch.manual_seed(args.seed)
        hist=m.fit(factory,validation_batches=vb,verbose=1)
        arm=out/name;arm.mkdir(exist_ok=True)
        pd.DataFrame(hist).to_csv(arm/"anchor_history.csv",index=False)
        m.fit_flow(factory,node_steps=args.flow_updates,flow_steps=4,temperature=1.,anchor_noise=.5,
                   validation_batches=vb,verbose=1)
        m.fit_head_on_samples(factory,steps=args.adaptation_steps,generated_fraction=.5,
            max_examples=512,sample_refresh_interval=100,validation_batches=vb,seed=args.seed,verbose=1)
        seconds=perf_counter()-start
        m.save(arm/"model.pkl")
        status("evaluate",arm=name)
        for split,refs in (("validation",val),("test",test)):
            draws,div,dec=evaluate_draws(m,refs,draws=4,seed=28734)
            draws.to_csv(arm/f"{split}_draws.csv",index=False);div.to_csv(arm/f"{split}_diversity.csv",index=False)
        write_json(arm/"complete.json",dict(training_seconds=seconds,graphs=len(rows)))
    write_json(out/"finished.json",dict(status="complete",elapsed=perf_counter()-t))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True);p.add_argument("--source",required=True)
    p.add_argument("--real-count",type=int,default=128);p.add_argument("--augmentation-factor",type=float,default=10)
    p.add_argument("--max-attempts",type=int,default=4096);p.add_argument("--min-support",type=int,default=3)
    p.add_argument("--validation-count",type=int,default=64);p.add_argument("--test-count",type=int,default=64)
    p.add_argument("--head-steps",type=int,default=400);p.add_argument("--anchor-steps",type=int,default=800)
    p.add_argument("--flow-updates",type=int,default=600);p.add_argument("--adaptation-steps",type=int,default=200)
    p.add_argument("--seed",type=int,default=28671);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--workers",type=int,default=1);p.add_argument("--generate-only",action="store_true")
    args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);run(args)
if __name__=="__main__":main()
