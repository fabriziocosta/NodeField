"""Matched experimental retraining with AbstractGraph rather than NodeNSPPK nodes.

The original four-dimensional q, conditional joint Transformer, typed graph
head, nonlinear reverse map, training loss, decoder and splits are unchanged.
Only the fitted node feature transform changes. The structural-only transform
deliberately drops semantic labels; assess exact unlabeled topology and the
original labeled grammar separately. This is exploratory, after the earlier
held-out experiment, not a fresh confirmatory test.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from functools import partial
from itertools import islice
import json
import time
import numpy as np
import networkx as nx
import torch

from nodefield.domains.artificial.study import ArtificialStudy,_examples
from nodefield.domains.artificial.grammar import ArtificialCondition,ArtificialGrammar
from nodefield.domains.artificial.corpus import training_graph
from nodefield.experiments.runner import (
    Corpus,ExperimentConfig,prepare_experiment,prepare_validation_batches,
)
from nodefield.pipeline import TrainingSettings,GenerationSettings
from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder


class AbstractStructureStudy(ArtificialStudy):
    """Thin compatibility adapter for the recorded comparison."""
    def __init__(self):
        super().__init__(node_transformer=AbstractStructureNodeEncoder())


def corpus_from_manifest(manifest,count,seed):
    data=manifest["dataset"]
    classes=lambda key:[ArtificialCondition.from_vector(q) for q in data[key]]
    train,val,test=(classes(k) for k in ("train_classes","validation_classes","heldout_classes"))
    width=len(data["train_classes"][0])
    def train_factory():
        return islice(_examples(train,(count+len(train)-1)//len(train),seed,width),count)
    return Corpus(train_factory,partial(_examples,test,1,seed+2,width),
                  dict(data,train_count=count,validation_count=len(val)*2,heldout_count=len(test)),
                  partial(_examples,val,2,seed+1,width))


def evaluate(model,corpus,*,seed=331,draws=4):
    refs=list(corpus.heldout());q=model.domain_adapter.conditions(refs)
    old=model.settings
    rows=[]
    for mode,n in (("initial",1),("final",draws)):
        model.settings=replace(old,generation=replace(old.generation,draws=n))
        start=time.perf_counter()
        generated=model.generate(q,seed=seed)
        elapsed=time.perf_counter()-start
        for reference,condition,candidate in zip(refs,q,generated):
            g=None if candidate is None else candidate.graph
            error=ArtificialGrammar(ArtificialCondition.from_vector(condition)).error(g)
            rows.append(dict(q=condition.tolist(),stage=mode,decoded=g is not None,
                             topology_exact=bool(g is not None and nx.is_isomorphic(g,reference)),
                             grammar_exact=error.valid,grammar_error=error.total,
                             graph=None if g is None else dict(nodes=[[int(u),dict(d)] for u,d in g.nodes(data=True)],
                                                    edges=[[int(u),int(v),dict(d)] for u,v,d in g.edges(data=True)]),
                             panel_seconds=elapsed))
    model.settings=old
    return rows


def run(manifest_path,output,*,train_count=3072,seed=291,device="mps",
        head_steps=800,node_steps=2000):
    manifest=json.loads(Path(manifest_path).read_text())
    corpus=corpus_from_manifest(manifest,train_count,seed)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    base=ExperimentConfig("abstract_nodes_pair",capacity=manifest["config"]["capacity"],
        embedding_dim=32,width=128,layers=3,heads=4,batch_size=64,
        representation_examples=min(2048,train_count),reverse_steps=1000,
        context_mode="nonlinear",seed=seed,device=device,cache_encoded=True,
        training=TrainingSettings(head_steps=head_steps,node_steps=node_steps,learning_rate=1e-3,
                                   graph_weight=.035,reverse_weight=.005,seed=seed,
                                   patience=8,validation_interval=200,restore_best=True),
        generation=GenerationSettings(draws=4,latent_noise=.015,seed=seed))
    from dataclasses import asdict
    report=dict(config=asdict(base),provenance=corpus.provenance,arms={})
    for name,domain in (("nsppk",ArtificialStudy()),("abstract_structure",AbstractStructureStudy())):
        print("Preparing",name,flush=True)
        tick=time.perf_counter()
        model,replay=prepare_experiment(domain,corpus,base)
        val=prepare_validation_batches(domain,corpus,base)
        prep=time.perf_counter()-tick
        print("Fitting",name,flush=True);tick=time.perf_counter()
        history=model.fit(replay,validation_batches=val,verbose=1)
        train=time.perf_counter()-tick
        model.to("cpu")
        if hasattr(domain.kernel,"clear_cache"):domain.kernel.clear_cache()
        model.save(output/f"{name}.pkl")
        result=evaluate(model,corpus)
        report["arms"][name]=dict(prepare_seconds=prep,train_seconds=train,
                                      history=history,rows=result)
        (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        for stage in ("initial","final"):
            rows=[r for r in result if r["stage"]==stage]
            print(name,stage,"topology",sum(r["topology_exact"] for r in rows),"/",len(rows),
                  "grammar",sum(r["grammar_exact"] for r in rows),"/",len(rows),
                  "error",np.mean([r["grammar_error"] for r in rows]),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-count",type=int,default=3072)
    p.add_argument("--device",default="mps")
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--head-steps",type=int,default=800)
    p.add_argument("--node-steps",type=int,default=2000)
    a=p.parse_args();torch.set_num_threads(a.threads)
    run(a.manifest,a.output,train_count=a.train_count,device=a.device,
        head_steps=a.head_steps,node_steps=a.node_steps)


if __name__=="__main__":
    main()
