"""An opaque-conditioning proof: infer a sum law and counts from paired data.

An external process computes q as summed projected AbstractGraph node rows.
The four artificial grammar controls are deleted from the graph records
before fitting. NodeField sees only the paired q and graphs, a separate
node transformer (fitted independently), a learned request planner and a
learned linear set-to-context estimator. The external function is available
only to the evaluator. No analytic sum constraint or count coordinate is
supplied to NodeField.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import time
import numpy as np
import networkx as nx
import torch
from scipy.sparse import vstack
from sklearn.decomposition import TruncatedSVD

from nodefield.domains.artificial.study import ArtificialStudy
from nodefield.experiments.artificial.reflection_abstract_node_model import corpus_from_manifest
from nodefield.experiments.runner import Corpus,ExperimentConfig,prepare_experiment,prepare_validation_batches
from nodefield.pipeline import TrainingSettings,GenerationSettings
from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder


def opaque_condition(graph):
    return graph.graph["opaque_condition"]


def run(manifest_path,output,*,train_count=1536,seed=309,device="mps"):
    original=corpus_from_manifest(json.loads(Path(manifest_path).read_text()),train_count,seed)
    train,val,test=list(original.train()),list(original.validation()),list(original.heldout())
    external=AbstractStructureNodeEncoder()
    rows=external.transform(train)
    projection=TruncatedSVD(n_components=24,random_state=seed+4).fit(vstack(rows))
    def external_conditions(graphs):
        return np.stack([projection.transform(r).sum(0) for r in external.transform(graphs)]).astype(np.float32)
    for examples in (train,val,test):
        q=external_conditions(examples)
        for g,condition in zip(examples,q):
            g.graph.clear()
            g.graph["opaque_condition"]=condition
    corpus=Corpus(partial(iter,train),partial(iter,test),
                  dict(original.provenance,conditioning="opaque external 24-vector"),
                  partial(iter,val))
    config=ExperimentConfig("opaque_abstract_nodes",capacity=31,embedding_dim=24,
        width=96,layers=2,heads=4,batch_size=64, representation_examples=train_count,
        context_mode="linear",seed=seed,device=device,cache_encoded=True,
        training=TrainingSettings(head_steps=400,node_steps=1000,learning_rate=1e-3,
                                  graph_weight=.035,reverse_weight=.005,seed=seed),
        generation=GenerationSettings(draws=4,latent_noise=.015,seed=seed))
    study=ArtificialStudy(node_transformer=AbstractStructureNodeEncoder(),
                          learned_planner=True,condition_getter=opaque_condition)
    tick=time.perf_counter()
    model,replay=prepare_experiment(study,corpus,config)
    prep=time.perf_counter()-tick
    batches=prepare_validation_batches(study,corpus,config)
    tick=time.perf_counter()
    model.fit(replay,validation_batches=batches,verbose=1)
    duration=time.perf_counter()-tick
    model.to("cpu")
    q=study.conditions(test)
    plan=model.planner(q)
    actual_n=np.array([len(g) for g in test])
    actual_e=np.array([g.number_of_edges() for g in test])
    x=study.embeddings(test)
    width=max(map(len,x));padded=np.zeros((len(x),width,study.node_dim),np.float32)
    mask=np.zeros((len(x),width),bool)
    for i,r in enumerate(x):padded[i,:len(r)]=r; mask[i,:len(r)]=True
    with torch.no_grad():
        predicted=model.context.predict(torch.from_numpy(padded),torch.from_numpy(mask)).numpy()
    reverse_error=np.linalg.norm(predicted-q,axis=1)/np.maximum(np.linalg.norm(q,axis=1),1e-12)
    rows_out=[]
    for draws in (1,4):
        from dataclasses import replace
        model.settings=replace(model.settings,generation=replace(model.settings.generation,draws=draws))
        candidates=model.generate(q,seed=seed+7)
        for i,c in enumerate(candidates):
            if c is None:
                rows_out.append(dict(query=i,draws=draws,valid=False));continue
            actual=external_conditions([c.graph])[0]
            rows_out.append(dict(query=i,draws=draws,valid=True,
                 relative_l2=float(np.linalg.norm(actual-q[i])/max(np.linalg.norm(q[i]),1e-12)),
                 exact_unlabeled=nx.is_isomorphic(c.graph,test[i]),
                 n=len(c.graph),e=c.graph.number_of_edges()))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model.save(output/"model.pkl")
    report=dict(train_count=len(train),validation_count=len(val),heldout_count=len(test),
         node_dim=study.node_dim,condition_dim=q.shape[1],context_mode=model.context.mode,
         learned_planner_exact_counts=int(((plan.node_counts==actual_n)&(plan.edge_counts==actual_e)).sum()),
         mean_real_reverse_relative_error=float(reverse_error.mean()),
         max_real_reverse_relative_error=float(reverse_error.max()),
         prepare_seconds=prep,train_seconds=duration,rows=rows_out)
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print({k:v for k,v in report.items() if k!="rows"},flush=True)
    for draws in (1,4):
        rows=[r for r in rows_out if r["draws"]==draws and r["valid"]]
        print(draws,len(rows),"/",len(test),"L2",np.mean([r["relative_l2"] for r in rows]) if rows else None,
              "exact topology",sum(r["exact_unlabeled"] for r in rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-count",type=int,default=1536)
    p.add_argument("--device",default="mps")
    a=p.parse_args();torch.set_num_threads(3)
    run(a.manifest,a.output,train_count=a.train_count,device=a.device)


if __name__=="__main__":
    main()
