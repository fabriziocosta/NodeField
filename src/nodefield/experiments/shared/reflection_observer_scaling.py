"""Does more real data fix the artificial reverse observer under search?

Hold the pretrained generator, decoder, encoder and latent context-correction
path fixed. Refit only the readout used to score actual decoded graphs, using
nested balanced samples of real graphs from the same 154 training classes.
Compare real-graph generalization on class-disjoint validation against actual
grammar error under the same frozen-generator training-only teacher sweep.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import hashlib
import numpy as np
import torch

from nodefield import NodeField, ExperimentalLearningSettings
from nodefield.context.context_reconstruction import ContextReconstruction
from nodefield.context.node_set_condition import NodeSetConditionEstimator
from nodefield.domains.artificial.corpus import training_graph
from nodefield.domains.artificial.grammar import ArtificialCondition
from nodefield.experiments.shared.reflection_teacher_sweep import (
    DEFAULT_MODEL, EXPECTED_SHA256, CLASS_COUNT, CLASS_SEED, TEACHER_SEED,
    DRAW_COUNT, BATCH_SIZE, training_conditions, exact_grammar_error, write_report,
)
from nodefield.training.experimental_learning import _backbone_digest
from nodefield.training.experimental_learning_teacher import _teacher_examples


def balanced_condition_pool(classes, count, rng):
    """Sample entire random permutations then a prefix, without new class leakage."""
    classes=np.asarray(classes,dtype=np.float32)
    if len(classes)==0 or count<1:
        raise ValueError("Need training classes and a positive count")
    chosen=[]
    while len(chosen)<count:
        chosen.extend(rng.permutation(len(classes)))
    return classes[np.asarray(chosen[:count],int)]


def encode_real_pool(domain, conditions, capacity, seed, *, chunk=256):
    rng=np.random.default_rng(seed)
    x=np.zeros((len(conditions),capacity,domain.node_dim),np.float32)
    mask=np.zeros((len(conditions),capacity),bool)
    for start in range(0,len(conditions),chunk):
        q=conditions[start:start+chunk]
        graphs=[training_graph(ArtificialCondition.from_vector(c),rng) for c in q]
        rows=domain.embeddings(graphs)
        for i,row in enumerate(rows,start):
            if len(row)>capacity:
                raise ValueError("Graph exceeds original model capacity")
            x[i,:len(row)],mask[i,:len(row)]=row,True
    return torch.from_numpy(x),torch.from_numpy(mask),torch.from_numpy(conditions.copy())


def fit_observer(config, data, count, *, device, seed, batch_size=64,
                 min_updates=1000, minimum_epochs=8):
    x,m,q=(v[:count].to(device) for v in data)
    torch.manual_seed(seed)
    estimator=NodeSetConditionEstimator(**config).to(device)
    estimator.fit_normalizers(x,m,q)
    optimizer=torch.optim.AdamW(estimator.parameters(),lr=1e-3)
    rng=np.random.default_rng(seed)
    steps=max(min_updates,math.ceil(count/batch_size)*minimum_epochs)
    start=time.perf_counter()
    for step in range(steps):
        ii=torch.as_tensor(rng.choice(count,min(batch_size,count),replace=False),device=device)
        loss=((estimator(x[ii],m[ii])-q[ii])/estimator.q_std).square().mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if (step+1)%500==0:
            print(f"Observer {count}: {step+1}/{steps}, normalized loss {float(loss.detach().cpu()):.6f}",flush=True)
    estimator.eval()
    return estimator.to("cpu"),steps,time.perf_counter()-start


@torch.no_grad()
def real_validation(estimator, data):
    estimator.eval();x,m,q=data
    predicted=torch.cat([estimator(x[i:i+128],m[i:i+128])
                         for i in range(0,len(q),128)])
    error=predicted-q
    return dict(requested=len(q),exact_rounded=int((predicted.round()==q).all(1).sum()),
                parameter_mae=error.abs().mean(0).tolist(),
                mean_mae=float(error.abs().mean()),rmse=float(error.square().mean().sqrt()))


def evaluate_in_search(model, observer, conditions, *, budget=96):
    """Replace scoring readout, not the original latent context inside propose."""
    context=ContextReconstruction(model.context.settings,observer)
    model.scorer=model.domain_adapter.scorer(context)
    cfg=ExperimentalLearningSettings(teacher_draws=DRAW_COUNT,teacher_workers=1,
        search_budget=budget,teacher_objective="scorer",teacher_relabel_nodes=True,
        batch_size=BATCH_SIZE,seed=TEACHER_SEED)
    before=_backbone_digest(model)
    start=time.perf_counter()
    examples=_teacher_examples(model,conditions,cfg,1,candidate_filter=None,
                              verifier=None,verbose=1)
    if before!=_backbone_digest(model):
        raise AssertionError("Readout diagnostic must not fit generator weights")
    rows=[]
    for r in examples:
        e0,e1=map(float,exact_grammar_error(r.condition,[r.initial,r.final])) if r.initial is not None else (None,None)
        rows.append(dict(q=r.condition.tolist(),error_before=e0,error_after=e1,
                         proxy_before=r.initial_score,proxy_after=r.final_score,
                         accepted=r.accepted,attempts=r.teacher_attempts,evals=r.teacher_graph_evaluations))
    valid=[r for r in rows if r["error_before"] is not None]
    def avg(k):return float(np.mean([r[k] for r in valid]))
    return dict(rows=rows,summary=dict(n=len(valid),grammar_before=avg("error_before"),
                   grammar_after=avg("error_after"),proxy_before=avg("proxy_before"),
                   proxy_after=avg("proxy_after"),improved=sum(r["error_after"]<r["error_before"] for r in valid),
                   worsened=sum(r["error_after"]>r["error_before"] for r in valid),
                   exact=sum(r["error_after"]==0 for r in valid),
                   attempts=sum(r["attempts"] for r in rows),evals=sum(r["evals"] for r in rows),
                   seconds=time.perf_counter()-start))


def run(checkpoint, output, *, sizes=(2048,10240,30720), device="mps", seed=263,
        budget=96, min_updates=1000, minimum_epochs=8):
    model=NodeField.load(checkpoint,device="cpu")
    model.backbone.eval();model.head.eval();model.context.eval()
    domain=model.domain_adapter
    provenance=model._loaded_provenance
    classes=np.asarray(provenance["train_classes"],np.float32)
    validation=np.asarray(provenance["validation_classes"],np.float32)
    assert not set(map(tuple,classes)) & set(map(tuple,validation))
    rng=np.random.default_rng(seed)
    q=balanced_condition_pool(classes,max(sizes),rng)
    q_val=balanced_condition_pool(validation,len(validation)*4,rng)
    teacher_q=training_conditions(model,count=CLASS_COUNT,seed=CLASS_SEED)
    tick=time.perf_counter()
    print("Encoding",len(q),"real graphs across",len(classes),"training classes",flush=True)
    data=encode_real_pool(domain,q,model.backbone.capacity,seed+1)
    valid_data=encode_real_pool(domain,q_val,model.backbone.capacity,seed+2)
    report=dict(checkpoint=Path(checkpoint).parent.name,checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                sizes=list(sizes),n_train_classes=len(classes),n_validation_classes=len(validation),
                seed=seed,budget=budget,steps_minimum=min_updates,minimum_epochs=minimum_epochs,
                encode_seconds=time.perf_counter()-tick,variants={})
    original=model.context.estimators[0]
    config=dict(original.config)
    report["variants"]["original"]=dict(real_validation=real_validation(original,valid_data),
        search=evaluate_in_search(model,original,teacher_q,budget=budget))
    write_report(output,report)
    for n in sizes:
        observer,steps,seconds=fit_observer(config,data,n,device=device,seed=seed+3,
                                           min_updates=min_updates,minimum_epochs=minimum_epochs)
        report["variants"][str(n)]=dict(steps=steps,seconds=seconds,
            real_validation=real_validation(observer,valid_data),
            search=evaluate_in_search(model,observer,teacher_q,budget=budget))
        print(n,report["variants"][str(n)]["real_validation"],report["variants"][str(n)]["search"]["summary"],flush=True)
        write_report(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sizes",type=int,nargs="+",default=[2048,10240,30720])
    p.add_argument("--device",default="mps")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--budget",type=int,default=96)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise ValueError("Use the recorded wide artificial checkpoint")
    run(args.checkpoint,args.output,sizes=tuple(args.sizes),device=args.device,budget=args.budget)


if __name__=="__main__":
    main()
