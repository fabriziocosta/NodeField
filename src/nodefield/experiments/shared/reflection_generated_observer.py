"""Learn a conditional error observer from actual imperfect generated graphs.

This is a separate diagnostic from real-only reverse-context scaling.
An explicit structural evaluator supplies training labels *only*. A generic
permutation-invariant regressor estimates that error from the requested q
and fitted node embeddings of actual graphs. Teacher search never calls the
structural evaluator. Exclude the 48 teacher-sweep classes from this critic's
training pool, as well as generator validation/test classes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import hashlib
import numpy as np
import torch
from scipy.stats import spearmanr

from nodefield import NodeField, ExperimentalLearningSettings, OptimizationSettings
from nodefield.domains.artificial.corpus import training_graph
from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar
from nodefield.experiments.shared.reflection_teacher_sweep import (
    DEFAULT_MODEL, EXPECTED_SHA256, CLASS_COUNT, CLASS_SEED, TEACHER_SEED,
    DRAW_COUNT, BATCH_SIZE, training_conditions, exact_grammar_error, write_report,
)
from nodefield.experiments.shared.reflection_observer_scaling import (
    balanced_condition_pool, fit_observer,
)
from nodefield.training.experimental_learning_teacher import _teacher_examples
from nodefield.training.experimental_learning import _backbone_digest


def critic_tensors(domain, graphs, conditions, capacity=None):
    rows=domain.embeddings(graphs)
    width=max(len(x) for x in rows) if capacity is None else capacity
    q=np.asarray(conditions,dtype=np.float32)
    scale=np.asarray(domain.q_scale,dtype=np.float32)
    x=np.zeros((len(rows),width,domain.node_dim+q.shape[1]),np.float32)
    mask=np.zeros((len(rows),width),bool)
    for i,r in enumerate(rows):
        x[i,:len(r),:domain.node_dim]=r
        x[i,:len(r),domain.node_dim:]=q[i]/scale
        mask[i,:len(r)]=True
    return torch.from_numpy(x),torch.from_numpy(mask)


def mutate_generic(model, graph, rng, steps):
    for _ in range(steps):
        n=len(graph)
        cfg=OptimizationSettings(strategy="local",screen_factor=1,
             variable_nodes=True,variable_edges=False,min_nodes=n,max_nodes=n)
        space=model.domain_adapter.optimization_space(model,[graph],cfg)
        hood=space.neighborhood(graph,rng)
        for _ in range(20):
            state=hood.next_state()
            if state is None:break
            result=space.accept_local(hood,state)
            if result is not None:
                graph=result[1]
                break
    return graph


def generated_corpus(model,classes,count,seed,*,batch_size=64):
    rng=np.random.default_rng(seed)
    q=balanced_condition_pool(classes,count,rng)
    graphs=[];conditions=[];errors=[];sources=[]
    start=time.perf_counter()
    for first in range(0,len(q),batch_size):
        queries=q[first:first+batch_size]
        proposals=model.propose(queries,seed=seed+first)
        for query,proposal in zip(queries,proposals):
            condition=ArtificialCondition.from_vector(query)
            checker=ArtificialGrammar(condition)
            real=training_graph(condition,rng)
            generated=model._validate_candidate(model.decoder(proposal),proposal)
            # Real support anchors the zero-error region. Imperfect examples
            # are sampled without optimizing their known grammar labels.
            samples=[("real",real)]
            if generated is not None:
                g=generated.graph
                samples.extend([("proposal",g),("edit1",mutate_generic(model,g,rng,1)),
                                ("edit4",mutate_generic(model,g,rng,4))])
            for source,graph in samples:
                graphs.append(graph);conditions.append(query)
                errors.append(checker.error(graph).total);sources.append(source)
        if first%512==0:
            print("Generated critic labeled",len(graphs),"graphs from",first+len(queries),"conditions",flush=True)
    perm=rng.permutation(len(graphs))
    graphs=[graphs[i] for i in perm]
    conditions=np.stack(conditions)[perm]
    errors=np.asarray(errors,np.float32)[perm,None]
    source_counts={s:sources.count(s) for s in set(sources)}
    # Encode in batches to bound intermediate Python graph-feature objects.
    chunks=[critic_tensors(model.domain_adapter,graphs[a:a+256],conditions[a:a+256],
                           capacity=model.backbone.capacity) for a in range(0,len(graphs),256)]
    x=torch.cat([c[0] for c in chunks]);mask=torch.cat([c[1] for c in chunks])
    return (x,mask,torch.from_numpy(errors)),dict(n=len(graphs),source_counts=source_counts,
                    mean_error=float(errors.mean()),seconds=time.perf_counter()-start)


class LearnedErrorObserver:
    """No exact grammar calls at inference; estimate error from actual embeddings."""
    def __init__(self,domain,estimator):
        self.domain=domain
        self.estimator=estimator.eval()
    @torch.no_grad()
    def __call__(self,q,candidates):
        x,mask=critic_tensors(self.domain,[c.graph for c in candidates],
                              np.repeat(np.asarray(q)[None],len(candidates),axis=0))
        return self.estimator(x,mask).cpu().numpy().ravel()


@torch.no_grad()
def error_validation(estimator,data):
    x,m,y=data
    p=torch.cat([estimator(x[i:i+128],m[i:i+128]) for i in range(0,len(y),128)])
    return dict(n=len(y),mae=float((p-y).abs().mean()),
                spearman=float(spearmanr(p.ravel().numpy(),y.ravel().numpy()).statistic))


def search_eval(model,estimator,q,budget):
    model.scorer=LearnedErrorObserver(model.domain_adapter,estimator)
    cfg=ExperimentalLearningSettings(teacher_draws=DRAW_COUNT,teacher_workers=1,
        search_budget=budget,teacher_objective="scorer",teacher_relabel_nodes=True,
        batch_size=BATCH_SIZE,seed=TEACHER_SEED)
    start=time.perf_counter()
    records=_teacher_examples(model,q,cfg,1,candidate_filter=None,verifier=None,verbose=1)
    rows=[]
    for r in records:
        e0,e1=map(float,exact_grammar_error(r.condition,[r.initial,r.final])) if r.initial is not None else (None,None)
        rows.append(dict(q=r.condition.tolist(),grammar_before=e0,grammar_after=e1,
                         predicted_before=r.initial_score,predicted_after=r.final_score,
                         accepted=r.accepted,evals=r.teacher_graph_evaluations,attempts=r.teacher_attempts))
    paired=[r for r in rows if r["grammar_before"] is not None]
    def avg(k):return float(np.mean([r[k] for r in paired]))
    return dict(rows=rows,summary=dict(n=len(paired),grammar_before=avg("grammar_before"),
       grammar_after=avg("grammar_after"),predicted_before=avg("predicted_before"),predicted_after=avg("predicted_after"),
       improved=sum(r["grammar_after"]<r["grammar_before"] for r in paired),
       worsened=sum(r["grammar_after"]>r["grammar_before"] for r in paired),
       exact=sum(r["grammar_after"]==0 for r in paired),evals=sum(r["evals"] for r in rows),
       attempts=sum(r["attempts"] for r in rows),seconds=time.perf_counter()-start))


def run(checkpoint, output, *, requested=2048, sizes=(2048,8192), seed=7121,device="mps",budget=96):
    model=NodeField.load(checkpoint,device="cpu")
    model.backbone.eval();model.head.eval();model.context.eval()
    teacher_q=training_conditions(model,count=CLASS_COUNT,seed=CLASS_SEED)
    excluded={tuple(r) for r in teacher_q}
    source=np.asarray([c for c in model._loaded_provenance["train_classes"] if tuple(c) not in excluded],np.float32)
    validation=np.asarray(model._loaded_provenance["validation_classes"],np.float32)
    assert not set(map(tuple,source)) & excluded
    assert not set(map(tuple,source)) & set(map(tuple,validation))
    digest=_backbone_digest(model)
    data,info=generated_corpus(model,source,requested,seed)
    val,valinfo=generated_corpus(model,validation,128,seed+1)
    report=dict(checkpoint=Path(checkpoint).parent.name,checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
          seed=seed,train_classes=len(source),excluded_teacher_classes=len(excluded),
          validation_classes=len(validation),data=info,validation=valinfo,variants={})
    config=dict(node_dim=model.domain_adapter.node_dim+4,condition_dim=1,width=128,layers=1,heads=4)
    sizes=tuple(sorted(set(min(n,len(data[0])) for n in sizes)))
    for n in sizes:
        critic,steps,seconds=fit_observer(config,data,n,device=device,seed=seed+2)
        report["variants"][str(n)]=dict(steps=steps,seconds=seconds,validation=error_validation(critic,val),
                            search=search_eval(model,critic,teacher_q,budget))
        assert digest==_backbone_digest(model)
        print(n,report["variants"][str(n)]["validation"],report["variants"][str(n)]["search"]["summary"],flush=True)
        write_report(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--requested",type=int,default=2048)
    p.add_argument("--sizes",type=int,nargs="+",default=[2048,8192])
    p.add_argument("--device",default="mps")
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise ValueError("Use the pinned wide artificial checkpoint")
    run(args.checkpoint,args.output,requested=args.requested,sizes=tuple(args.sizes),device=args.device)


if __name__=="__main__":
    main()
