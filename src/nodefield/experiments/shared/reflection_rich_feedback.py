"""Compare richer concrete NSPPK feedback on the same abstractly conditioned graphs.

The generator still sees only four structural controls. For each training-only
class create one legal labeled reference graph and supply its summed raw
rooted NSPPK descriptor *only* to the teacher objective. Generic local moves,
draws, and score budgets match the previous 48-class sweep. This diagnoses
feedback specificity; it is not retraining a rich-condition generator.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time
import numpy as np

from nodefield import NodeField, ExperimentalLearningSettings
from nodefield.domains.artificial.corpus import training_graph
from nodefield.domains.artificial.grammar import ArtificialCondition
from nodefield.experiments.shared.reflection_teacher_sweep import (
    DEFAULT_MODEL, EXPECTED_SHA256, CLASS_COUNT, CLASS_SEED, TEACHER_SEED,
    DRAW_COUNT, BATCH_SIZE, exact_grammar_error, training_conditions,
    write_report, matching_initial_scores,
)
from nodefield.training.experimental_learning import _backbone_digest
from nodefield.training.experimental_learning_teacher import _teacher_examples


class ConcreteDescriptorVerifier:
    """Normalized actual-graph descriptor error to a training-side reference."""
    def __init__(self,kernel,conditions,references):
        self.kernel=kernel
        self.targets={
            tuple(q):x for q,x in zip(conditions,self.encode(references))
        }

    def encode(self,graphs):
        return np.stack([np.asarray(row.sum(axis=0)).ravel()
                          for row in self.kernel.transform(list(graphs))])

    def __call__(self,condition,candidates):
        target=self.targets[tuple(condition)]
        actual=self.encode([c.graph for c in candidates])
        return ((actual-target)**2).sum(1)/max(1.,float((target**2).sum()))


def run(checkpoint, output, *, seed=20261225, budget=96, count=CLASS_COUNT,
        original_sweep=None):
    model=NodeField.load(checkpoint,device="cpu")
    model.head.eval();model.context.eval();model.backbone.eval()
    q=training_conditions(model,count=count,seed=CLASS_SEED)
    rng=np.random.default_rng(seed)
    refs=[training_graph(ArtificialCondition.from_vector(c),rng) for c in q]
    verifier=ConcreteDescriptorVerifier(model.domain_adapter.kernel,q,refs)
    cfg=ExperimentalLearningSettings(teacher_draws=DRAW_COUNT,teacher_workers=1,
        search_budget=budget,teacher_objective="verifier",
        teacher_relabel_nodes=True,batch_size=BATCH_SIZE,seed=TEACHER_SEED)
    digest=_backbone_digest(model)
    start=time.monotonic()
    records=_teacher_examples(model,q,cfg,1,candidate_filter=None,
                             verifier=verifier,verbose=1)
    assert digest==_backbone_digest(model)
    rows=[]
    for row in records:
        if row.initial is None:
            before=after=None
        else:
            before,after=map(float,exact_grammar_error(row.condition,[row.initial,row.final]))
        rows.append(dict(q=row.condition.tolist(),error_before=before,error_after=after,
                         proxy_before=row.initial_score,proxy_after=row.final_score,
                         descriptor_before=row.initial_error,descriptor_after=row.final_error,
                         accepted=row.accepted,attempts=row.teacher_attempts,
                         evals=row.teacher_graph_evaluations))
    paired=[r for r in rows if r["error_before"] is not None]
    def avg(k): return float(np.mean([r[k] for r in paired]))
    result=dict(checkpoint=Path(checkpoint).parent.name,
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        reference_seed=seed,class_seed=CLASS_SEED,teacher_seed=TEACHER_SEED,
        teacher_draws=DRAW_COUNT,search_budget=budget,rows=rows,
        reference_graphs=[dict(nodes=[[int(u),dict(d)] for u,d in g.nodes(data=True)],
           edges=[[int(u),int(v),dict(d)] for u,v,d in g.edges(data=True)]) for g in refs],
        summary=dict(n=len(paired),error_before=avg("error_before"),error_after=avg("error_after"),
                     proxy_before=avg("proxy_before"),proxy_after=avg("proxy_after"),
                     descriptor_before=avg("descriptor_before"),descriptor_after=avg("descriptor_after"),
                     improved=sum(r["error_after"]<r["error_before"] for r in paired),
                     worsened=sum(r["error_after"]>r["error_before"] for r in paired),
                     exact=sum(r["error_after"]==0 for r in paired),
                     accepted=sum(r["accepted"] for r in rows),attempts=sum(r["attempts"] for r in rows),
                     evaluations=sum(r["evals"] for r in rows),seconds=time.monotonic()-start))
    if original_sweep:
        import json
        original=json.loads(Path(original_sweep).read_text())["runs"]["scorer_1_96"]
        result["matching_initial_scores"]=matching_initial_scores(
           {"original":original,"concrete":{"rows":rows}})
    write_report(output,result)
    print(result["summary"],flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--original-sweep",type=Path)
    p.add_argument("--budget",type=int,default=96)
    p.add_argument("--count",type=int,default=CLASS_COUNT)
    p.add_argument("--seed",type=int,default=20261225)
    args=p.parse_args()
    import torch
    torch.set_num_threads(1)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise ValueError("Use the pinned teacher-sweep checkpoint")
    run(args.checkpoint,args.output,seed=args.seed,budget=args.budget,
        count=args.count,original_sweep=args.original_sweep)


if __name__=="__main__":
    main()
