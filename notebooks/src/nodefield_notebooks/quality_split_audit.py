"""Audit realized conditions of graded counterexamples against held-out classes."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
from tqdm.auto import tqdm

from nodefield.domains.artificial.component_quality import observe_artificial_components
from nodefield.training.prepare import Corpus
from .artificial_quality import augmented_artificial_corpus
from .reconstruction_supervision import saved_split


def audit_heldout_overlap(protocol_path, output, *, perturbations, max_swap_distance=4, exclude_heldout_base=False):
    """Replay only the training corpus and count exact base-vector intersections.

    A perturbed example can land in a held-out base class despite originating
    from a pristine training class. Intrinsic perfect matches are an upper
    bound on exact augmented-condition matches (positive-support grades can
    only further reduce them). Strict base-disjoint evaluation excludes all
    such intersections, independently of the support estimator.
    """
    p=json.loads(Path(protocol_path).read_text())
    d=p["split"]
    positive=saved_split({"dataset":d},split="train",limit=p["mixed_pristine"])
    source=Corpus(lambda:iter(positive),lambda:iter(()),dict(d,train_count=len(positive)))
    corpus=augmented_artificial_corpus(source,degraded_to_pristine=p["degraded_to_pristine"],
        seed=p["seed"],perturbations=perturbations,max_swap_distance=max_swap_distance,
        exclude_heldout_base=exclude_heldout_base)
    train=set(map(tuple,d["train_classes"]))
    splits={k:set(map(tuple,d[k+"_classes"])) for k in ("validation","heldout")}
    for q in splits.values():
        if train&q:
            raise ValueError("Pristine training classes overlap held-out classes")
    if splits["validation"]&splits["heldout"]:
        raise ValueError("Validation and test classes overlap")
    overlap=Counter();possibly_ideal=Counter();n=0
    for graph in tqdm(corpus.train(),total=corpus.provenance["train_count"],desc="Audit measured training conditions"):
        if "training_condition" in graph.graph:
            continue
        observed=observe_artificial_components(graph).vector(d["condition_width"])
        base=tuple(float(x) for x in observed[:d["condition_width"]])
        if base in splits["validation"] or base in splits["heldout"]:
            overlap[base]+=1
            if np.allclose(observed[d["condition_width"]:],1.):
                possibly_ideal[base]+=1
        n+=1
    report=dict(perturbations=list(perturbations),pristine=len(positive),degraded=n,
        original_classes=len(train),split=d["split"],exclude_heldout_base=exclude_heldout_base)
    for key,classes in splits.items():
        seen=classes&overlap.keys()
        report[key]=dict(classes=len(classes),base_overlap_count=len(seen),
            base_overlap_instances=sum(overlap[q] for q in seen),
            potentially_ideal_classes=sum(possibly_ideal[q]>0 for q in seen),
            potentially_ideal_instances=sum(possibly_ideal[q] for q in seen),
            strict_unseen_classes=len(classes-seen),
            overlapping_conditions=[dict(condition=list(q),count=overlap[q],potentially_ideal=possibly_ideal[q])
                                    for q in sorted(seen)])
    Path(output).write_text(json.dumps(report,indent=2))
    print(json.dumps({k:{i:j for i,j in v.items() if i!="overlapping_conditions"}
                      if isinstance(v,dict) else v for k,v in report.items()}),flush=True)
    return report
