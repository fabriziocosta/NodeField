"""Scale the preferred AbstractGraph prior to the original wide 10k corpus.

Compare with the original fitted NSPPK baseline on matching independent
condition classes, using the same training corpus, architecture and nominal
patience/schedule. The historical baseline was fit on CPU; this run may use
MPS, and both actual selected update counts are recorded.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import gzip
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from nodefield import NodeField, AbstractStructureNodeEncoder
from nodefield.domains.artificial.grammar import ArtificialCondition
from nodefield.domains.artificial.study import ArtificialStudy, _examples
from nodefield.experiments.runner import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches
from nodefield.pipeline import GenerationSettings, TrainingSettings
from nodefield.experiments.shared.reflection_study_evaluation import evaluate_stages, summarize, paired_comparison


def reconstruct_corpus(manifest):
    data=dict(manifest["dataset"])
    train,val,test=([ArtificialCondition.from_vector(q) for q in data[k]]
                   for k in ("train_classes","validation_classes","heldout_classes"))
    seed=data["seed"]
    width=len(data["train_classes"][0])
    def train_factory():
        return islice(_examples(train, math.ceil(data["train_count"]/len(train)), seed, width),
                      data["train_count"])
    return Corpus(train_factory,
        partial(_examples,test,math.ceil(data["heldout_count"]/len(test)),seed+1,width),
        data,partial(_examples,val,math.ceil(data["validation_count"]/len(val)),seed+3,width))


def run(baseline_path,output,device="mps",workers=4,draws=8):
    baseline_path=Path(baseline_path);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((baseline_path/"manifest.json").read_text())
    corpus=reconstruct_corpus(manifest)
    cfg=dict(manifest["config"])
    cfg.update(name="artificial-abstract-wide",device=device)
    cfg["training"]=TrainingSettings(**cfg["training"])
    cfg["generation"]=GenerationSettings(**cfg["generation"])
    config=ExperimentConfig(**cfg)
    study=ArtificialStudy(node_transformer=AbstractStructureNodeEncoder())
    print("Preparing full-size structural data",flush=True);start=time.perf_counter()
    model,batches=prepare_experiment(study,corpus,config)
    validation=prepare_validation_batches(study,corpus,config)
    prep=time.perf_counter()-start
    print("Training",flush=True);start=time.perf_counter()
    hist=model.fit(batches,validation_batches=validation,verbose=1)
    duration=time.perf_counter()-start
    model.to("cpu")
    model_path=model.save(output/"abstract-wide.pkl")
    refs=list(islice(corpus.heldout(),len(corpus.provenance["heldout_classes"])))
    q=study.conditions(refs)
    data=SimpleNamespace(domain="artificial",test_examples=refs,test_conditions=q,training_identities=set())
    seeds=(8321,8322)
    report=dict(provenance=corpus.provenance,baseline_manifest=manifest,
        config=asdict(config),prepare_seconds=prep,train_seconds=duration,history=hist,
        abstract_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        evaluations={},test_seeds=seeds,draws=draws)
    for arm,m in (("nsppk_original",NodeField.load(baseline_path,device="cpu")),("abstract_wide",model)):
        assert np.array_equal(m.domain_adapter.conditions(refs),q)
        report["evaluations"][arm]=[]
        for s in seeds:
            report["evaluations"][arm].append(evaluate_stages(m,data,panel="test",seed=s,
                                  draws=draws,use_feasibility=False,workers=workers))
    report["summary"]=summarize(report["evaluations"],"artificial").to_dict(orient="records")
    # Pandas summaries may have optional NaN columns; use only finite fields.
    report["summary"]=[{k:v for k,v in row.items() if not isinstance(v,float) or np.isfinite(v)}
                       for row in report["summary"]]
    (output/"report.json.gz").write_bytes(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
    print(summarize(report["evaluations"],"artificial").to_string(index=False),flush=True)
    print(paired_comparison(report["evaluations"],"artificial",score_arm="abstract_wide",
                           reference_arm="nsppk_original").to_string(index=False),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-path",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="mps");p.add_argument("--workers",type=int,default=4)
    p.add_argument("--draws",type=int,default=8)
    a=p.parse_args();torch.set_num_threads(3);run(**vars(a))

if __name__=="__main__":
    main()
