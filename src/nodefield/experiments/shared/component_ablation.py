"""Matched factorial ablation of sequential proposal, feedback and reflection.

The encoder, inventory, graph head, decoder and Boolean feasibility gate are
frozen from the same source checkpoint within each domain. Every field is
freshly fitted on the same training-only replay sample; all arms share the
same held-out requests and portfolio budget. Training uses the original
orderless autoregressive mixture, not an invented sequential ordering.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import torch

from nodefield import NodeField, ReflectionSettings
from nodefield.generation.conditional_mixture_proposal import (
    ConditionalMixtureProposal, fit_mixture_proposal,
)
from nodefield.generation.joint_set import ConditionalJointSet
from nodefield.generation.mixture_initialized_field import (
    MixtureInitializedField, mixture_condition,
)
from nodefield.experiments.shared.reflection_study_data import (
    ReflectionStudySettings, prepare_data,
)
from nodefield.experiments.shared.reflection_study_evaluation import (
    evaluate_stages, _write_json, summarize,
)


def _mixture_data(batches, capacity):
    xs, qs, masks = [], [], []
    for b in batches():
        pad = capacity - b.nodes.shape[1]
        xs.append(torch.nn.functional.pad(b.nodes, (0, 0, 0, pad)))
        masks.append(torch.nn.functional.pad(b.mask, (0, pad)))
        qs.append(mixture_condition(b.q, b.node_counts, b.edge_counts, b.inventory))
    return torch.cat(xs), torch.cat(qs), torch.cat(masks)


def _fit_mixture(model, batches, steps, seed):
    x, q, mask = _mixture_data(batches, model.backbone.capacity)
    torch.manual_seed(seed)
    mixture = ConditionalMixtureProposal(x.shape[-1], q.shape[-1], components=64,
        hidden_dim=64, layers=2, heads=4, min_scale=.025).to(model.device)
    t = time.perf_counter()
    hist = fit_mixture_proposal(mixture, x, q, mask, steps=steps, seed=seed, batch_size=64)
    return mixture.eval().requires_grad_(False), hist, time.perf_counter()-t


def _cache_training(backbone, batches, validation, seed):
    if not isinstance(backbone, MixtureInitializedField):
        return 0
    torch.manual_seed(seed)
    backbone._proposal_cache = {}
    # A fresh condition-only draw per distinct request; no reference node
    # vector enters the initializer. The cache is cleared before generation.
    for factory in (batches, validation):
        for b in factory():
            q = mixture_condition(b.q, b.node_counts, b.edge_counts, b.inventory)
            backbone._initial(q, b.node_counts, b.slots.shape[1])
    return len(backbone._proposal_cache)


def _clear_cache(model):
    if isinstance(model.backbone, MixtureInitializedField):
        model.backbone._proposal_cache = None


def _new_field(path, mixture, *, autoregressive, feedback, seed, steps, device):
    m = NodeField.load(path, device="cpu")
    config = dict(m.backbone.config)
    config["context_reconstruction"] = m.context.mode if feedback else "none"
    torch.manual_seed(seed)
    m.backbone = (MixtureInitializedField(copy.deepcopy(mixture).cpu(), **config)
                  if autoregressive else ConditionalJointSet(**config))
    if not feedback:
        # Retain the frozen scorer for teacher verification, but not latent
        # correction or feedback-loss training. Inference ranking is disabled
        # separately, and this scorer never chooses the feedback-off outputs.
        m.context = None
    m.settings = replace(m.settings, training=replace(m.settings.training,
        head_steps=0, node_steps=steps, reverse_weight=.005 if feedback else 0.,
        seed=seed, validation_interval=100, patience=8),
        generation=replace(m.settings.generation, use_feasibility=False,
                           refine_rounds=0, deduplicate=False))
    return m.to(device)


def _teacher_verifier(domain, model):
    if domain == "artificial":
        return lambda q, cs: np.asarray([model.domain_adapter.evaluate(q,c)["structural_error"]
                                       for c in cs], float)
    return lambda q, cs: np.asarray([model.domain_adapter.evaluate(q,c)["relative_l2"]
                                   for c in cs], float)


def _evaluate(model, data, *, feedback, draws, seeds, workers, gate, latent=True):
    model.to("cpu")
    _clear_cache(model)
    scorer, context, mode = model.scorer, model.context, model.backbone.context_reconstruction
    if not feedback:
        model.scorer = None
    if not latent:
        model.context = None
        model.backbone.context_reconstruction = "none"
    try:
        return [evaluate_stages(model, data, panel="test", seed=s, draws=draws,
                    use_feasibility=gate, workers=workers, rank_candidates=feedback,
                    include_unranked=feedback) for s in seeds]
    finally:
        model.scorer, model.context, model.backbone.context_reconstruction = scorer, context, mode


def run(checkpoint, output, *, device="mps", replay_count=3072, teacher_count=128,
        field_steps=1200, mixture_steps=700, reflection_steps=120, draws=4,
        test_count=None, workers=4, seed=160925, test_seeds=(1901,1902)):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    settings=ReflectionStudySettings(seed=seed,replay_count=replay_count,
        teacher_count=teacher_count,validation_count=51,test_count=test_count,
        device=device, evaluation_workers=workers)
    data=prepare_data(checkpoint,settings=settings)
    domain=data.domain; gate=domain=="molecular"
    base=NodeField.load(checkpoint,device=device)
    batches=data.batches(base,seed=seed)
    validation=data.batches(base,validation=True,seed=seed)
    print(f"{domain}: fit autoregressive mixture on {replay_count} training examples",flush=True)
    mixture,hist,wall=_fit_mixture(base,batches,mixture_steps,seed)
    mixture.cpu()
    report=dict(domain=domain,source_manifest=data.manifest,settings=dict(
        seed=seed,replay_count=replay_count,teacher_count=teacher_count,
        field_steps=field_steps,mixture_steps=mixture_steps,reflection_steps=reflection_steps,
        draws=draws,test_count=len(data.test_examples),test_seeds=test_seeds,workers=workers,
        feasibility=gate),mixture=dict(loss=hist,seconds=wall,
            parameters=sum(p.numel() for p in mixture.parameters())),
        arms={},evaluations={},complete=False)
    _write_json(output/"report.json.gz",report)
    del base,batches,validation

    for autoregressive in (False,True):
        for feedback in (False,True):
            prefix=f"A{int(autoregressive)}F{int(feedback)}"
            print(f"{domain} {prefix}: fitting field",flush=True)
            model=_new_field(checkpoint,mixture,autoregressive=autoregressive,feedback=feedback,
                             seed=seed,steps=field_steps,device=device)
            batches=data.batches(model,seed=seed)
            validation=data.batches(model,validation=True,seed=seed)
            start=time.perf_counter()
            cached=_cache_training(model.backbone,batches,validation,seed+1)
            hist=model.fit(batches,validation_batches=validation,verbose=0)
            seconds=time.perf_counter()-start
            _clear_cache(model)
            initial=output/f"{prefix}_frozen.pkl"
            model.save(initial)
            report["arms"][f"{prefix}_frozen"]=dict(autoregressive=autoregressive,feedback=feedback,
                outer="frozen", seconds=seconds, cached_requests=cached,
                parameters=sum(p.numel() for p in model.backbone.parameters()),
                trainable_parameters=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
                history=hist)
            del model,batches,validation
            # Two equally budgeted continuations from exactly the same field.
            for distill in (False,True):
                arm=f"{prefix}D{int(distill)}"
                print(f"{domain} {arm}: {'verified reflection' if distill else 'real-only continuation'}",flush=True)
                model=NodeField.load(initial,device=device)
                cfg=ReflectionSettings(teacher_draws=2 if distill else 1,
                    search_budget=8 if distill else 0,teacher_workers=workers,
                    teacher_objective="verifier" if distill else "scorer",
                    teacher_relabel_nodes=domain=="artificial",
                    steps_per_round=reflection_steps,batch_size=64,
                    replay_fraction=.8 if distill else 1.,learning_rate=5e-5,
                    seed=seed+2,validation_interval=30,patience=4)
                start=time.perf_counter()
                result=model.reflect(data.teacher_conditions,data.batches(model,seed=seed),
                    validation_batches=data.batches(model,validation=True,seed=seed),
                    settings=cfg,use_feasibility=gate,
                    verifier=_teacher_verifier(domain,model) if distill else None,verbose=0)
                seconds=time.perf_counter()-start
                _clear_cache(model)
                model.save(output/f"{arm}.pkl")
                report["arms"][arm]=dict(autoregressive=autoregressive,feedback=feedback,
                    outer="reflective" if distill else "real_only",seconds=seconds,
                    config=asdict(cfg),statistics=result.statistics,
                    rounds=[asdict(r) for r in result.rounds],history=list(result.history))
                print(f"{domain} {arm} {result.statistics}",flush=True)
                _write_json(output/"report.json.gz",report)
                del model,result

    # No held-out selection of architecture, epochs or teacher.
    for arm,metadata in report["arms"].items():
        print(f"{domain} evaluating {arm}",flush=True)
        model=NodeField.load(output/f"{arm}.pkl",device="cpu")
        report["evaluations"][arm]=_evaluate(model,data,feedback=metadata["feedback"],
            draws=draws,seeds=test_seeds,workers=workers,gate=gate)
        _write_json(output/"report.json.gz",report)
        # Trained feedback arm, but remove both inference correction and
        # re-ranking. The 'unranked' rows in the normal arm isolate ranking.
        if metadata["feedback"] and metadata["outer"]=="frozen":
            report["evaluations"][arm+"_train_only"]=_evaluate(model,data,feedback=False,
                latent=False,draws=draws,seeds=test_seeds,workers=workers,gate=gate)
            _write_json(output/"report.json.gz",report)
        del model
    report["complete"]=True
    _write_json(output/"report.json.gz",report)
    print(summarize(report["evaluations"],domain).to_string(index=False),flush=True)
    return report


def resume_evaluation(checkpoint, output):
    """Finish a fully trained study without refitting or changing its panel."""
    from nodefield.experiments.shared.reflection_study_evaluation import load_report
    output=Path(output)
    report=load_report(output/"report.json.gz")
    cfg=report["settings"]
    if len(report["arms"])!=12:
        raise ValueError("All 12 frozen and continuation checkpoints must exist first")
    if report["complete"]:
        return report
    settings=ReflectionStudySettings(seed=cfg["seed"],replay_count=cfg["replay_count"],
        teacher_count=cfg["teacher_count"],validation_count=51,test_count=cfg["test_count"],
        evaluation_workers=cfg["workers"])
    data=prepare_data(checkpoint,settings=settings,encode=False)
    for arm,metadata in report["arms"].items():
        if arm not in report["evaluations"]:
            model=NodeField.load(output/f"{arm}.pkl",device="cpu")
            report["evaluations"][arm]=_evaluate(model,data,feedback=metadata["feedback"],
                draws=cfg["draws"],seeds=cfg["test_seeds"],workers=cfg["workers"],
                gate=cfg["feasibility"])
            _write_json(output/"report.json.gz",report)
        name=arm+"_train_only"
        if metadata["feedback"] and metadata["outer"]=="frozen" and name not in report["evaluations"]:
            model=NodeField.load(output/f"{arm}.pkl",device="cpu")
            report["evaluations"][name]=_evaluate(model,data,feedback=False,latent=False,
                draws=cfg["draws"],seeds=cfg["test_seeds"],workers=cfg["workers"],
                gate=cfg["feasibility"])
            _write_json(output/"report.json.gz",report)
    report["complete"]=True
    _write_json(output/"report.json.gz",report)
    return report

def evaluate_partition(checkpoint, output, arms):
    """Evaluate disjoint completed arms into an atomic sidecar for parallelism."""
    from nodefield.experiments.shared.reflection_study_evaluation import load_report
    output=Path(output)
    report=load_report(output/"report.json.gz")
    cfg=report["settings"]
    settings=ReflectionStudySettings(seed=cfg["seed"],replay_count=cfg["replay_count"],
        teacher_count=cfg["teacher_count"],validation_count=51,test_count=cfg["test_count"],
        evaluation_workers=cfg["workers"])
    data=prepare_data(checkpoint,settings=settings,encode=False)
    sidecar=output/("evaluation_"+"_".join(arms)+".json.gz")
    values={}
    for arm in arms:
        metadata=report["arms"][arm]
        model=NodeField.load(output/f"{arm}.pkl",device="cpu")
        values[arm]=_evaluate(model,data,feedback=metadata["feedback"],draws=cfg["draws"],
                      seeds=cfg["test_seeds"],workers=cfg["workers"],gate=cfg["feasibility"])
        _write_json(sidecar,{"evaluations":values,"complete":False})
        if metadata["feedback"] and metadata["outer"]=="frozen":
            values[arm+"_train_only"]=_evaluate(model,data,feedback=False,latent=False,
                draws=cfg["draws"],seeds=cfg["test_seeds"],workers=cfg["workers"],gate=cfg["feasibility"])
        _write_json(sidecar,{"evaluations":values,"complete":False})
    _write_json(sidecar,{"evaluations":values,"complete":True})
    return sidecar

def independent_control(checkpoint, output, *, device="mps"):
    """Same frozen mixture/field dimensions; all mixture draws see empty prefix.

    The factorial estimates adding the complete autoregressive initializer.
    This additional matched-width control tests its sequential dependence
    rather than just the benefit of an extra learned proposal stage.
    """
    from nodefield.experiments.shared.reflection_study_evaluation import load_report
    output=Path(output)
    original=load_report(output/"report.json.gz")
    cfg=original["settings"]
    sequence=NodeField.load(output/"A1F1_frozen.pkl",device="cpu")
    mixture=sequence.backbone.mixture
    del sequence
    settings=ReflectionStudySettings(seed=cfg["seed"],replay_count=cfg["replay_count"],
        teacher_count=cfg["teacher_count"],validation_count=51,test_count=cfg["test_count"],
        device=device,evaluation_workers=cfg["workers"])
    data=prepare_data(checkpoint,settings=settings)
    model=_new_field(checkpoint,mixture,autoregressive=True,feedback=True,
                    seed=cfg["seed"],steps=cfg["field_steps"],device=device)
    model.backbone.independent=True
    batches=data.batches(model,seed=cfg["seed"])
    validation=data.batches(model,validation=True,seed=cfg["seed"])
    start=time.perf_counter()
    cached=_cache_training(model.backbone,batches,validation,cfg["seed"]+1)
    history=model.fit(batches,validation_batches=validation)
    seconds=time.perf_counter()-start
    _clear_cache(model)
    model.save(output/"independent_F1_frozen.pkl")
    evaluation=_evaluate(model,data,feedback=True,draws=cfg["draws"],seeds=cfg["test_seeds"],
                        workers=cfg["workers"],gate=cfg["feasibility"])
    _write_json(output/"independent.json.gz",dict(
        domain=data.domain,settings=cfg,arms={"independent_F1_frozen":dict(
            autoregressive=False,feedback=True,outer="frozen",seconds=seconds,
            cached_requests=cached,history=history)},
        evaluations={"independent_F1_frozen":evaluation},complete=True))
    print(summarize({"independent_F1_frozen":evaluation},data.domain).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="mps")
    p.add_argument("--independent-control",action="store_true")
    p.add_argument("--resume-evaluation",action="store_true")
    p.add_argument("--evaluate-arms",nargs="+")
    for name,value in (("replay-count",3072),("teacher-count",128),("field-steps",1200),
                       ("mixture-steps",700),("reflection-steps",120),("draws",4),
                       ("workers",4),("seed",160925)):
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--test-count",type=int)
    p.add_argument("--test-seeds",nargs="+",type=int,default=[1901,1902])
    a=p.parse_args()
    torch.set_num_threads(3)
    if a.evaluate_arms:
        evaluate_partition(a.checkpoint,a.output,a.evaluate_arms)
    elif a.resume_evaluation:
        resume_evaluation(a.checkpoint,a.output)
    elif a.independent_control:
        independent_control(a.checkpoint,a.output,device=a.device)
    else:
        del a.independent_control,a.resume_evaluation,a.evaluate_arms
        run(**vars(a))

if __name__=="__main__":
    main()
