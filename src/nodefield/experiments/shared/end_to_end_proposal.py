"""Does backpropagation through autoregressive samples make the field better?

Begin at the exact shared-feedback checkpoints of the factorial study.
Compare equal-budget ordinary joint, frozen-mixture and trainable-mixture
continuations. The decoder, graph head, representation and context readout
are fixed; the same losses train the field and, optionally, the sampler.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import torch

from nodefield import NodeField
from nodefield.pipeline import joint_training_loss
from nodefield.training.early_stopping import EarlyStopping
from nodefield.generation.mixture_initialized_field import MixtureInitializedField
from nodefield.experiments.shared.reflection_study_data import ReflectionStudySettings, prepare_data
from nodefield.experiments.shared.reflection_study_evaluation import (
    evaluate_stages, load_report, _write_json, summarize, paired_comparison,
)


def _seed(seed):
    torch.manual_seed(seed)


def _loss(model,batch):
    return joint_training_loss(model.backbone,model.head,batch,
        settings=model.settings.training,context=model.context,head_transform=model.head_transform)


def _norm(grads):
    return float(torch.sqrt(sum((g.detach().float().square().sum() for g in grads if g is not None),
                                torch.tensor(0.,device=next((g.device for g in grads if g is not None), "cpu")))).cpu())


def gradient_diagnostic(model,batch,seed):
    """Report each isolated loss -> field and autoregressive parameters."""
    _seed(seed)
    model.backbone.train()
    loss=_loss(model,batch)
    ar_names=[n for n,p in model.backbone.named_parameters() if n.startswith("mixture.") and p.requires_grad]
    names,params=zip(*[(n,p) for n,p in model.backbone.named_parameters() if p.requires_grad])
    rows=[]
    for name,objective in (("node",loss.node),("graph",loss.graph),("context",loss.context)):
        gradients=torch.autograd.grad(objective,params,retain_graph=True,allow_unused=True)
        ar=[g for n,g in zip(names,gradients) if n in ar_names]
        field=[g for n,g in zip(names,gradients) if n not in ar_names]
        row=dict(loss=name,value=float(objective.detach().cpu()),ar_gradient_norm=_norm(ar),
                 field_gradient_norm=_norm(field))
        for group in ("gate","node_encoder","query_encoder","centers","raw_scales","transformer"):
            row[group+"_gradient_norm"]=_norm([g for n,g in zip(names,gradients)
                                             if n.startswith("mixture."+group)])
        rows.append(row)
    del loss
    return rows


@torch.no_grad()
def _validate(model,batches,seed,draws=2):
    model.backbone.eval()
    total,count=0.,0
    for d in range(draws):
        _seed(seed+d)
        for batch in batches():
            value=float(_loss(model,batch).total.detach().cpu())
            total+=value*len(batch.q)
            count+=len(batch.q)
    return total/count


def fit_continuation(model,batches,validation,*,steps,seed,lr,proposal_lr,train_proposal,
                     temperature,validation_interval=40,patience=4,balance_context=False):
    """Matched continuation with identical hard-forward stochastic policy."""
    model.head.eval().requires_grad_(False)
    model.context.eval().requires_grad_(False)
    if isinstance(model.backbone,MixtureInitializedField):
        model.backbone.configure_proposal_training(trainable=train_proposal,temperature=temperature)
    elif train_proposal:
        raise ValueError("Trainable proposal requires mixture-initialized field")
    mixture=[p for n,p in model.backbone.named_parameters() if n.startswith("mixture.") and p.requires_grad]
    field=[p for n,p in model.backbone.named_parameters() if not n.startswith("mixture.") and p.requires_grad]
    groups=[{"params":field,"lr":lr}]
    if mixture:groups.append({"params":mixture,"lr":proposal_lr})
    optimizer=torch.optim.AdamW(groups)
    before={k:v.detach().cpu().clone() for k,v in model.backbone.named_parameters()}
    diagnostics=gradient_diagnostic(model,next(iter(batches())),seed)
    print("Gradient diagnostic",diagnostics,flush=True)
    multiplier=1.0
    if balance_context:
        if not mixture:
            raise ValueError("Context balance requires trainable autoregression")
        by_loss={row["loss"]:row for row in diagnostics}
        graph=model.settings.training.graph_weight*by_loss["graph"]["ar_gradient_norm"]
        context=model.settings.training.reverse_weight*by_loss["context"]["ar_gradient_norm"]
        multiplier=float(np.clip(.5*graph/max(context,1e-12),1.,1000.))
        print(f"AR-only context gradient multiplier: {multiplier:.3f}",flush=True)
    start=time.perf_counter()
    stopper=EarlyStopping(patience,0.)
    stopper.observe(model.backbone,_validate(model,validation,seed+100000),0)
    initial_validation=stopper.best_loss
    history=[]
    stream=iter(batches())
    for step in range(1,steps+1):
        try:batch=next(stream)
        except StopIteration:
            stream=iter(batches());batch=next(stream)
        # Same random-number stream per update across the two mixture arms.
        _seed(seed+step)
        model.backbone.train()
        optimizer.zero_grad(set_to_none=True)
        loss=_loss(model,batch)
        if not torch.isfinite(loss.total):
            raise FloatingPointError("Nonfinite end-to-end loss")
        extra=None
        if multiplier>1:
            extra=torch.autograd.grad(loss.context,mixture,retain_graph=True,allow_unused=True)
        loss.total.backward()
        if extra is not None:
            scale=(multiplier-1)*model.settings.training.reverse_weight
            for parameter,gradient in zip(mixture,extra):
                if gradient is not None:
                    if parameter.grad is None:
                        parameter.grad=scale*gradient.detach()
                    else:
                        parameter.grad.add_(gradient,alpha=scale)
        row=dict(step=step,total=float(loss.total.detach().cpu()),node=float(loss.node.detach().cpu()),
                 graph=float(loss.graph.detach().cpu()),context=float(loss.context.detach().cpu()),
                 ar_gradient_norm=_norm([p.grad for p in mixture]),
                 field_gradient_norm=_norm([p.grad for p in field]))
        torch.nn.utils.clip_grad_norm_(model.backbone.parameters(),2.)
        optimizer.step()
        history.append(row)
        if step==1 or step%20==0:
            print(f"step {step}/{steps} loss={row['total']:.4f} ar_grad={row['ar_gradient_norm']:.4g} elapsed={time.perf_counter()-start:.1f}s",flush=True)
        if step%validation_interval==0 or step==steps:
            val=_validate(model,validation,seed+100000)
            stop=stopper.observe(model.backbone,val,step)
            row.update(validation_loss=val,best_step=stopper.best_step)
            if stop:break
    stopper.restore(model.backbone)
    model.backbone.eval()
    changes={"field":0.,"autoregressor":0.}
    for k,v in model.backbone.named_parameters():
        delta=(v.detach().cpu()-before[k]).float().square().sum().item()
        changes["autoregressor" if k.startswith("mixture.") else "field"]+=delta
    changes={k:v**.5 for k,v in changes.items()}
    return dict(history=history,diagnostics=diagnostics,validation_before=initial_validation,
                validation_best=stopper.best_loss,best_step=stopper.best_step,
                parameter_delta_l2=changes,context_gradient_multiplier=multiplier,seconds=time.perf_counter()-start)


def run(checkpoints, source_report, output, *, device="mps", steps=240,
        batch_size=24, lr=1e-4, proposal_lr=5e-5, temperature=.8, workers=4):
    checkpoints,output=Path(checkpoints),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    prior=load_report(source_report)
    cfg=prior["settings"]
    seed=cfg["seed"]
    data=prepare_data(checkpoints/"A1F1_frozen",settings=ReflectionStudySettings(seed=seed,
        replay_count=cfg["replay_count"],teacher_count=cfg["teacher_count"],
        validation_count=51,test_count=cfg["test_count"],device=device,evaluation_workers=workers))
    settings=dict(steps=steps,batch_size=batch_size,lr=lr,proposal_lr=proposal_lr,
        temperature=temperature,workers=workers,device=device,seed=seed+111,
        train_count=cfg["replay_count"],test_seeds=cfg["test_seeds"],draws=cfg["draws"],
        test_count=cfg["test_count"],feasibility=cfg["feasibility"])
    report=dict(domain=data.domain,settings=settings,source_report=str(source_report),
        arms={},evaluations={k:prior["evaluations"][v] for k,v in
            (("joint_start","A0F1_frozen"),("mixture_start","A1F1_frozen"))},complete=False)
    for name,checkpoint,joint in (("joint_only","A0F1_frozen",False),
            ("frozen_mixture","A1F1_frozen",False),("end_to_end","A1F1_frozen",True)):
        print(f"{data.domain}: training {name}",flush=True)
        model=NodeField.load(checkpoints/checkpoint,device=device)
        batches=data.batches(model,batch_size=batch_size,seed=seed)
        validation=data.batches(model,validation=True,batch_size=batch_size,seed=seed)
        result=fit_continuation(model,batches,validation,steps=steps,seed=settings["seed"],
            lr=lr,proposal_lr=proposal_lr,train_proposal=joint,temperature=temperature)
        model.save(output/f"{name}.pkl")
        report["arms"][name]=result
        _write_json(output/"report.json.gz",report)
        print(f"{data.domain}: {name} best step {result['best_step']}, "
              f"parameter changes {result['parameter_delta_l2']}",flush=True)
        del model,batches,validation
    for name in report["arms"]:
        model=NodeField.load(output/f"{name}.pkl",device="cpu")
        report["evaluations"][name]=[evaluate_stages(model,data,panel="test",
            seed=s,draws=cfg["draws"],use_feasibility=cfg["feasibility"],workers=workers,
            include_unranked=True) for s in cfg["test_seeds"]]
        _write_json(output/"report.json.gz",report)
        del model
    report["complete"]=True
    _write_json(output/"report.json.gz",report)
    print(summarize(report["evaluations"],data.domain).to_string(index=False),flush=True)
    print(paired_comparison(report["evaluations"],data.domain,reference_arm="frozen_mixture",
                            score_arm="end_to_end").to_string(index=False),flush=True)
    return report


def run_balanced(checkpoints,source_report,output,*,device="mps",workers=4):
    """Supplementary AR-only context-gradient balance, calibrated on train."""
    output=Path(output);checkpoints=Path(checkpoints)
    main=load_report(output/"report.json.gz")
    cfg=main["settings"]
    prior=load_report(source_report)
    original_seed=prior["settings"]["seed"]
    data=prepare_data(checkpoints/"A1F1_frozen",settings=ReflectionStudySettings(
        seed=original_seed,replay_count=cfg["train_count"],teacher_count=prior["settings"]["teacher_count"],
        validation_count=51,test_count=cfg["test_count"],device=device,evaluation_workers=workers))
    model=NodeField.load(checkpoints/"A1F1_frozen",device=device)
    batches=data.batches(model,batch_size=cfg["batch_size"],seed=original_seed)
    validation=data.batches(model,validation=True,batch_size=cfg["batch_size"],seed=original_seed)
    result=fit_continuation(model,batches,validation,steps=cfg["steps"],seed=cfg["seed"],
        lr=cfg["lr"],proposal_lr=cfg["proposal_lr"],train_proposal=True,
        temperature=cfg["temperature"],balance_context=True)
    model.save(output/"context_balanced.pkl")
    report=dict(domain=data.domain,settings=cfg,arms={"context_balanced":result},
                evaluations={},complete=False)
    _write_json(output/"balanced.json.gz",report)
    model.to("cpu")
    report["evaluations"]["context_balanced"]=[evaluate_stages(model,data,panel="test",
        seed=s,draws=cfg["draws"],use_feasibility=cfg["feasibility"],workers=workers,
        include_unranked=True) for s in cfg["test_seeds"]]
    report["complete"]=True
    _write_json(output/"balanced.json.gz",report)
    print(summarize(report["evaluations"],data.domain).to_string(index=False),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoints","source-report","output"):p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--device",default="mps")
    p.add_argument("--balance-context",action="store_true")
    for name,value in (("steps",240),("batch-size",24),("workers",4)):p.add_argument("--"+name,type=int,default=value)
    for name,value in (("lr",1e-4),("proposal-lr",5e-5),("temperature",.8)):p.add_argument("--"+name,type=float,default=value)
    args=p.parse_args()
    torch.set_num_threads(3)
    if args.balance_context:
        run_balanced(args.checkpoints,args.source_report,args.output,device=args.device,workers=args.workers)
    else:
        del args.balance_context
        run(**vars(args))

if __name__=="__main__":
    main()
