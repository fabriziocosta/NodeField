"""Hypothesis testing with observed endpoints as additional strong search seeds.

By default training-only endpoints have equal actual atom inventory and
agree with the fitted planner. The historical predicted-inventory grouping
can be rerun explicitly. A teaching graph must
beat the best available observed descriptor, not merely the generator's first
draw. This directly tests the supervision-quality hypothesis.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch

from nodefield import NodeField, FeasibilityGuidance, ExperimentalLearningSettings, sample_nearby_interpolations
from nodefield.contracts import GraphCandidate
from nodefield.domains.molecular.features import typed_graph
from nodefield.training.experimental_learning_types import ExperimentalExample
from nodefield.training.experimental_learning_teacher import _initialize_worker, _snapshot
from nodefield.training.experimental_learning import _backbone_digest
from nodefield.training.feasibility_exploration import guided_graph_search
from nodefield.experiments.molecular.feasibility_experiment import _nearest_training_errors, _pair_rows, teacher_summary, _json


def _endpoint_worker(job):
    from nodefield.training import experimental_learning_teacher as worker
    model, gate, _ = worker._WORKER_STATE
    query,q,proposal,ga,gb,nearest,seed,budget,guidance=job
    known=[GraphCandidate(ga,proposal),GraphCandidate(gb,proposal)]
    # Start from the closer observed graph; include a neural proposal as an
    # additional candidate when it can be realized. All use the same atoms.
    f=model._score(q,known)
    if f[1]<f[0]:known.reverse()
    generated=model._validate_candidate(model.decoder(proposal),proposal)
    candidates=known+([generated] if generated is not None else [])
    initial,final,feasible,evaluated,_,attempts=guided_graph_search(
        model,q,candidates,guidance=guidance,budget=budget,seed=seed,
        fidelity=lambda cs:model._score(q,cs),candidate_filter=gate)
    initial_ok=bool(initial.violations==0)
    final_ok=bool(final.violations==0 and model.ensure_feasibility().predict([final.candidate.graph])[0])
    # Learn only if a novel hypothesis was realized better than any observed
    # training molecule of matching counts (known population minimum).
    keep=bool(feasible and final_ok and final.fidelity < nearest-1e-6
              and final.cost < initial.cost-1e-6)
    return ExperimentalExample(1,query,q,initial.candidate,final.candidate,
        initial.cost,final.cost,initial.fidelity,final.fidelity,keep,initial_ok,final_ok,
        teacher_attempts=1+attempts,teacher_graph_evaluations=evaluated,readout_evaluations=evaluated,
        feasibility_mode=guidance.mode,initial_violations=initial.violations,final_violations=final.violations,
        initial_fidelity=initial.fidelity,final_fidelity=final.fidelity)


def collect(args,data):
    from joblib.externals.loky import ProcessPoolExecutor
    # Import workers by package name so loky shares the initialized module state.
    from nodefield.experiments.molecular.endpoint_experiments import _endpoint_worker as worker
    model=NodeField.load(args.checkpoint,device='cpu')
    model.domain_adapter.workers=1
    known=np.load(args.output/'training_conditions.npy')
    q_raw=np.concatenate([b.q.numpy() for b in data['replay']])*np.asarray(model.condition_scale)
    q_raw[:,:2]=np.rint(q_raw[:,:2])
    if args.group_inventory=='predicted':
        inv=np.concatenate([b.inventory.numpy() for b in data['replay']]).astype(int)
    else:
        inv=np.stack([np.bincount(b.labels[i,:int(n)].numpy(),minlength=b.inventory.shape[1])
                      for b in data['replay'] for i,n in enumerate(b.node_counts)])
    group=[tuple(np.rint(row[:2]).astype(int))+tuple(types) for row,types in zip(q_raw,inv)]
    if args.panel=="endpoint":
        h=sample_nearby_interpolations(q_raw,args.candidates,groups=group,seed=args.seed+810,
            min_cosine=.35,max_cosine=.93,alphas=(.5,))
        q=np.stack([r.condition for r in h])
        plan=model.planner(q)
        matching=np.array([np.array_equal(v,inv[row.left]) for v,row in zip(plan.inventory,h)])
        nearest=_nearest_training_errors(q,known)
        eligible=np.flatnonzero(matching & np.isfinite(nearest))
        order=eligible[np.argsort(nearest[eligible])[-min(args.queries,len(eligible)):]]
        pairs=[(h[i].left,h[i].right) for i in order]
    else:
        # Condition displacement is transferred to a known anchor. Seed the
        # graph search from that actual anchor, preserving its atom inventory
        # whenever the fitted planner requests exactly that inventory.
        traces=data[args.panel]
        q=np.stack([r[-1] for r in traces])
        plan=model.planner(q)
        nearest=np.asarray(data[args.panel+'_nearest'])
        matching=np.array([np.array_equal(v,inv[row[0]]) for v,row in zip(plan.inventory,traces)])
        eligible=np.flatnonzero(matching & np.isfinite(nearest))
        order=eligible[np.argsort(nearest[eligible])[-min(args.queries,len(eligible)):]]
        pairs=[(traces[i][0],traces[i][0]) for i in order]
    perm=np.random.default_rng(args.seed+811).permutation(len(order))
    order=order[perm];pairs=[pairs[i] for i in perm]
    if not len(order):raise ValueError("No compatible planned anchor inventory")
    q=q[order];nearest=nearest[order]
    graphs=[]
    for b in data['replay']:
        for i,n in enumerate(b.node_counts.numpy()):
            graphs.append(typed_graph(b.labels[i,:n].numpy(),b.adjacency[i,:n,:n].numpy()))
    guidance=FeasibilityGuidance(mode='local',weight=.5,max_fidelity_degradation=0.)
    settings=ExperimentalLearningSettings(feasibility_guidance=guidance,search_budget=args.budget,
        teacher_draws=1,teacher_workers=args.workers,seed=args.seed+100)
    gate=model._resolve_candidate_filter(None,True)
    digest=_backbone_digest(model)
    rows=[]; tick=time.perf_counter(); rng=np.random.default_rng(args.seed+812)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=_initialize_worker,
        initargs=(_snapshot(model,gate,None),),env={k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS",
                                                                  "VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")}) as executor:
        for start in range(0,len(q),32):
            chunk=q[start:start+32]
            proposals=model.propose(chunk,seed=args.seed+start+815)
            jobs=[]
            for j,proposal in enumerate(proposals):
                i=start+j;left,right=pairs[i]
                jobs.append((i,q[i],proposal,graphs[left],graphs[right],float(nearest[i]),
                             int(rng.integers(2**30)),args.budget,guidance))
            rows.extend(replace(r,source_digest=digest) for r in executor.map(worker,jobs))
            print(len(rows),sum(r.accepted for r in rows),'observed-beating discoveries',flush=True)
    report_rows=_pair_rows(rows)
    for r,d in zip(report_rows,nearest):r['nearest_observed_error']=float(d)
    summary=teacher_summary(report_rows)
    summary['nearest_observed_mean']=float(nearest.mean())
    print(summary,'seconds',time.perf_counter()-tick,flush=True)
    tag=args.tag or ('endpoint' if args.panel=='endpoint' else args.panel+'_anchor')
    torch.save(rows,args.output/f'{tag}_local.pt')
    _json(args.output/f'{tag}_local.json',dict(mode='local',panel=args.panel,group_inventory=args.group_inventory,settings=asdict(settings),
          seconds=time.perf_counter()-tick,summary=summary,rows=report_rows))
    # Separate file preserves the original train/validation/test input cache.
    np.save(args.output/f'{tag}_nearest.npy',nearest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=7712)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--queries',type=int,default=384)
    p.add_argument('--candidates',type=int,default=2048)
    p.add_argument('--budget',type=int,default=96)
    p.add_argument('--tag')
    p.add_argument('--group-inventory',choices=('actual','predicted'),default='actual')
    p.add_argument('--panel',choices=('endpoint','displacement_controlled','displacement_pca','displacement_typed','displacement_typed_strict'),default='endpoint')
    args=p.parse_args()
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    torch.set_num_threads(1)
    collect(args,torch.load(args.output/'inputs.pt',weights_only=False))


if __name__=='__main__':main()
