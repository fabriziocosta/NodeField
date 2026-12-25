"""Matched comparison of feasibility guidance and experimental-learning replay.

Uses training-scaffold neighbor interpolations for experiments and independent
validation/test scaffold endpoints. Run stages separately for safe resumption.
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

from nodefield import NodeField, ExperimentalLearningSettings, FeasibilityGuidance
from nodefield.training.experimental_learning_teacher import _teacher_examples
from nodefield.training.experimental_learning import _backbone_digest
from nodefield.experiments.molecular.reflective_arc_study import prepare_inputs


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def prepare(args):
    model, replay, validation, train, val, test, manifest = prepare_inputs(
        args.checkpoint, train_count=args.replay_count, teacher_queries=args.queries,
        val_count=256, test_count=1200, test_queries=args.test_queries, seed=args.seed,
    )
    torch.save(dict(replay=replay, validation=validation, train=train, val=val,
                    test=test, manifest=manifest), args.output / 'inputs.pt')
    print('replay', sum(len(x.q) for x in replay), 'train', len(train), 'val', len(val),
          'test', len(test), 'feasibility fit', model.ensure_feasibility().training_count, flush=True)


def config(args, mode, *, fraction=.75, lr=1e-4, steps=160):
    guidance = None if mode == 'real' else FeasibilityGuidance(
        mode=mode, weight=args.weight, max_fidelity_degradation=args.fidelity_degradation,
        lookahead=args.lookahead, parents=args.parents,
    )
    return ExperimentalLearningSettings(
        rounds=1, teacher_draws=args.draws, search_budget=args.budget,
        teacher_workers=args.workers, seed=args.seed+100, batch_size=32,
        feasibility_guidance=guidance, replay_fraction=fraction,
        learning_rate=lr, steps_per_round=steps, restore_best=False,
        local_preference_weight=args.local_preference if mode != "real" else 0.,
        achieved_fraction=getattr(args,"achieved_fraction",0.) if mode != "real" else 0.,
    )


def _pair_rows(rows):
    return [dict(query=int(r.query), decoded=r.initial is not None,
                 accepted=bool(r.accepted), initial_feasible=bool(r.initial_feasible),
                 final_feasible=bool(r.final_feasible),
                 initial_violations=r.initial_violations, final_violations=r.final_violations,
                 initial_fidelity=r.initial_fidelity, final_fidelity=r.final_fidelity,
                 initial_error=r.initial_error, final_error=r.final_error,
                 attempts=r.teacher_attempts, evaluations=r.teacher_graph_evaluations)
            for r in rows]


def teacher_summary(rows):
    pair = [x for x in rows if x['decoded']]
    feasible = [x for x in pair if x['final_feasible']]
    def mean(data, key):
        v = [r[key] for r in data if r[key] is not None]
        return float(np.mean(v)) if v else None
    return dict(requested=len(rows), decoded=len(pair),
                baseline_feasible=sum(r['initial_feasible'] for r in pair),
                final_feasible=len(feasible), accepted=sum(r['accepted'] for r in pair),
                baseline_violations=mean(pair, 'initial_violations'),
                final_violations=mean(pair, 'final_violations'),
                baseline_fidelity=mean(pair, 'initial_fidelity'),
                final_fidelity=mean(pair, 'final_fidelity'),
                feasible_fidelity=mean(feasible, 'final_fidelity'),
                evaluations=sum(r['evaluations'] for r in pair),
                attempts=sum(r['attempts'] for r in pair))


def collect(args, inputs):
    model = NodeField.load(args.checkpoint, device='cpu')
    model.domain_adapter.workers = 1
    model.ensure_feasibility()
    gate = model._resolve_candidate_filter(None, True)
    digest = _backbone_digest(model)
    q = np.stack([row[-1] for row in inputs[args.panel][:args.limit]])
    for mode in args.modes.split(','):
        cfg = config(args, mode)
        tick = time.perf_counter()
        # The 52-draw control shares the four initial draw streams with the
        # search policies. Subsequent batch seed blocks remain disjoint.
        stride=4 if args.tag=="testsample" else None
        examples = _teacher_examples(model, q, cfg, 1, gate, None, 1, draw_seed_stride=stride)
        examples = [replace(r, source_digest=digest) for r in examples]
        elapsed = time.perf_counter()-tick
        rows = _pair_rows(examples)
        summary = teacher_summary(rows)
        # The archive includes exact actual graphs and original request.
        key = f'{args.tag}_{mode}'
        torch.save(examples, args.output / f'{key}.pt')
        _json(args.output / f'{key}.json', dict(mode=mode, settings=asdict(cfg),
              panel=args.panel, summary=summary, seconds=elapsed, rows=rows))
        print(key, summary, 'secs', round(elapsed,1), flush=True)


@torch.no_grad()
def evaluate(model, panel, *, seed, draws, batch_size=32, proposal_transform=None):
    """Use single matched proposal pool for hard-valid and strict outputs."""
    from nodefield.domains.molecular.adapter import canonical_molecular_identity
    q = np.stack([r[-1] for r in panel])
    domains = model.domain_adapter
    estimator = model.ensure_feasibility()
    rows = []
    for start in range(0, len(q), batch_size):
        queries = q[start:start+batch_size]
        pools = [[] for _ in queries]
        for draw in range(draws):
            proposals = model.propose(queries, seed=seed+start*draws+draw)
            if proposal_transform is not None:
                proposals = proposal_transform(model, proposals)
            for i, p in enumerate(proposals):
                c = model._validate_candidate(model.decoder(p), p)
                if c is not None:
                    pools[i].append(c)
        for i, (target, pool) in enumerate(zip(queries, pools)):
            if not pool:
                rows.append(dict(query=start+i, decoded=0, feasible=0, best_cosine=0.,
                                 strict_cosine=0., violations=None, first_violations=None,
                                 min_violations=None, first_cosine=0., strict=False,
                                 smiles=None, strict_smiles=None, distinct=0))
                continue
            gs = [c.graph for c in pool]
            actual = domains.descriptor(gs)
            cosine = (actual @ target / np.maximum(1e-12,
                       np.linalg.norm(actual,axis=1)*np.linalg.norm(target)))
            v = np.array([a.sum() for a in estimator.node_violations(gs)])
            best = int(cosine.argmax())
            good = np.flatnonzero(v == 0)
            strict = int(good[cosine[good].argmax()]) if len(good) else None
            keys = [canonical_molecular_identity(g) for g in gs]
            rows.append(dict(query=start+i, decoded=len(pool), feasible=len(good),
                best_cosine=float(cosine[best]), strict_cosine=float(cosine[strict]) if strict is not None else 0.,
                violations=float(v[best]), first_violations=float(v[0]), min_violations=float(v.min()),
                first_cosine=float(cosine[0]), strict=strict is not None,
                smiles=keys[best], strict_smiles=keys[strict] if strict is not None else None,
                distinct=len(set(keys))))
    return rows


def evaluation_summary(rows):
    def avg(key):
        vals=[x[key] for x in rows if x[key] is not None]
        return float(np.mean(vals)) if vals else None
    return dict(requested=len(rows), strict=sum(x['strict'] for x in rows),
                raw_feasible=sum(x['feasible'] for x in rows),
                raw_decoded=sum(x['decoded'] for x in rows),
                all_strict_cosine=avg('strict_cosine'), hard_cosine=avg('best_cosine'),
                first_cosine=avg('first_cosine'), mean_first_violations=avg('first_violations'),
                mean_best_violations=avg('violations'), mean_min_violations=avg('min_violations'),
                mean_distinct=avg('distinct'))


def evaluate_arm(args, inputs, model, name, *, panels=('val', 'test'), proposal_transform=None):
    model.to('cpu')
    model.domain_adapter.workers = 1
    reports = {}
    for panel in panels:
        for offset in (0, 1):
            if panel == 'val' and offset >= args.val_seeds:
                continue
            start = time.perf_counter()
            rows = evaluate(model, inputs[panel], seed=args.seed+500+offset*1000, draws=args.eval_draws, proposal_transform=proposal_transform)
            summary=evaluation_summary(rows)
            reports[f'{panel}-{offset}']=dict(summary=summary, rows=rows, seconds=time.perf_counter()-start)
            print(name,panel,offset,summary,flush=True)
    return reports


def fit(args, inputs):
    replay, validation = inputs['replay'], inputs['validation']
    panels = ('val', 'test') if args.test else ('val',)
    for arm in args.modes.split(','):
        model = NodeField.load(args.checkpoint, device='cpu')
        model.domain_adapter.workers = 1
        if arm == 'baseline':
            name='baseline'
            reports=evaluate_arm(args, inputs, model, name, panels=panels)
            _json(args.output/f'{name}_eval.json',dict(reports=reports))
            continue
        if arm=='real':
            mode='real'
            examples=None
            q=np.stack([r[-1] for r in inputs['train']])
            fraction=1.
        else:
            mode=arm
            examples=torch.load(args.output/f'{args.tag}_{mode}.pt',weights_only=False)
            q=np.stack([r.condition for r in examples])
            fraction=args.fraction
        cfg=config(args, mode, fraction=fraction, lr=args.lr, steps=args.steps)
        name=f'{arm}_{args.steps}_{int(args.fraction*100)}_{args.lr:g}'
        if args.local_preference: name += f'_localpref{args.local_preference:g}'
        if args.achieved_fraction: name += f'_achieved{args.achieved_fraction:g}'
        model.to(args.train_device)
        tick = time.perf_counter()
        report=model.learn_from_experiments(q, lambda: iter(replay),
            validation_batches=lambda:iter(validation), settings=cfg,
            cached_examples=examples, use_feasibility=True, verbose=1,
            condition_observer=model.domain_adapter.descriptor if cfg.achieved_fraction else None)
        train_seconds=time.perf_counter()-tick
        model.save(args.output/f'{name}.pkl')
        reports=evaluate_arm(args,inputs,model,name,panels=panels)
        _json(args.output/f'{name}_eval.json',dict(settings=asdict(cfg),train_seconds=train_seconds,
               statistics=report.statistics,rounds=[asdict(r) for r in report.rounds],reports=reports))


def calibrate(args, inputs):
    """Check real held-out support and recover training identity for novelty."""
    from nodefield.domains.molecular.study import molecular_corpus
    from nodefield.domains.molecular.features import typed_graph
    provenance = inputs['manifest']['dataset']
    corpus = molecular_corpus(provenance['path'],
        train_count=provenance['train_count'], heldout_count=256, validation_count=256,
        seed=provenance['seed'], min_size=provenance['min_size'], max_size=provenance['max_size'],
        validation_fraction=provenance['validation_fraction'], streaming=True)
    model=NodeField.load(args.checkpoint,device='cpu')
    estimator=model.ensure_feasibility()
    train_keys=sorted({r.smiles for r in corpus.train()})
    _json(args.output/'training_identities.json',train_keys)
    panels={}
    for name, factory in (('val',corpus.validation),('test',corpus.heldout)):
        graphs=[typed_graph(r.atoms,r.adjacency) for r in factory()]
        counts=np.array([x.sum() for x in estimator.node_violations(graphs)])
        gates=estimator.predict(graphs)
        if not np.array_equal(gates,counts==0):
            raise RuntimeError("Per-node support diagnostic disagrees with Boolean gate")
        panels[name]=dict(requested=len(graphs),feasible=int(gates.sum()),
                          mean_violations=float(counts.mean()))
    _json(args.output/'calibration.json',dict(training_unique=len(train_keys),panels=panels))
    print('calibration',panels,'training unique',len(train_keys),flush=True)


def extend_panels(args, inputs):
    """Predefine larger validation and untouched held-out query panels."""
    from nodefield.domains.molecular.study import molecular_corpus
    from nodefield.experiments.molecular.reflective_arc_study import nearby_arcs
    p=inputs['manifest']['dataset']
    corpus=molecular_corpus(p['path'],train_count=2,heldout_count=1200,validation_count=256,
        seed=p['seed'], min_size=p['min_size'],max_size=p['max_size'],
        validation_fraction=p['validation_fraction'],streaming=True)
    model=NodeField.load(args.checkpoint,device='cpu')
    model.domain_adapter.workers=2
    val=list(corpus.validation()); test=list(corpus.heldout())
    panels={'val':nearby_arcs(model.domain_adapter.conditions(val),args.val_queries,args.seed+2),
            'test':nearby_arcs(model.domain_adapter.conditions(test),args.test_queries,args.seed+3)}
    for key, rows in panels.items():
        old=inputs[key]
        print(key,len(old),'→',len(rows),'identical prefix',
              sum(np.array_equal(a[-1],b[-1]) for a,b in zip(old,rows)),flush=True)
        inputs[key]=rows
    # Atomic replace, so running teacher collection can use its existing copy.
    path=args.output/'inputs.pt'
    tmp=path.with_suffix('.next')
    torch.save(inputs,tmp)
    tmp.replace(path)


def fit_grid(args, inputs):
    """Matched student-only ablations after one common cache re-verification.

    All arms start from the same checkpoint, use identical teacher graphs,
    real replay batches, and validation requests. No held-out query is used.
    """
    from nodefield.training.experimental_learning_teacher import _reuse_teachers
    from nodefield.training.experimental_learning_student import encode_teacher_batch, _fit_student, _batch_to
    from nodefield.training.experimental_learning_alignment import align_teacher_targets
    mode=args.modes
    teacher_path=args.output/f'{args.tag}_{mode}.pt'
    teacher_records=torch.load(teacher_path,weights_only=False)
    q=np.stack([r.condition for r in teacher_records])
    source=NodeField.load(args.checkpoint,device='cpu')
    source.domain_adapter.workers=1
    digest=_backbone_digest(source)
    if any(r.source_digest != digest for r in teacher_records if r.accepted):
        raise ValueError("Teacher cache is from a different generator")
    tick=time.perf_counter()
    base=config(args,mode,fraction=.75,lr=1e-4,steps=240)
    gate=source._resolve_candidate_filter(None,True)
    verified=_reuse_teachers(source,q,teacher_records,base,gate,None)
    accepted=[r for r in verified if r.accepted]
    if args.teacher_filter == 'beats_observed':
        key='train_nearest' if args.tag=='teacher' else args.tag+'_nearest'
        nearest=inputs[key]
        accepted=[r for r in accepted if r.final_fidelity < nearest[r.query]-1e-6]
    elif args.teacher_filter == 'novel':
        from nodefield.domains.molecular.adapter import canonical_molecular_identity
        known=set(json.loads((args.output/'training_identities.json').read_text()))
        accepted=[r for r in accepted if canonical_molecular_identity(r.final.graph) not in known]
    if len(accepted)<8:
        print("Too few verified examples for this student comparison",len(accepted),flush=True)
        return
    positive=encode_teacher_batch(source,accepted)
    negative=encode_teacher_batch(source,accepted,initial=True)
    risk=np.zeros(tuple(negative.labels.shape),dtype=np.float32)
    for i, v in enumerate(source.ensure_feasibility().node_violations([r.initial.graph for r in accepted])):
        risk[i,:len(v)]=v.sum(1)
    risk=torch.as_tensor(risk)
    cache_seconds=time.perf_counter()-tick
    print("verified encoded cache",len(accepted),"seconds",round(cache_seconds,2),flush=True)
    variants={
        "plain240":base,
        "light240":replace(base,replay_fraction=.9,learning_rate=5e-5),
        "strong240":replace(base,replay_fraction=.5),
        "long600":replace(base,steps_per_round=600),
        "localpref025":replace(base,local_preference_weight=.25),
        "localpref075":replace(base,local_preference_weight=.75),
        "aligned":replace(base,teacher_alignment_steps=8),
        "aligned_localpref":replace(base,teacher_alignment_steps=8,local_preference_weight=.25),
        "globalpref025":replace(base,preference_weight=.25),
        "hindsight":base,
        "mixed_hindsight":base,
        "hindsight_aligned":replace(base,teacher_alignment_steps=8),
    }
    if args.grid_variants:
        variants={k:variants[k] for k in args.grid_variants.split(',')}
    hindsight={}
    if any('hindsight' in arm for arm in variants):
        actual=source.domain_adapter.descriptor([r.final.graph for r in accepted])
        # Research-only relabeling: the experimental outcome is still selected
        # at the original intended condition; this control trains on what
        # was actually achieved instead of a fractional, approximate target.
        all_actual=[replace(r,condition=np.asarray(q,dtype=np.float32)) for r,q in zip(accepted,actual)]
        hindsight['hindsight']=encode_teacher_batch(source,all_actual)
        hindsight['hindsight_aligned']=hindsight['hindsight']
        choose=np.random.default_rng(args.seed+433).random(len(accepted))<.5
        hindsight['mixed_hindsight']=encode_teacher_batch(
            source,[a if keep else r for a,r,keep in zip(all_actual,accepted,choose)])
    for arm,cfg in variants.items():
        prefix='' if args.tag=='teacher' else args.tag+'_'
        name=f'{prefix}{mode}_grid_{arm}'
        if args.teacher_filter!='all':name+=f'_{args.teacher_filter}'
        if (args.output/f'{name}_eval.json').exists():
            continue
        model=NodeField.load(args.checkpoint,device=args.train_device)
        model.domain_adapter.workers=1
        frozen=[module for module in (model.head,model.context,model.head_transform)
                if isinstance(module,torch.nn.Module)]
        flags=[(p,p.requires_grad) for m in frozen for p in m.parameters()]
        for module in frozen:
            module.eval().requires_grad_(False)
        pos=_batch_to(hindsight.get(arm,positive),model.device)
        neg=_batch_to(negative,model.device) if 'hindsight' not in arm else None
        target,alignment=align_teacher_targets(model,pos,cfg)
        start=time.perf_counter()
        history,before,after,best,restored=_fit_student(
            model,target,neg,lambda:iter(inputs['replay']),lambda:iter(inputs['validation']),
            cfg,1,1,preference_positive=pos if alignment is not None else None,
            negative_weights=risk)
        train_seconds=time.perf_counter()-start
        for parameter,flag in flags:
            parameter.requires_grad_(flag)
        model.save(args.output/f'{name}.pkl')
        result=evaluate_arm(args,inputs,model,name,panels=('val',))
        _json(args.output/f'{name}_eval.json',dict(settings=asdict(cfg),cache_seconds=cache_seconds,
              train_seconds=train_seconds,teacher_count=len(accepted),steps=len(history),
              validation_loss_before=before,validation_loss_after=after,
              alignment=None if alignment is None else asdict(alignment),reports=result))


def _nearest_training_errors(requests, observed):
    """Nearest equal-size observed graph descriptor; block computation."""
    target=np.asarray(requests,dtype=np.float32)
    observed=np.asarray(observed,dtype=np.float32)
    result=np.empty(len(target),dtype=np.float32)
    groups={}
    for i,row in enumerate(target):
        groups.setdefault(tuple(np.rint(row[:2]).astype(int)),[]).append(i)
    counts=np.rint(observed[:,:2]).astype(int)
    for key, ids in groups.items():
        pool=observed[np.all(counts==key,axis=1)]
        if not len(pool):
            result[ids]=np.inf
            continue
        norm=np.sum(pool*pool,axis=1)
        for start in range(0,len(ids),128):
            ix=ids[start:start+128]; query=target[ix]
            qnorm=np.sum(query*query,axis=1)
            dist=np.maximum(0,qnorm[:,None]+norm[None]-2*query@pool.T)
            result[ix]=dist.min(1)/np.maximum(qnorm,1e-12)
    return result


def gap_hypotheses(args, inputs):
    """Choose unobserved midpoint hypotheses with room to beat real observations."""
    from itertools import islice
    from nodefield.domains.molecular.study import molecular_corpus
    from nodefield import sample_nearby_interpolations
    source=NodeField.load(args.checkpoint,device='cpu')
    source.domain_adapter.workers=1
    cache=args.output/'training_conditions.npy'
    if cache.exists():
        known=np.load(cache)
    else:
        p=inputs['manifest']['dataset']
        corpus=molecular_corpus(p['path'],train_count=p['train_count'],heldout_count=1,
            validation_count=1,seed=p['seed'],min_size=p['min_size'],max_size=p['max_size'],
            validation_fraction=p['validation_fraction'],streaming=True)
        stream=iter(corpus.train());parts=[]; n=0
        while batch:=list(islice(stream,2048)):
            parts.append(source.domain_adapter.conditions(batch));n+=len(batch)
            print('observed descriptor coverage',n,flush=True)
        known=np.concatenate(parts)
        np.save(cache,known)
    raw=np.concatenate([b.q.numpy() for b in inputs['replay']])*np.asarray(source.condition_scale)
    raw[:,:2]=np.rint(raw[:,:2])
    old=np.stack([r[-1] for r in inputs['train']])
    old_gap=_nearest_training_errors(old,known)
    h=sample_nearby_interpolations(raw,args.gap_candidates,seed=args.seed+454,
        groups=[tuple(r[:2].astype(int)) for r in raw],
        min_cosine=.35,max_cosine=.76,alphas=(.5,))
    q=np.stack([r.condition for r in h])
    gap=_nearest_training_errors(q,known)
    # Prefer the most unexplored midpoint states, without accessing any
    # validation or held-out feedback. Reject impossible group mismatch.
    finite=np.flatnonzero(np.isfinite(gap))
    ix=finite[np.argsort(gap[finite])[-min(args.gap_queries,len(finite)):]]
    ix=np.random.default_rng(args.seed+455).permutation(ix)
    inputs['gap']=[(h[i].left,h[i].right,h[i].alpha,h[i].condition) for i in ix]
    inputs['gap_nearest']=gap[ix]
    inputs['train_nearest']=old_gap
    p=args.output/'inputs.pt'; tmp=p.with_suffix('.next')
    torch.save(inputs,tmp);tmp.replace(p)
    summary=dict(known_count=len(known),near_mean=float(old_gap.mean()),
                 near_median=float(np.median(old_gap)),gap_mean=float(gap[ix].mean()),
                 gap_median=float(np.median(gap[ix])),gap_min=float(gap[ix].min()),
                 gap_max=float(gap[ix].max()),gap_queries=len(ix))
    _json(args.output/'gap_hypotheses.json',summary)
    print(summary,flush=True)


def displacement_hypotheses(args,inputs):
    """MIMIC-style local transformation transfer in raw NSPPK coordinates."""
    from nodefield import sample_neighbor_displacements
    model=NodeField.load(args.checkpoint,device='cpu')
    known=np.load(args.output/'training_conditions.npy')
    raw=np.concatenate([b.q.numpy() for b in inputs['replay']])*np.asarray(model.condition_scale)
    raw[:,:2]=np.rint(raw[:,:2])
    groups=[tuple(r[:2].astype(int)) for r in raw]
    controlled=args.displacement_policy=='controlled'
    hs=sample_neighbor_displacements(raw,args.gap_candidates,groups=groups,
        neighbors=12 if controlled else 24,seed=args.seed+950,min_cosine=.55,max_cosine=.995,
        scales=(.25,.5,.75,1.) if controlled else (.5,1.,1.5),
        mutual=True,projector=lambda q:np.maximum(q,0))
    q=np.stack([h.condition for h in hs]);gap=_nearest_training_errors(q,known)
    # Select high novelty among local transformations, with a bounded clipping
    # distortion. Compared with interpolation, the vectors need not lie on
    # the segment joining a pair of observations.
    clip=np.array([h.projection_error for h in hs])
    valid=np.flatnonzero(np.isfinite(gap)&(clip<=(.3 if controlled else .5)))
    if len(valid)<args.gap_queries:
        valid=np.flatnonzero(np.isfinite(gap))
    if controlled:
        # A moderate gap, not maximum extrapolation: prefer less projection
        # distortion and a nearest-observed discrepancy the generator might reach.
        score=np.abs(gap[valid]-.15)+.15*clip[valid]
        ix=valid[np.argsort(score)[:min(args.gap_queries,len(valid))]]
    else:
        ix=valid[np.argsort(gap[valid])[-min(args.gap_queries,len(valid)):]]
    ix=np.random.default_rng(args.seed+951).permutation(ix)
    # The experiment runner uses the last tuple element as the raw condition.
    panel='displacement_controlled' if controlled else 'displacement'
    inputs[panel]=[(hs[i].anchor,hs[i].source,hs[i].destination,
                             hs[i].scale,hs[i].condition) for i in ix]
    inputs[panel+'_nearest']=gap[ix]
    p=args.output/'inputs.pt';tmp=p.with_suffix('.displacement.next')
    torch.save(inputs,tmp);tmp.replace(p)
    _json(args.output/f'{panel}_hypotheses.json',dict(policy=args.displacement_policy,
        candidates=len(hs),selected=len(ix),mean_projection_error=float(clip[ix].mean()),
        mean_nearest_error=float(gap[ix].mean()),median_nearest_error=float(np.median(gap[ix])),
        min_nearest_error=float(gap[ix].min()),max_nearest_error=float(gap[ix].max()),
        traces=[dict(anchor=hs[i].anchor,source=hs[i].source,destination=hs[i].destination,
                     scale=hs[i].scale,projection_error=hs[i].projection_error,
                     nearest_error=float(gap[i])) for i in ix]))
    print('Displacement hypotheses',len(ix),'mean nearest gap',float(gap[ix].mean()),
          'projection distortion',float(clip[ix].mean()),flush=True)


def pca_displacement_hypotheses(args,inputs):
    """MIMIC displacement in a fitted low-dimensional geometry, with anchor residual."""
    from sklearn.decomposition import PCA
    from nodefield import sample_neighbor_displacements
    model=NodeField.load(args.checkpoint,device='cpu')
    known=np.load(args.output/'training_conditions.npy',mmap_mode='r')
    raw=np.concatenate([b.q.numpy() for b in inputs['replay']])*np.asarray(model.condition_scale)
    raw[:,:2]=np.rint(raw[:,:2])
    pca=PCA(n_components=64,svd_solver='randomized',random_state=args.seed)
    latent=pca.fit_transform(raw[:,2:])
    hs=sample_neighbor_displacements(latent,args.gap_candidates,neighbors=24,
        groups=[tuple(r[:2].astype(int)) for r in raw],seed=args.seed+970,
        min_cosine=0.,max_cosine=.995,scales=(.5,1.,1.5),mutual=True)
    candidates=[];clips=[]
    for h in hs:
        delta=(h.condition-latent[h.anchor]) @ pca.components_
        proposal=raw[h.anchor].copy();proposal[2:]+=delta
        clipped=np.maximum(proposal,0)
        clips.append(float(np.linalg.norm(clipped-proposal)/max(1e-12,np.linalg.norm(delta))))
        candidates.append(clipped)
    q=np.stack(candidates);clips=np.asarray(clips);gap=_nearest_training_errors(q,known)
    valid=np.flatnonzero(np.isfinite(gap))
    score=np.abs(gap[valid]-.15)+.15*clips[valid]
    ix=valid[np.argsort(score)[:min(args.gap_queries,len(valid))]]
    ix=np.random.default_rng(args.seed+971).permutation(ix)
    panel='displacement_pca'
    inputs[panel]=[(hs[i].anchor,hs[i].source,hs[i].destination,hs[i].scale,q[i]) for i in ix]
    inputs[panel+'_nearest']=gap[ix]
    path=args.output/'inputs.pt';tmp=path.with_suffix('.pca.next')
    torch.save(inputs,tmp);tmp.replace(path)
    _json(args.output/f'{panel}_hypotheses.json',dict(
        pca_dimensions=64,explained_variance=float(pca.explained_variance_ratio_.sum()),
        mean_nearest_error=float(gap[ix].mean()),median_nearest_error=float(np.median(gap[ix])),
        mean_projection_error=float(clips[ix].mean()),selected=len(ix)))
    print(panel,len(ix),'mean gap',float(gap[ix].mean()),'projection error',float(clips[ix].mean()),flush=True)


def typed_displacement_hypotheses(args,inputs):
    """Transfer a local direction between exactly inventory-compatible anchors."""
    from nodefield import sample_neighbor_displacements
    model=NodeField.load(args.checkpoint,device='cpu')
    known=np.load(args.output/'training_conditions.npy',mmap_mode='r')
    raw=np.concatenate([b.q.numpy() for b in inputs['replay']])*np.asarray(model.condition_scale)
    raw[:,:2]=np.rint(raw[:,:2])
    if args.typed_inventory=='predicted':
        inv=np.concatenate([b.inventory.numpy() for b in inputs['replay']]).astype(int)
    else:
        inv=np.stack([np.bincount(b.labels[i,:int(n)].numpy(),minlength=b.inventory.shape[1])
                      for b in inputs["replay"] for i,n in enumerate(b.node_counts)])
    groups=[tuple(row[:2].astype(int))+tuple(v) for row,v in zip(raw,inv)]
    hs=sample_neighbor_displacements(raw,args.gap_candidates,groups=groups,
        neighbors=16,seed=args.seed+990,min_cosine=.4,max_cosine=.995,
        scales=(.5,.75,1.),mutual=True,projector=lambda q:np.maximum(q,0))
    q=np.stack([h.condition for h in hs])
    plan=model.planner(q);gap=_nearest_training_errors(q,known)
    clip=np.array([h.projection_error for h in hs])
    match=np.array([np.array_equal(row,inv[h.anchor]) for row,h in zip(plan.inventory,hs)])
    valid=np.flatnonzero(match&np.isfinite(gap))
    if not len(valid):raise ValueError("No typed-displacement hypotheses match predicted inventory")
    score=np.abs(gap[valid]-.13)+.15*clip[valid]
    ix=valid[np.argsort(score)[:min(args.gap_queries,len(valid))]]
    panel='displacement_typed_strict' if args.typed_inventory=='actual' else 'displacement_typed'
    inputs[panel]=[(hs[i].anchor,hs[i].source,hs[i].destination,hs[i].scale,q[i]) for i in ix]
    inputs[panel+'_nearest']=gap[ix]
    path=args.output/'inputs.pt';tmp=path.with_suffix('.typed.next')
    torch.save(inputs,tmp);tmp.replace(path)
    result=dict(selected=len(ix),compatible=len(valid),mean_nearest_error=float(gap[ix].mean()),
                mean_projection_error=float(clip[ix].mean()))
    _json(args.output/f'{panel}_hypotheses.json',result)
    print(panel,result,flush=True)


def observed_test(args,inputs):
    """Non-regression on real scaffold-held-out molecular conditions."""
    from nodefield.domains.molecular.study import molecular_corpus
    p=inputs['manifest']['dataset']
    corpus=molecular_corpus(p['path'],train_count=2,heldout_count=args.observed_queries,validation_count=1,
        seed=p['seed'],min_size=p['min_size'],max_size=p['max_size'],
        validation_fraction=p['validation_fraction'],streaming=True)
    model=NodeField.load(args.model or args.checkpoint,device='cpu')
    model.domain_adapter.workers=1
    q=model.domain_adapter.conditions(list(corpus.heldout()))
    observed=[(i,i,0.,row) for i,row in enumerate(q)]
    reports=evaluate_arm(args,{'test':observed},model,args.name,panels=('test',))
    _json(args.output/f'{args.name}_realconditions_final.json',dict(panel_type='observed_conditions',reports=reports))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','collect','fit','evaluate','calibrate','extend_panels','grid','gap_hypotheses','displacement_hypotheses','pca_displacement_hypotheses','typed_displacement_hypotheses','observed_test'))
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=7712)
    parser.add_argument('--replay-count',type=int,default=4096)
    parser.add_argument('--queries',type=int,default=768)
    parser.add_argument('--test-queries',type=int,default=128)
    parser.add_argument('--val-queries',type=int,default=96)
    parser.add_argument('--val-seeds',type=int,default=2)
    parser.add_argument('--limit',type=int,default=768)
    parser.add_argument('--budget',type=int,default=64)
    parser.add_argument('--draws',type=int,default=4)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--weight',type=float,default=.5)
    parser.add_argument('--fidelity-degradation',type=float,default=.025)
    parser.add_argument('--lookahead',type=int,default=12)
    parser.add_argument('--parents',type=int,default=3)
    parser.add_argument('--panel',choices=('train','val','test','gap','displacement','displacement_controlled','displacement_pca'),default='train')
    parser.add_argument('--tag',default='teacher')
    parser.add_argument('--modes',default='gate,count,local')
    parser.add_argument('--steps',type=int,default=160)
    parser.add_argument('--fraction',type=float,default=.75)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--local-preference',type=float,default=0.)
    parser.add_argument('--achieved-fraction',type=float,default=0.)
    parser.add_argument('--grid-variants')
    parser.add_argument('--teacher-filter',choices=('all','novel','beats_observed'),default='all')
    parser.add_argument('--gap-candidates',type=int,default=1536)
    parser.add_argument('--displacement-policy',choices=('wide','controlled'),default='wide')
    parser.add_argument('--typed-inventory',choices=('actual','predicted'),default='actual')
    parser.add_argument('--gap-queries',type=int,default=384)
    parser.add_argument('--train-device',default='mps')
    parser.add_argument('--eval-draws',type=int,default=4)
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--observed-queries',type=int,default=128)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--name',default='selected')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    torch.set_num_threads(1)
    if args.stage=='prepare':
        prepare(args)
    else:
        data=torch.load(args.output/'inputs.pt',weights_only=False)
        if args.stage == 'observed_test':
            observed_test(args,data)
        elif args.stage == 'typed_displacement_hypotheses':
            typed_displacement_hypotheses(args,data)
        elif args.stage == 'pca_displacement_hypotheses':
            pca_displacement_hypotheses(args,data)
        elif args.stage == 'displacement_hypotheses':
            displacement_hypotheses(args,data)
        elif args.stage == 'gap_hypotheses':
            gap_hypotheses(args,data)
        elif args.stage == 'grid':
            fit_grid(args,data)
        elif args.stage == 'extend_panels':
            extend_panels(args,data)
        elif args.stage == 'calibrate':
            calibrate(args,data)
        elif args.stage == 'evaluate':
            model = NodeField.load(args.model or args.checkpoint, device='cpu')
            report = evaluate_arm(args, data, model, args.name,
                                  panels=('test',) if args.test else ('val',))
            _json(args.output / f"{args.name}_{'final' if args.test else 'val'}.json", dict(reports=report))
        else:
            (collect if args.stage=='collect' else fit)(args,data)


if __name__=='__main__':
    main()
