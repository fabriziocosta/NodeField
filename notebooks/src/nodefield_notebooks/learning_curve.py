"""Matched data, neural capacity, and training-effort curves."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .abstract_anchor_study import summary


def arm_table(arms):
    """Collect completed, explicitly named arms; never substitute a missing run."""
    rows=[]
    for name,arm in arms.items():
        arm=Path(arm)
        if not (arm/'metrics.json').exists():continue
        frame=summary(arm.parent)
        item=frame.loc[frame.variant==arm.name].iloc[0].to_dict()
        config=json.loads((arm/'config.json').read_text())
        item.update(experiment=name,arm=str(arm),width=config.get('field_width') or config['width'],layers=config.get('field_layers') or config['layers'],
                    head_width=config['width'],head_layers=max(1,config['layers']-1),
                    condition_projection_dim=config.get('field_condition_dim') or item['condition_dim'],
                    reverse_weight=config['training'].get('reverse_weight',0.),
                    restore_best=config['training'].get('restore_best',False),
                    neural_seconds=item['anchor_seconds']+item['flow_seconds']+item['adapt_seconds'],
                    flow_batch_passes=item['flow_updates']*config['batch_size']/item['train_count'],
                    point_batch_passes=item['anchor_updates']*config['batch_size']/item['train_count'])
        rows.append(item)
    return pd.DataFrame(rows)


def power_slope(arms, metric, *, replicates=2500, seed=837):
    """Descriptive no-floor log-log slope with paired query bootstrap.

    The data size sweep must have identical references, architecture, update
    schedule, and metric units. The bootstrap measures query uncertainty, not
    seed or hyperparameter variation; no extrapolation is justified.
    """
    inputs=[]
    for size,path in sorted(arms.items()):
        p=Path(path)/'test_draws.csv'
        if not p.exists():continue
        t=pd.read_csv(p).groupby('query')[metric].mean()
        if metric=='valid':t=1-t
        inputs.append((int(size),t))
    if len(inputs)<3:return None
    data=pd.concat([t.rename(n) for n,t in inputs],axis=1,join='inner').dropna()
    if data.empty or (data.mean(0)<=0).any():return None
    x=np.log(np.asarray(data.columns,dtype=float));x-=x.mean()
    def slope(means):return -np.sum(x*np.log(np.maximum(means,1e-9)),axis=-1)/np.sum(x*x)
    y=data.to_numpy()
    point=float(slope(y.mean(0)))
    rng=np.random.default_rng(seed)
    index=rng.integers(len(y),size=(replicates,len(y)))
    boot=slope(y[index].mean(1))
    lower,upper=np.quantile(boot,[.025,.975])
    return dict(metric='invalid_rate' if metric=='valid' else metric,alpha=point,
                lower=float(lower),upper=float(upper),sizes=list(map(int,data.columns)),queries=len(data),
                model='error ~ N^(-alpha), no fitted floor')


def learning_history(arms, filename, *, stage='node'):
    records=[]
    for name,arm in arms.items():
        p=Path(arm)/filename
        if not p.exists():continue
        data=pd.read_csv(p)
        data=data[data.stage==stage].copy()
        data['experiment']=name
        records.append(data)
    return pd.concat(records,ignore_index=True) if records else pd.DataFrame()


def generate_checkpoint_curve(arm, output, *, checkpoints=(0,400,800,1600,2400),
                              rollout_weight=0., seed=2741, device='mps',
                              fidelity_margin=.025, validation_draws=3, workers=3,
                              learning_rate=None,graph_weight=None,cosine_decay=False,teacher_real_steps=0):
    """Select training duration on actual held-out *validation* graphs.

    The decoder head is frozen, so this isolates the node field. Every
    checkpoint has fixed random validation proposals; RDKit is reported
    only. Select by Boolean learned support, then unsupported count, then
    realized condition error, subject to the starting validation fidelity
    plus a predeclared margin. Report baseline, selected and final test
    checkpoints on separate references exactly once.
    """
    from dataclasses import replace
    from time import perf_counter
    import torch
    from tqdm.auto import tqdm
    from nodefield import NodeField
    from nodefield.training.loss import joint_training_loss
    from .abstract_anchor_refinement import _study_data
    from .reconstruction_supervision import replay_batches
    from .flow_study import evaluate_draws

    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,train,val,test=_study_data(arm)
    if protocol['domain']!='molecular':
        raise ValueError('This study uses an independently observable molecular condition')
    model=NodeField.load(arm/'model.pkl',device=device)
    model.domain_adapter.workers=workers
    batches=replay_batches(model,manifest,train,batch_size=128)
    decoder_head=model.head
    teacher_seconds=0.
    if teacher_real_steps:
        # A clean learned structural observer is fitted on real node
        # embeddings only. The adapted inference head remains unchanged
        # and is used for every generation validation/test measurement.
        from nodefield.reconstruction.typed_graph_head import TypedGraphHead
        torch.manual_seed(seed-7)
        teacher=TypedGraphHead(model.domain_adapter.node_dim,model.domain_adapter.condition_dim,
            hidden_dim=decoder_head.node.out_features,layers=len(decoder_head.transformer.layers),
            heads=decoder_head.transformer.layers[0].self_attn.num_heads,max_degree=decoder_head.max_degree,
            n_labels=decoder_head.n_labels,n_edge_types=decoder_head.n_edge_types,
            pair_distance_weight=getattr(decoder_head,"pair_distance_weight",0.),
            max_pair_distance=getattr(decoder_head,"max_pair_distance",6)).to(device)
        model.head=teacher
        original_settings=model.settings
        model.settings=replace(original_settings,training=replace(original_settings.training,
            head_steps=teacher_real_steps,node_steps=0,seed=seed-7,patience=None,
            restore_best=True,validation_interval=200,feasibility_learning=None))
        vb=replay_batches(model,manifest,val,batch_size=128)
        started=perf_counter()
        history=model.fit(lambda:(b.to(device) for b in batches),
                          validation_batches=lambda:(b.to(device) for b in vb),verbose=1)
        teacher_seconds=perf_counter()-started
        pd.DataFrame(history).to_csv(output/'teacher_training.csv',index=False)
        model.settings=original_settings
    learner_head=model.head
    settings=replace(model.settings.training,head_steps=0,node_steps=max(checkpoints),
        seed=seed,patience=None,restore_best=False,feasibility_learning=None,
        rollout_weight=rollout_weight,rollout_steps=2,
        learning_rate=model.settings.training.learning_rate if learning_rate is None else learning_rate,
        graph_weight=model.settings.training.graph_weight if graph_weight is None else graph_weight)
    model.settings=replace(model.settings,training=settings)
    model.head.eval().requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.backbone.parameters() if p.requires_grad],
                                lr=settings.learning_rate)
    def copy_weights():
        return {k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()}
    initial=copy_weights()
    best=initial
    best_key=None
    best_step=0
    baseline_error=None
    scheduler=(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(checkpoints),eta_min=settings.learning_rate*.1) if cosine_decay else None)
    rows=[]
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    order=iter(rng.permutation(len(batches)))
    train_seconds=0.
    def inspect(step):
        nonlocal best,best_step,best_key,baseline_error
        # Proposal generation seeds the Torch RNG; it must not change
        # subsequent training draws or make the interval alter the objective.
        cpu_rng=torch.get_rng_state()
        accelerator_rng=torch.mps.get_rng_state() if model.device.type=='mps' else None
        start=perf_counter()
        try:
            model.head=decoder_head
            table,div,timing=evaluate_draws(model,val,draws=validation_draws,seed=seed+20)
        finally:
            model.head=learner_head
            torch.set_rng_state(cpu_rng)
            if accelerator_rng is not None:torch.mps.set_rng_state(accelerator_rng)
        group=table.groupby('query')
        row=dict(step=step,train_seconds=train_seconds,validation_seconds=perf_counter()-start,
            relative_l2=float(group.relative_l2.mean().mean()),valid=float(group.valid.mean().mean()),
            feasible=float(group.feasible.mean().mean()),violations=float(group.violations.mean().mean()),
            unique_typed=float(div.unique_typed.mean()),**timing)
        if step==0:baseline_error=row['relative_l2']
        row['eligible']=bool(row['relative_l2']<=baseline_error+fidelity_margin)
        key=(-row['feasible'],row['violations'],row['relative_l2'])
        if row['eligible'] and (best_key is None or key<best_key):
            best=copy_weights();best_key=key;best_step=step
        rows.append(row)
        table.to_csv(output/f'validation_step{step}.csv',index=False)
        pd.DataFrame(rows).to_csv(output/'curve.csv',index=False)
        print('Validation generation',row,flush=True)
        model.backbone.train();model.head.eval()
    inspect(0)
    with tqdm(total=max(checkpoints),desc=f'Free-running field curve {rollout_weight:g}',unit='step') as bar:
        for step in range(1,max(checkpoints)+1):
            try:i=next(order)
            except StopIteration:
                order=iter(rng.permutation(len(batches)));i=next(order)
            start=perf_counter()
            batch=batches[i].to(device)
            optimizer.zero_grad(set_to_none=True)
            result=joint_training_loss(model.backbone,model.head,batch,settings=settings,
                                       context=model.context,head_transform=model.head_transform)
            result.total.backward()
            torch.nn.utils.clip_grad_norm_(model.backbone.parameters(),settings.gradient_clip)
            optimizer.step()
            if scheduler is not None:scheduler.step()
            if model.device.type=='mps':torch.mps.synchronize()
            train_seconds+=perf_counter()-start
            bar.update()
            if step%50==0:bar.set_postfix(loss=f'{float(result.total.detach()):.4f}')
            if step in checkpoints:inspect(step)
    final=copy_weights()
    model.head=decoder_head
    test_rows=[]
    for name,weights,step in (('initial',initial,0),('selected',best,best_step),('final',final,max(checkpoints))):
        model.backbone.load_state_dict(weights)
        table,div,timing=evaluate_draws(model,test,draws=3,seed=seed+40)
        table.to_csv(output/f'test_{name}.csv',index=False)
        group=table.groupby('query')
        test_rows.append(dict(checkpoint=name,step=step,**{k:float(group[k].mean().mean())
                  for k in ('relative_l2','valid','feasible','violations')},unique_typed=float(div.unique_typed.mean())))
    model.backbone.load_state_dict(best)
    model.head.requires_grad_(True)
    model.save(output/'model.pkl')
    (output/'selected.json').write_text(json.dumps(dict(initial=str(arm.resolve()),selected_step=best_step,
        validation_fidelity_margin=fidelity_margin,rollout_weight=rollout_weight,seed=seed,
        learning_rate=settings.learning_rate,graph_weight=settings.graph_weight,cosine_decay=cosine_decay,
        teacher_real_steps=teacher_real_steps,teacher_seconds=teacher_seconds,
        train_count=len(train),validation_count=len(val),test_count=len(test)),indent=2))
    pd.DataFrame(test_rows).to_csv(output/'test.csv',index=False)
    return pd.DataFrame(rows),pd.DataFrame(test_rows)


def sampling_geometry_sweep(arm,output,*,settings=((4,"euler",1.),(4,"euler",.25),
        (4,"euler",.5),(4,"euler",.75),(8,"euler",1.),(8,"euler",.5),
        (4,"heun",1.),(4,"heun",.5),(16,"euler",1.),(8,"heun",.5)),
        device='cpu',seed=3121,validation_draws=2,fidelity_margin=.025):
    """Separate integration/numerical error and noise from trained capacity.

    Select only on validation. Hold model, request and seed fixed. The
    support-first setting is constrained by baseline validation fidelity;
    the fidelity-first setting cannot reduce validation support. Report
    diversity and runtime so low temperature is not mistaken for free gain.
    """
    from time import perf_counter
    from nodefield import NodeField
    from .abstract_anchor_refinement import _study_data
    from .flow_study import evaluate_draws
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    _,_,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/'model.pkl',device=device)
    def measure(config,split,refs,draws):
        steps,solver,temp=config
        model.backbone.set_integration(steps=steps,solver=solver,temperature=temp)
        table,div,t=evaluate_draws(model,refs,draws=draws,seed=seed if split=='validation' else seed+1)
        label=f'{solver}-{steps}-temp{temp:g}'
        table.to_csv(output/f'{split}_{label}.csv',index=False)
        g=table.groupby('query')
        return dict(label=label,steps=steps,solver=solver,temperature=temp,
            nfe=steps*(2 if solver=='heun' else 1),**{k:float(g[k].mean().mean()) for k in
            ('relative_l2','valid','feasible','violations')},unique_typed=float(div.unique_typed.mean()),**t)
    results=[]
    for conf in settings:
        row=measure(conf,'validation',val,validation_draws);results.append(row)
        pd.DataFrame(results).to_csv(output/'validation.csv',index=False)
        print(arm.name,row,flush=True)
    validation=pd.DataFrame(results)
    baseline=validation.iloc[0]
    support=validation[validation.relative_l2<=baseline.relative_l2+fidelity_margin].sort_values(
        ['feasible','violations','relative_l2','nfe'],ascending=[False,True,True,True]).iloc[0]
    fidelity=validation[validation.feasible>=baseline.feasible].sort_values(
        ['relative_l2','violations','nfe'],ascending=True).iloc[0]
    chosen=tuple(dict.fromkeys((baseline.label,support.label,fidelity.label)))
    tests=[]
    for label in chosen:
        setting=validation.loc[validation.label==label].iloc[0]
        tests.append(measure((int(setting.steps),setting.solver,float(setting.temperature)),'test',test,3))
    pd.DataFrame(tests).to_csv(output/'test.csv',index=False)
    model.backbone.set_integration(steps=int(support.steps),solver=support.solver,temperature=float(support.temperature))
    model.save(output/'selected_model.pkl')
    (output/'selected.json').write_text(json.dumps(dict(arm=str(arm.resolve()),baseline=baseline.label,
        support_first=support.label,fidelity_first=fidelity.label,seed=seed,margin=fidelity_margin),indent=2))
    return validation,pd.DataFrame(tests)


def sampled_head_draw_curve(arm,output,*,draw_counts=(1,4),steps=400,seed=6389,device='mps'):
    """Same frozen field and decoder starting point; vary unique sampled nodes."""
    from dataclasses import replace
    from time import perf_counter
    import torch
    from nodefield import NodeField
    from .abstract_anchor_refinement import _study_data
    from .reconstruction_supervision import replay_batches
    from .flow_study import evaluate_draws
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,manifest,train,val,test=_study_data(arm)
    initial=NodeField.load(arm/'model.pkl',device='cpu')
    real=replay_batches(initial,manifest,train,batch_size=128)
    validation=replay_batches(initial,manifest,val,batch_size=128)
    results=[]
    for draws in draw_counts:
        path=output/f'draws_{draws}';path.mkdir(exist_ok=True)
        model=NodeField.load(arm/'model.pkl',device=device)
        model.settings=replace(model.settings,training=replace(model.settings.training,
            restore_best=True,patience=None,validation_interval=100))
        start=perf_counter()
        history=model.fit_head_on_samples(lambda:(b.to(device) for b in real),
             steps=steps,generated_fraction=.5,max_examples=2048,seed=seed,
             validation_batches=lambda:(b.to(device) for b in validation),sample_draws=draws,verbose=1)
        elapsed=perf_counter()-start
        pd.DataFrame(history).to_csv(path/'head_training.csv',index=False)
        row=dict(sample_draws=draws,steps=steps,seconds=elapsed)
        for split,refs,n in (('validation',val,2),('test',test,3)):
            t,d,_=evaluate_draws(model,refs,draws=n,seed=protocol['seed']+10)
            t.to_csv(path/f'{split}_draws.csv',index=False)
            means=t.groupby('query')
            row.update({f'{split}_{k}':float(means[k].mean().mean()) for k in ('valid','feasible','relative_l2','violations')})
        model.save(path/'model.pkl')
        (path/'metrics.json').write_text(json.dumps(row,indent=2))
        results.append(row)
        pd.DataFrame(results).to_csv(output/'summary.csv',index=False)
        print(row,flush=True)
        if device=='mps':torch.mps.empty_cache()
    return pd.DataFrame(results)
