"""Conditional node-set flow experiments; separate from production training."""
from dataclasses import replace
import json
import hashlib
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from nodefield import ConditionalFlowSet, ConditionalJointSet, NodeField
from nodefield.contracts import EncodedBatch
from nodefield.generation.joint_set import graph_balanced_mse, project_root_sum
from nodefield.generation.feasibility_repair import FeasibilityRepair
from nodefield.training.node_matching import align_node_sets
from .error_sources import graph_row, match_nodes, heldout_references
from .reconstruction_supervision import saved_split, replay_batches


def _toy_batch(size, generator):
    # Two truly different unordered point sets share precisely the same sum.
    mode=torch.arange(size)%2
    mode=mode[torch.randperm(size,generator=generator)]
    axis=torch.eye(2)[mode]+torch.randn((size,2),generator=generator)*.02
    nodes=torch.stack((axis,-axis),dim=1)
    q=torch.zeros(size,1)
    goal=torch.zeros(size,2)
    n=torch.full((size,),2,dtype=torch.long)
    e=torch.ones(size)
    counts=torch.full((size,1),2.)
    slots=torch.zeros(size,2,dtype=torch.long)
    adj=torch.tensor([[0,1],[1,0]],dtype=torch.long).expand(size,-1,-1)
    return EncodedBatch(q,nodes,slots,adj,n,e,counts,slots,goal=goal,reverse_target=goal)


def _toy_distances(nodes):
    x=(nodes[:,0]-nodes[:,1])/2
    a=np.eye(2)
    d=np.minimum(np.linalg.norm(x[:,None]-a[None],axis=-1),
                 np.linalg.norm(x[:,None]+a[None],axis=-1))/np.sqrt(2)
    mode=d.argmin(1)
    err=d.min(1)
    sign=np.sign(x[np.arange(len(x)),mode])
    return x*sign[:,None],mode,err


def toy_modes(*, steps=1200, batch_size=64, draws=1024, seed=291):
    """A controlled ambiguity example: same q, two equally likely node sets."""
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        models={}
        histories={}
        elapsed={}
        for name in ("regression","flow"):
            torch.manual_seed(seed)
            args=dict(q_dim=1,node_dim=2,local_dim=0,capacity=2,width=48,layers=2,heads=4,
                      n_types=1,context_reconstruction="sum")
            model=ConditionalJointSet(**args,dropout=.08) if name=="regression" else ConditionalFlowSet(**args)
            if name=="flow":
                warm=_toy_batch(1024,torch.Generator().manual_seed(seed))
                model.fit_prior(warm.nodes,warm.mask)
            model.train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            rng=torch.Generator().manual_seed(seed+1)
            losses=[]
            start=perf_counter()
            for _ in tqdm(range(steps),desc=f"Toy {name}"):
                b=_toy_batch(batch_size,rng)
                optimizer.zero_grad(set_to_none=True)
                if name=="regression":
                    z,mask=model(b.q,b.goal,b.node_counts,b.edge_counts,b.inventory,b.slots)
                    x,_,_=align_node_sets(z,b.nodes,b.labels,b.adjacency,b.slots,b.node_counts,0.)
                    loss=graph_balanced_mse(z,x,mask)
                else:
                    loss=model.flow_match(b).loss
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            elapsed[name]=perf_counter()-start
            models[name]=model
            histories[name]=losses
        request=_toy_batch(draws,torch.Generator().manual_seed(seed+3))
        points={}
        rows=[]
        modes=[("regression",None,None), *[("flow",n,solver) for solver,n in
                  (("euler",2),("euler",4),("euler",8),("euler",16),("heun",4),("heun",8))]]
        for name,steps_,solver in modes:
            model=models[name]
            torch.manual_seed(seed+10)
            args=(request.q,request.goal,request.node_counts,request.edge_counts,request.inventory,request.slots)
            with torch.no_grad():
                if name=="regression":
                    model.train()
                    z,mask=model(*args)
                    z=project_root_sum(z+.015*torch.randn_like(z),mask,request.goal,0)
                    label=name
                    nfe=1
                else:
                    model.eval()
                    z,mask=model.sample(*args,steps=steps_,solver=solver)
                    label=f"{solver}-{steps_}"
                    nfe=steps_*(2 if solver=="heun" else 1)
            x,nearest,err=_toy_distances(z.numpy())
            hit=err<.2
            points[label]=x
            rows.append(dict(method=label,nfe=nfe,mean_rmse=float(err.mean()),mode_hit=float(hit.mean()),
                             horizontal=float(((nearest==0)&hit).mean()),vertical=float(((nearest==1)&hit).mean()),
                             train_seconds=elapsed[name]))
        return pd.DataFrame(rows),points,histories
    finally:
        torch.set_num_threads(old_threads)


def _unique_graphs(graphs, *, typed):
    unique=[]
    for graph in graphs:
        if graph is None:
            continue
        if not any(nx.is_isomorphic(graph,old,
                   node_match=(lambda a,b:a["label"]==b["label"]) if typed else None,
                   edge_match=(lambda a,b:a["label"]==b["label"]) if typed else None)
                   for old in unique):
            unique.append(graph)
    return len(unique)


def evaluate_draws(model, references, *, draws, seed):
    """Every raw draw is measured; diversity is request-local and isomorphism exact."""
    adapter=model.domain_adapter
    records=adapter.encode(references)
    refs=[nx.convert_node_labels_to_integers(g) for g in adapter.graphs(references)]
    q=np.stack([r.condition for r in records])
    conditions=np.repeat(q,draws,axis=0)
    plan=model.planner(conditions)
    start=perf_counter()
    proposals=model.propose(conditions,seed=seed)
    proposal_seconds=perf_counter()-start
    decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=1)
    start=perf_counter()
    candidates=decoder.decode_many(proposals)
    decode_seconds=perf_counter()-start
    rows,diversity=[],[]
    for i,(ref,record) in enumerate(zip(refs,records)):
        block=slice(i*draws,(i+1)*draws)
        ps,cs=proposals[block],candidates[block]
        current=[]
        for j,(p,c) in enumerate(zip(ps,cs)):
            k=i*draws+j
            target=(plan.additive_goal if model.context and model.context.mode=="sum" else plan.reverse_target)[k]
            align,rmse=match_nodes(record.nodes,p.nodes)
            current.append(dict(query=i,draw=j,embedding_rmse=rmse,
                                **graph_row(model,ref,record,p,c,align,target)))
        rows.extend(current)
        gs=[c.graph if c is not None else None for c in cs]
        supported=[g for g,r in zip(gs,current) if r["feasible"]]
        valid=[g for g,r in zip(gs,current) if r.get("valid",r.get("exact",False))]
        spreads=[match_nodes(ps[a].nodes,ps[b].nodes)[1] for a in range(draws) for b in range(a+1,draws)]
        diversity.append(dict(query=i,unique_typed=_unique_graphs(gs,typed=True),
                              unique_topology=_unique_graphs(gs,typed=False),
                              unique_feasible_typed=_unique_graphs(supported,typed=True),
                              unique_valid_topology=_unique_graphs(valid,typed=False),
                              embedding_spread=float(np.nanmean(spreads)) if spreads else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(diversity),dict(proposal_seconds=proposal_seconds,decode_seconds=decode_seconds)


def _new_backbone(model, method, seed, *, flow_steps, solver, prior_mode="global",velocity_loss="normalized"):
    torch.manual_seed(seed)
    config=dict(model.backbone.config)
    if method=="regression":
        backbone=ConditionalJointSet(**config)
    else:
        config.pop("dropout",None)
        backbone=ConditionalFlowSet(**config,flow_steps=flow_steps,flow_solver=solver,
                                    prior_mode=prior_mode,velocity_loss=velocity_loss)
    projection=getattr(model.backbone,"condition_projection",None)
    if projection is not None:
        backbone.condition_projection.copy_(projection.to(backbone.condition_projection))
    return backbone


def _record_progress(directory, **values):
    path=Path(directory)/"progress.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values,indent=2))
    tmp.replace(path)


def cached_replay(model,manifest,*,train_limit,batch_size,cache_dir):
    """Share trusted encoded training rows between matched research arms."""
    dataset=manifest["dataset"]
    provenance=dict(model_sha256=manifest.get("model_sha256"),dataset=dataset,
                    train_limit=train_limit,batch_size=batch_size)
    if dataset["domain"]=="molecular":
        stat=Path(dataset["path"]).stat()
        provenance["source_stat"]=[stat.st_size,stat.st_mtime_ns]
    key=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()[:20]
    directory=Path(cache_dir)
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"{dataset['domain']}-{key}.pt"
    if path.exists():
        print("Reuse prepared training batches:",path.name,flush=True)
        batches=torch.load(path,map_location="cpu",weights_only=False)
    else:
        train=saved_split(manifest,split="train",limit=train_limit)
        batches=replay_batches(model,manifest,train,batch_size=batch_size)
        # Atomic write; two matched jobs never read a partially written cache.
        import uuid
        pending=path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        torch.save(batches,pending)
        pending.replace(path)
    return batches,sum(len(b.q) for b in batches)


def run_graph_flow_comparison(run, manifest, *, output_dir, train_limit=12000, validation_limit=64,
                              test_limit=64, steps=1600, draws=4, batch_size=128, seed=291,
                              device="cpu", graph_weight=.035, flow_steps=6, solver="euler",
                              prior_mode="global", methods=("regression","flow"), solver_sweep=True, type_weight=None,
                              velocity_loss="normalized", cache_replay=True):
    """Train matched fields from scratch, keeping the pretrained head/adapter fixed.

    Checkpoints, actual generated-graph measures and training history remain
    separate from the production latest runs. Validation determines solver
    preferences; test compares the prespecified fields.
    """
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    _record_progress(out,stage="prepare")
    base=NodeField.load(run,device=device)
    validation=saved_split(manifest,split="validation",limit=validation_limit)
    test=heldout_references(manifest,limit=test_limit,seed=seed)
    if cache_replay:
        batches,train_count=cached_replay(base,manifest,train_limit=train_limit,batch_size=batch_size,
                                         cache_dir=out.parents[1]/"encoded_flow_replay")
    else:
        train=saved_split(manifest,split="train",limit=train_limit)
        batches=replay_batches(base,manifest,train,batch_size=batch_size)
        train_count=len(train)
    # Diagonal prior statistics are shared across all observations of nodes
    # in the training split and never fitted on validation/test examples.
    prior_rows=torch.cat([b.nodes[b.mask] for b in batches],dim=0)
    tables,diversities,benchmarks,histories=[],[],[],{}
    for method in methods:
        _record_progress(out,stage="train",method=method,train_count=train_count,steps=steps)
        model=NodeField.load(run,device=device)
        model.backbone=_new_backbone(model,method,seed,flow_steps=flow_steps,solver=solver,prior_mode=prior_mode,velocity_loss=velocity_loss).to(device)
        if method=="flow":
            model.backbone.fit_prior(prior_rows[None],torch.ones((1,len(prior_rows)),dtype=torch.bool))
            if prior_mode!="global":
                model.backbone.fit_conditional_prior(batches)
        setting=replace(model.settings.training,head_steps=0,node_steps=steps,graph_weight=graph_weight,
                        seed=seed,patience=None,restore_best=False,feasibility_learning=None,
                        type_weight=model.settings.training.type_weight if type_weight is None else type_weight)
        generation=replace(model.settings.generation,use_feasibility=False,
                           latent_noise=0. if method=="flow" else model.settings.generation.latent_noise)
        model.settings=replace(model.settings,training=setting,generation=generation)
        start=perf_counter()
        histories[method]=model.fit(lambda:(b.to(device) for b in batches),verbose=1)
        train_seconds=perf_counter()-start
        checkpoint=out/f"{method}.pkl"
        model.save(checkpoint)
        pd.DataFrame(histories[method]).to_csv(out/f"{method}_training.csv",index=False)
        _record_progress(out,stage="evaluate",method=method,train_seconds=train_seconds)
        for split,refs in (("validation",validation),("test",test)):
            rows,div,timing=evaluate_draws(model,refs,draws=draws,seed=seed)
            label=method if method=="regression" else f"flow-{prior_mode}-{velocity_loss}-{solver}-{flow_steps}"
            rows["method"],rows["split"]=label,split
            div["method"],div["split"]=label,split
            tables.append(rows)
            diversities.append(div)
            benchmarks.append(dict(method=label,split=split,train_seconds=train_seconds,
                                   parameters=sum(p.numel() for p in model.backbone.parameters()),
                                   nfe=1 if method=="regression" else flow_steps*(2 if solver=="heun" else 1),
                                   **timing))
        if method=="flow" and solver_sweep:
            _record_progress(out,stage="solver_sweep",method=method)
            for selected_solver,selected_steps in (("euler",2),("euler",4),("euler",8),("euler",12),("heun",4)):
                if (selected_solver,selected_steps)==(solver,flow_steps):
                    continue
                _record_progress(out,stage="solver_sweep",method=method,solver=selected_solver,steps=selected_steps)
                model.backbone.set_integration(steps=selected_steps,solver=selected_solver)
                rows,div,timing=evaluate_draws(model,validation,draws=draws,seed=seed)
                label=f"flow-{prior_mode}-{velocity_loss}-{selected_solver}-{selected_steps}"
                rows["method"],rows["split"]=label,"validation"
                div["method"],div["split"]=label,"validation"
                tables.append(rows)
                diversities.append(div)
                benchmarks.append(dict(method=label,split="validation",train_seconds=train_seconds,
                                       parameters=sum(p.numel() for p in model.backbone.parameters()),
                                       nfe=selected_steps*(2 if selected_solver=="heun" else 1),**timing))
        pd.concat(tables,ignore_index=True).to_csv(out/"draws.csv",index=False)
        pd.concat(diversities,ignore_index=True).to_csv(out/"diversity.csv",index=False)
        pd.DataFrame(benchmarks).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete",train_count=train_count,validation_count=len(validation),test_count=len(test))
    return pd.concat(tables,ignore_index=True),pd.concat(diversities,ignore_index=True),pd.DataFrame(benchmarks)


def flow_summary(rows, diversity):
    columns=["embedding_rmse","relative_context_error","head_edge_ap","aligned_edge_f1",
             "exact_typed","exact_topology","feasible","valid","violations","cosine","relative_l2",
             "exact","structural_error"]
    cols=[c for c in columns if c in rows and rows[c].notna().any()]
    by=["method","split"]
    mean=rows.groupby(by,sort=False)[cols].mean()
    lower_metric="relative_l2" if "relative_l2" in cols else "structural_error"
    per_query=rows.groupby(by+["query"],sort=False)
    mean["best_of_draws_error"]=per_query[lower_metric].min().groupby(by,sort=False).mean()
    mean["any_feasible"]=per_query["feasible"].max().groupby(by,sort=False).mean()
    mean["any_exact_topology"]=per_query["exact_topology"].max().groupby(by,sort=False).mean()
    return mean.join(diversity.groupby(by,sort=False).mean().drop(columns=["query"],errors="ignore"))


def run_matched_continuation(run,manifest,*,pilot_dir,output_dir,steps=1600,draws=4,
                             seed=292,query_seed=291,device="cpu",anchor_noise=.5,
                             flow_steps=4,train_limit=12000,batch_size=128):
    """An anchored flow versus equal extra updates of either existing field.

    The regression pilot is frozen inside the anchored source. Its initial
    centers are randomly assigned to particles within type, not serialized.
    All three methods have the same first-stage and additional update count.
    The extra anchor-forward cost is included in measured training/sampling.
    """
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    pilot=Path(pilot_dir)
    _record_progress(out,stage="prepare")
    base=NodeField.load(run,device=device)
    batches,train_count=cached_replay(base,manifest,train_limit=train_limit,batch_size=batch_size,
                                      cache_dir=out.parents[1]/"encoded_flow_replay")
    rows=torch.cat([b.nodes[b.mask] for b in batches])
    validation=saved_split(manifest,split="validation",limit=64)
    test=heldout_references(manifest,limit=64,seed=query_seed)
    tables,diversities,benchmarks=[],[],[]
    for method in ("regression_continued","flow_continued","anchored_flow"):
        checkpoint=pilot/("flow.pkl" if method=="flow_continued" else "regression.pkl")
        model=NodeField.load(checkpoint,device=device)
        if method=="anchored_flow":
            anchor=model.backbone
            field=_new_backbone(model,"flow",seed,flow_steps=flow_steps,solver="euler").to(device)
            field.fit_prior(rows[None],torch.ones((1,len(rows)),dtype=torch.bool))
            field.set_anchor(anchor,noise_scale=anchor_noise)
            model.backbone=field
        elif method=="flow_continued":
            model.backbone.set_integration(steps=flow_steps,solver="euler")
        setting=replace(model.settings.training,head_steps=0,node_steps=steps,
                        seed=seed,patience=None,restore_best=False,feasibility_learning=None)
        model.settings=replace(model.settings,training=setting,
                               generation=replace(model.settings.generation,use_feasibility=False,
                                    latent_noise=.015 if method=="regression_continued" else 0.))
        _record_progress(out,stage="train",method=method,train_count=train_count,steps=steps)
        start=perf_counter()
        history=model.fit(lambda:(b.to(device) for b in batches),verbose=1)
        train_seconds=perf_counter()-start
        model.save(out/f"{method}.pkl")
        pd.DataFrame(history).to_csv(out/f"{method}_training.csv",index=False)
        _record_progress(out,stage="evaluate",method=method,train_seconds=train_seconds)
        for split,refs in (("validation",validation),("test",test)):
            metric,div,timing=evaluate_draws(model,refs,draws=draws,seed=query_seed)
            metric["method"],metric["split"]=method,split
            div["method"],div["split"]=method,split
            tables.append(metric);diversities.append(div)
            benchmarks.append(dict(method=method,split=split,train_seconds=train_seconds,
                trainable_parameters=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
                total_parameters=sum(p.numel() for p in model.backbone.parameters()),
                nfe=1 if method=="regression_continued" else flow_steps+int(method=="anchored_flow"),
                **timing))
        pd.concat(tables,ignore_index=True).to_csv(out/"draws.csv",index=False)
        pd.concat(diversities,ignore_index=True).to_csv(out/"diversity.csv",index=False)
        pd.DataFrame(benchmarks).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete",train_count=train_count)
    return pd.concat(tables,ignore_index=True),pd.concat(diversities,ignore_index=True),pd.DataFrame(benchmarks)


def run_temperature_study(run,manifest,*,anchored_dir,output_dir,device="cpu",
                          validation_limit=48,test_limit=64,draws=4,seed=291):
    """Validation-only sampling budget/temperature selection, then paired test."""
    import time
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    source=Path(anchored_dir)
    # Another notebook may still be producing this exact experimental checkpoint.
    for _ in range(120):
        if (source/"anchored_flow.pkl").exists():break
        time.sleep(2)
    else:
        raise FileNotFoundError(source/"anchored_flow.pkl")
    regression=NodeField.load(source/"regression_continued.pkl",device=device)
    flow=NodeField.load(source/"anchored_flow.pkl",device=device)
    validation=saved_split(manifest,split="validation",limit=validation_limit)
    test=heldout_references(manifest,limit=test_limit,seed=seed)
    records,divs,timing=[],[],[]
    primary="relative_l2" if manifest["dataset"]["domain"]=="molecular" else "structural_error"
    def measure(model,label,split,refs,draw_seed,nfe):
        rows,div,t=evaluate_draws(model,refs,draws=draws,seed=draw_seed)
        rows["method"],rows["split"],rows["seed"]=label,split,draw_seed
        div["method"],div["split"],div["seed"]=label,split,draw_seed
        records.append(rows);divs.append(div)
        timing.append(dict(method=label,split=split,seed=draw_seed,nfe=nfe,**t))
    measure(regression,"regression","validation",validation,seed,1)
    configs={}
    for steps in (2,4):
        for temp in (.25,.5,.75,1.):
            label=f"anchored-{steps}-temp{temp:g}"
            configs[label]=(steps,temp)
            _record_progress(out,stage="validation",method=label)
            flow.backbone.set_integration(steps=steps,solver="euler",temperature=temp)
            measure(flow,label,"validation",validation,seed,steps+1)
            pd.concat(records,ignore_index=True).to_csv(out/"draws.csv",index=False)
            pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
            pd.DataFrame(timing).to_csv(out/"timing.csv",index=False)
    summary=flow_summary(pd.concat(records),pd.concat(divs)).xs("validation",level="split")
    # Predeclared selection rule: among settings with at least the baseline
    # any-feasible rate, minimize best-of-four independent validation error.
    # If none qualifies, use the best error but do not recommend promotion.
    eligible=summary.drop(index="regression")
    qualifies=eligible[eligible.any_feasible>=summary.loc["regression","any_feasible"]]
    if not qualifies.empty:
        eligible=qualifies
    chosen=eligible.sort_values(["best_of_draws_error",primary],kind="stable").index[0]
    steps,temp=configs[chosen]
    flow.backbone.set_integration(steps=steps,solver="euler",temperature=temp)
    flow.save(out/"selected_anchored_flow.pkl")
    for draw_seed in (seed,seed+1):
        _record_progress(out,stage="test",method=chosen,seed=draw_seed)
        measure(regression,"regression",f"test-seed-{draw_seed}",test,draw_seed,1)
        measure(flow,chosen,f"test-seed-{draw_seed}",test,draw_seed,steps+1)
    pd.concat(records,ignore_index=True).to_csv(out/"draws.csv",index=False)
    pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
    pd.DataFrame(timing).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete",chosen=chosen,eligible=not qualifies.empty)
    return pd.concat(records,ignore_index=True),pd.concat(divs,ignore_index=True),pd.DataFrame(timing),chosen


def run_disjoint_artificial(*,output_dir,device,steps=1600,seed=721,workers=8):
    """Fresh condition-disjoint comparison with a larger structural grid."""
    from nodefield import GraphAdapter,MetadataCondition,FeasibilityDecomposition,AbstractStructureNodeEncoder
    from nodefield.domains.artificial.study import artificial_condition,artificial_measurements
    from nodefield.training.prepare import ExperimentConfig,prepare_experiment,write_run_metadata
    from nodefield.settings import TrainingSettings,GenerationSettings
    from abstractgraph.operators import add,neighborhood,cycle,union_of_shortest_paths,degree
    from .artificial_data import artificial_corpus
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    _record_progress(out,stage="construct_corpus")
    corpus=artificial_corpus("custom",cycle_sizes=range(3,7),path_lengths=range(1,5),
        branching_factors=range(2,6),branch_lengths=range(1,5),num_cycles=(1,2),
        train_per_class=12,validation_per_class=1,heldout_per_class=1,
        split="condition-disjoint",seed=seed)
    decomposition=add(neighborhood(radius=1),neighborhood(radius=2),cycle(),
        union_of_shortest_paths(length=(1,4)),degree(value=1),degree(value=2),
        degree(value=(3,2**31-1)),dedup=False)
    adapter=GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
        node_labels=range(9),edge_labels=range(3),node_representation="abstract",
        node_transformer=AbstractStructureNodeEncoder(decomposition_function=decomposition,
                                                      cache_size=512,workers=workers),
        node_scaling="minmax",feedback="learned",node_inventory="auto",edge_inventory="auto",
        feasibility_decompositions=(FeasibilityDecomposition("structural_fragments",decomposition),),
        feasibility_unlabeled=True,feasibility_cache_unlabeled=True,workers=workers,
        evaluator=artificial_measurements)
    config=ExperimentConfig("disjoint-flow",capacity=corpus.provenance["max_nodes"],
        embedding_dim=32,width=128,layers=3,heads=4,batch_size=128,
        representation_examples=2048,reverse_steps=400,context_mode="nonlinear",
        cache_encoded=True,device=device,seed=seed,
        training=TrainingSettings(head_steps=1000,node_steps=steps,seed=seed,graph_weight=.035,reverse_weight=.005),
        generation=GenerationSettings(draws=1,seed=seed,latent_noise=.015))
    _record_progress(out,stage="prepare",train_count=corpus.provenance["train_count"])
    base,batches=prepare_experiment(adapter,corpus,config,verbose=1)
    validation=list(corpus.validation())[:64]
    test=list(corpus.heldout())[:64]
    _record_progress(out,stage="fit_head_and_regression",train_count=corpus.provenance["train_count"])
    start=perf_counter()
    history=base.fit(batches,feasibility_examples=corpus.train(),verbose=1)
    train_seconds=perf_counter()-start
    saved=out/"base"
    saved.mkdir(exist_ok=True)
    base.save(saved/"model.pkl")
    write_run_metadata(saved,config,history,corpus.provenance,train_seconds)
    host_batches=[b.to("cpu") for b in batches()]
    prior_rows=torch.cat([b.nodes[b.mask] for b in host_batches])
    tables,divs,benchmarks=[],[],[]
    def measure(model,name,elapsed,nfe):
        _record_progress(out,stage="evaluate",method=name,train_seconds=elapsed)
        for split,refs in (("validation",validation),("test",test)):
            rows,div,timing=evaluate_draws(model,refs,draws=4,seed=291)
            rows["method"],rows["split"]=name,split
            div["method"],div["split"]=name,split
            tables.append(rows);divs.append(div)
            benchmarks.append(dict(method=name,split=split,train_seconds=elapsed,nfe=nfe,**timing))
        pd.concat(tables,ignore_index=True).to_csv(out/"draws.csv",index=False)
        pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
        pd.DataFrame(benchmarks).to_csv(out/"timing.csv",index=False)
    measure(base,"regression",train_seconds,1)
    for method in ("typed_flow","regression_continued","anchored_flow"):
        _record_progress(out,stage="train",method=method)
        model=NodeField.load(saved,device=device)
        if method!="regression_continued":
            anchor=model.backbone
            field=_new_backbone(model,"flow",seed+1,flow_steps=4,solver="euler",
                                prior_mode="typed_conditional" if method=="typed_flow" else "global",
                                velocity_loss="raw").to(device)
            field.fit_prior(prior_rows[None],torch.ones((1,len(prior_rows)),dtype=torch.bool))
            if method=="typed_flow":field.fit_conditional_prior(host_batches)
            else:field.set_anchor(anchor,noise_scale=.35)
            model.backbone=field
        model.settings=replace(model.settings,training=replace(model.settings.training,head_steps=0,
            node_steps=steps,seed=seed+1,feasibility_learning=None,patience=None,restore_best=False),
            generation=replace(model.settings.generation,use_feasibility=False,
                               latent_noise=.015 if method=="regression_continued" else 0.))
        start=perf_counter()
        h=model.fit(lambda:(b.to(device) for b in host_batches),verbose=1)
        elapsed=perf_counter()-start
        model.save(out/f"{method}.pkl")
        pd.DataFrame(h).to_csv(out/f"{method}_training.csv",index=False)
        measure(model,method,elapsed,1 if method=="regression_continued" else 5 if method=="anchored_flow" else 4)
    _record_progress(out,stage="complete",train_count=corpus.provenance["train_count"],
                     test_classes=len(corpus.provenance["heldout_classes"]))
    return pd.concat(tables,ignore_index=True),pd.concat(divs,ignore_index=True),pd.DataFrame(benchmarks),corpus.provenance



def run_head_adaptation(run,manifest,*,anchored_dir,output_dir,device,
                        train_limit=4096,steps=800,seed=291):
    """Freeze the field, adapt just its head to generated versus true rows."""
    from nodefield.training.head_adaptation import sampled_head_batches,mixed_head_batches
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    base=NodeField.load(run,device=device)
    _record_progress(out,stage="prepare")
    # Slice the full replay consistently if available; keep max training
    # instances identical for all head-only arms.
    full,count=cached_replay(base,manifest,train_limit=12000,batch_size=128,
                             cache_dir=out.parents[1]/"encoded_flow_replay")
    batches=full[:max(1,(train_limit+127)//128)]
    validation=saved_split(manifest,split="validation",limit=64)
    test=heldout_references(manifest,limit=64,seed=seed)
    tables,divs,timings=[],[],[]
    for field in ("regression_continued","anchored_flow"):
        path=Path(anchored_dir)/f"{field}.pkl"
        original=NodeField.load(path,device=device)
        _record_progress(out,stage="cache_generated_nodes",field=field)
        generated=sampled_head_batches(original,batches,seed=seed,verbose=1)
        for arm in ("original","true_only","mixed"):
            label=f"{field}-{arm}"
            model=NodeField.load(path,device=device)
            start=perf_counter()
            if arm!="original":
                setting=replace(model.settings.training,head_steps=steps,node_steps=0,seed=seed,
                                learning_rate=2e-4,feasibility_learning=None,patience=None,restore_best=False)
                model.settings=replace(model.settings,training=setting,
                                       generation=replace(model.settings.generation,use_feasibility=False))
                factory=(lambda: (b.to(device) for b in batches)) if arm=="true_only" else (
                         lambda: (b.to(device) for b in mixed_head_batches(batches,generated,.5)))
                _record_progress(out,stage="train",method=label,steps=steps)
                history=model.fit(factory,verbose=1)
                pd.DataFrame(history).to_csv(out/f"{label}_training.csv",index=False)
                model.save(out/f"{label}.pkl")
            seconds=perf_counter()-start
            for split,refs in (("validation",validation),("test",test)):
                _record_progress(out,stage="evaluate",method=label,split=split)
                metrics,div,timing=evaluate_draws(model,refs,draws=4,seed=seed)
                metrics["method"],metrics["split"]=label,split
                div["method"],div["split"]=label,split
                tables.append(metrics);divs.append(div)
                timings.append(dict(method=label,split=split,head_training_seconds=seconds,**timing))
            pd.concat(tables,ignore_index=True).to_csv(out/"draws.csv",index=False)
            pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
            pd.DataFrame(timings).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete",training_graphs=sum(len(b.q) for b in batches))
    return pd.concat(tables,ignore_index=True),pd.concat(divs,ignore_index=True),pd.DataFrame(timings)


def run_sampling_study(run,manifest,*,source_dir,selected_path,output_dir,device,
                       references=8,n_samples=4,max_attempts=32,repair_budget=48,seed=291,regression_path=None):
    """Compare the actual accepted-sampling pipeline at the same hard caps."""
    from nodefield.training.prepare import evaluate_candidates
    from .molecular_data import reference_metrics
    import time
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    selected=Path(selected_path)
    for _ in range(180):
        if selected.exists():break
        time.sleep(2)
    else:raise FileNotFoundError(selected)
    refs=heldout_references(manifest,limit=references,seed=seed)
    rows=[];examples={}
    for method,path in (("regression",Path(regression_path) if regression_path is not None else Path(source_dir)/"regression_continued.pkl"),("anchored",selected)):
        model=NodeField.load(path,device=device)
        for i,ref in enumerate(refs):
            _record_progress(out,stage="sample",method=method,query=i,total=len(refs))
            q=model.domain_adapter.conditions([ref])[0]
            start=perf_counter()
            result=model.generate_samples(q,n_samples=n_samples,max_attempts=max_attempts,
                use_feasibility=True,deduplicate=True,feasibility_repair_budget=repair_budget,
                repair_workers=4,seed=seed+i,verbose=0)
            seconds=perf_counter()-start
            metrics=evaluate_candidates(model.domain_adapter,np.repeat(q[None],len(result.candidates),axis=0),
                                        result.candidates,seconds)
            key="relative_l2" if manifest["dataset"]["domain"]=="molecular" else "structural_error"
            errors=[r[key] for r in metrics["rows"] if r[key] is not None]
            valid=sum(bool(r.get("valid",r.get("exact",False))) for r in metrics["rows"])
            rows.append(dict(method=method,query=i,seconds=seconds,returned=len(result.candidates),
                             independently_valid=valid,mean_error=float(np.mean(errors)) if errors else np.nan,
                             best_error=min(errors) if errors else np.nan,
                             **{k:v for k,v in result.statistics.items() if k!="returned"}))
            if i<2:
                if manifest["dataset"]["domain"]=="molecular":
                    reference_metrics(ref,metrics,seed+i)
                    for row in metrics["rows"]:row["violations"]=0
                examples[(i,method)]=metrics
            pd.DataFrame(rows).to_csv(out/"sampling.csv",index=False)
    _record_progress(out,stage="complete",references=len(refs))
    return pd.DataFrame(rows),examples,refs


def render_sample_comparison(domain,examples,refs,index=0):
    """Display the fixed reference and both matched samplers' actual outputs."""
    from .reporting import _render_artificial,evaluation_graph,show_conditioned_molecules
    from IPython.display import display
    if domain=="molecular":
        for method in ("regression","anchored"):
            metrics=examples.get((index,method))
            if metrics is not None:
                print(method)
                rows=metrics["rows"]
                if rows:display(show_conditioned_molecules(metrics,n_cols=5))
                else:print("No accepted samples at this budget.")
    else:
        graphs=[refs[index]];titles=["Reference"]
        for method in ("regression","anchored"):
            metrics=examples.get((index,method),{})
            for row in metrics.get("rows",[]):
                graphs.append(evaluation_graph(row))
                titles.append(f"{method}\nerror={row['structural_error']}")
        display(_render_artificial(graphs,titles,n_cols=5))


def run_narrow_anchor(run,manifest,*,pilot_dir,output_dir,device,steps=1600,
                      noise_scale=.2,seed=292,query_seed=291):
    """Public API experiment: same learned anchor, narrower stochastic source."""
    from dataclasses import replace
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    _record_progress(out,stage="prepare")
    base=NodeField.load(run,device=device)
    batches,count=cached_replay(base,manifest,train_limit=12000,batch_size=128,
                                cache_dir=out.parents[1]/"encoded_flow_replay")
    model=NodeField.load(Path(pilot_dir)/"regression.pkl",device=device)
    model.settings=replace(model.settings,training=replace(model.settings.training,seed=seed))
    _record_progress(out,stage="train",steps=steps,train_count=count)
    start=perf_counter()
    history=model.fit_flow(lambda:(b.to(device) for b in batches),node_steps=steps,flow_steps=4,
                           anchor_noise=noise_scale,prior_examples=count,verbose=1)
    elapsed=perf_counter()-start
    pd.DataFrame(history).to_csv(out/"training.csv",index=False)
    model.save(out/"flow.pkl")
    tables,divs,timing=[],[],[]
    for split,refs in (("validation",saved_split(manifest,split="validation",limit=64)),
                       ("test",heldout_references(manifest,limit=64,seed=query_seed))):
        _record_progress(out,stage="evaluate",split=split,train_seconds=elapsed)
        rows,div,t=evaluate_draws(model,refs,draws=4,seed=query_seed)
        label=f"anchored-noise{noise_scale:g}"
        rows["method"],rows["split"]=label,split
        div["method"],div["split"]=label,split
        tables.append(rows);divs.append(div)
        timing.append(dict(method=label,split=split,train_seconds=elapsed,**t))
    pd.concat(tables,ignore_index=True).to_csv(out/"draws.csv",index=False)
    pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
    pd.DataFrame(timing).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete",train_count=count)
    return pd.concat(tables,ignore_index=True),pd.concat(divs,ignore_index=True),pd.DataFrame(timing)


def evaluate_selected_adapted(run,manifest,*,root,domain,device,seed=291,steps=800):
    """Confirm the validation-selected flow and matched mixed-head control."""
    root=Path(root)
    out=root/"conditional_flow_selected_head"/domain
    out.mkdir(parents=True,exist_ok=True)
    src=root/"conditional_flow_head_adaptation"/domain
    import time
    for _ in range(120):
        if (src/"regression_continued-mixed.pkl").exists():break
        time.sleep(2)
    else:raise FileNotFoundError(src/"regression_continued-mixed.pkl")
    regression=NodeField.load(src/"regression_continued-mixed.pkl",device=device)
    if domain=="molecular":
        # The validation-selected molecular temperature/steps match the
        # already adapted anchor; no extra optimization is given to one arm.
        flow=NodeField.load(src/"anchored_flow-mixed.pkl",device=device)
    else:
        path=root/"conditional_flow_temperature"/domain/"selected_anchored_flow.pkl"
        flow=NodeField.load(path,device=device)
        base=NodeField.load(run,device=device)
        batches,_=cached_replay(base,manifest,train_limit=12000,batch_size=128,
                                cache_dir=root/"encoded_flow_replay")
        _record_progress(out,stage="adapt_selected_head",steps=steps)
        start=perf_counter()
        history=flow.fit_head_on_samples(lambda:iter(batches),steps=steps,generated_fraction=.5,
                                          max_examples=4096,seed=seed,verbose=1)
        pd.DataFrame(history).to_csv(out/"head_training.csv",index=False)
        (out/"head_training_seconds.txt").write_text(str(perf_counter()-start))
    flow.save(out/"selected_flow.pkl")
    tables,divs,timings=[],[],[]
    validation=saved_split(manifest,split="validation",limit=64)
    test=heldout_references(manifest,limit=64,seed=seed)
    for method,model in (("regression_mixed_head",regression),("selected_flow_mixed_head",flow)):
        for split,refs,draw_seed in (("validation",validation,seed),
                                    ("test-seed-291",test,seed),("test-seed-292",test,seed+1)):
            _record_progress(out,stage="evaluate",method=method,split=split)
            rows,div,timing=evaluate_draws(model,refs,draws=4,seed=draw_seed)
            rows["method"],rows["split"]=method,split
            div["method"],div["split"]=method,split
            tables.append(rows);divs.append(div)
            timings.append(dict(method=method,split=split,**timing))
        pd.concat(tables,ignore_index=True).to_csv(out/"draws.csv",index=False)
        pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
        pd.DataFrame(timings).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete")
    return pd.concat(tables,ignore_index=True),pd.concat(divs,ignore_index=True),pd.DataFrame(timings)


def adapt_disjoint_heads(*,source_dir,output_dir,device,steps=800,seed=291):
    """Test decoder robustness on the genuinely unseen-condition split."""
    from .reporting import read_manifest
    source=Path(source_dir)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    manifest=read_manifest(source/"base")
    base=NodeField.load(source/"base",device=device)
    _record_progress(out,stage="prepare")
    batches,count=cached_replay(base,manifest,train_limit=12000,batch_size=128,
                                cache_dir=out.parent/"encoded_flow_replay")
    validation=saved_split(manifest,split="validation",limit=64)
    test=heldout_references(manifest,limit=64,seed=seed)
    records,divs,timings=[],[],[]
    for name in ("regression_continued","anchored_flow"):
        model=NodeField.load(source/f"{name}.pkl",device=device)
        _record_progress(out,stage="adapt",method=name,train_count=count)
        start=perf_counter()
        history=model.fit_head_on_samples(lambda:iter(batches),steps=steps,max_examples=count,
                                         generated_fraction=.5,seed=seed,verbose=1)
        elapsed=perf_counter()-start
        model.save(out/f"{name}.pkl")
        pd.DataFrame(history).to_csv(out/f"{name}_head_training.csv",index=False)
        for split,refs in (("validation",validation),("test",test)):
            _record_progress(out,stage="evaluate",method=name,split=split)
            rows,div,t=evaluate_draws(model,refs,draws=4,seed=seed)
            label=name+"-mixed_head"
            rows["method"],rows["split"]=label,split
            div["method"],div["split"]=label,split
            records.append(rows);divs.append(div)
            timings.append(dict(method=label,split=split,head_adaptation_seconds=elapsed,**t))
        pd.concat(records,ignore_index=True).to_csv(out/"draws.csv",index=False)
        pd.concat(divs,ignore_index=True).to_csv(out/"diversity.csv",index=False)
        pd.DataFrame(timings).to_csv(out/"timing.csv",index=False)
    _record_progress(out,stage="complete",train_count=count)
    return pd.concat(records,ignore_index=True),pd.concat(divs,ignore_index=True),pd.DataFrame(timings)


def paired_bootstrap(rows,baseline,candidate,metrics,*,clusters=None,split_prefix="test",
                     seed=291,repetitions=10000):
    """Paired reference bootstrap, optionally clustering whole condition classes."""
    rows=rows[rows.split.str.startswith(split_prefix)]
    per=rows.groupby(["method","query"])[metrics].mean()
    a,b=per.loc[candidate],per.loc[baseline]
    if not a.index.equals(b.index):
        raise ValueError("Paired comparison needs the same held-out queries")
    differences=a-b
    if clusters is not None:
        differences["cluster"]=[clusters[i] for i in differences.index]
        differences=differences.groupby("cluster")[metrics].mean()
    v=differences.to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError("Bootstrap metrics require finite per-query values")
    rng=np.random.default_rng(seed)
    means=v[rng.integers(len(v),size=(repetitions,len(v)))].mean(1)
    bounds=np.percentile(means,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(metric=metrics,difference=v.mean(0),lower=bounds[0],
                             upper=bounds[1],clusters=len(v)))
