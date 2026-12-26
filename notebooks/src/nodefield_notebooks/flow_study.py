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
        return ConditionalJointSet(**config)
    config.pop("dropout",None)
    return ConditionalFlowSet(**config,flow_steps=flow_steps,flow_solver=solver,prior_mode=prior_mode,velocity_loss=velocity_loss)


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
