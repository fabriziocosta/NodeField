"""Matched continuation experiments using existing frozen representations."""
from dataclasses import replace
from itertools import islice
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from nodefield import NodeField
from nodefield.training.prepare import ExperimentConfig, _batch
from nodefield.training.loss import joint_training_loss
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .error_sources import graph_row, match_nodes, heldout_references


def saved_split(manifest, *, split, limit):
    """Recreate the original train/validation stream from its manifest."""
    data = manifest["dataset"]
    if split not in ("train","validation"):
        raise ValueError("Use train or validation")
    if data["domain"] == "molecular":
        from .molecular_data import _cases
        return list(_cases(data["path"], min(limit,data[f"{split}_count"]), False,
                           data["seed"], data["min_size"], data["max_size"],
                           validation=split=="validation",
                           validation_fraction=data["validation_fraction"]))
    from .artificial_data import _examples
    from nodefield.domains.artificial.grammar import ArtificialCondition
    classes = [ArtificialCondition.from_vector(q) for q in data[f"{split}_classes"]]
    count = min(limit,data[f"{split}_count"])
    per_class = (count + len(classes)-1)//len(classes)
    return list(_examples(classes,per_class,data["seed"]+(3 if split=="validation" else 0),
                          data["condition_width"],limit=count))


def replay_batches(model, manifest, examples, *, batch_size=128):
    """Reuse the saved coordinate system; never fit a new representation."""
    config = ExperimentConfig("reconstruction-supervision",capacity=model.backbone.capacity,
                              batch_size=batch_size,context_mode=manifest["config"]["context_mode"],
                              device="cpu")
    batches = []
    for start in tqdm(range(0,len(examples),batch_size),desc="Prepare fixed replay batches"):
        batch = examples[start:start+batch_size]
        batches.append(_batch(model.domain_adapter,batch,config))
    return batches


def gradient_terms(model,batch):
    """Measure weighted gradient norms instead of inferring them from coefficients."""
    model.backbone.eval()
    model.head.eval()
    params = tuple(model.backbone.parameters())
    out = joint_training_loss(model.backbone,model.head,batch.to(model.device),
                              settings=model.settings.training,context=model.context,
                              head_transform=model.head_transform)
    def grad(loss,retain=True):
        gs = torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                          for g,p in zip(gs,params)]).detach()
    a,b = grad(out.node),grad(out.graph)
    n,g = float(a.norm().cpu()),float(b.norm().cpu())
    return dict(node_loss=float(out.node.detach().cpu()), graph_loss=float(out.graph.detach().cpu()),
                node_grad_norm=n,graph_grad_norm=g,weighted_graph_to_node_grad=g*model.settings.training.graph_weight/max(n,1e-12),
                gradient_cosine=float(torch.dot(a,b).cpu())/max(n*g,1e-12))


def evaluate_field(model, examples, *, seed):
    """Exactly one raw proposal per held-out example, not best-of-many."""
    import networkx as nx
    a=model.domain_adapter
    records=a.encode(examples)
    refs=[nx.convert_node_labels_to_integers(g) for g in a.graphs(examples)]
    q=np.stack([r.condition for r in records])
    plan=model.planner(q)
    packets=model.propose(q,seed=seed)
    decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=1)
    candidates=decoder.decode_many(packets)
    rows=[]
    for i,(r,ref,p,c) in enumerate(zip(records,refs,packets,candidates)):
        target=(plan.additive_goal if model.context and model.context.mode=="sum" else plan.reverse_target)[i]
        align,rmse=match_nodes(r.nodes,p.nodes)
        rows.append(dict(query=i,embedding_rmse=rmse,**graph_row(model,ref,r,p,c,align,target)))
    return pd.DataFrame(rows)


def run_weight_study(run, manifest, *, train_limit, validation_limit, test_limit, steps, weights,
                     device, seed=291, learning_rate=2e-4, batch_size=128):
    """Matched fixed-update continuation; select only on validation graph fidelity."""
    base=NodeField.load(run,device=device)
    train=saved_split(manifest,split="train",limit=train_limit)
    validation=saved_split(manifest,split="validation",limit=validation_limit)
    test=heldout_references(manifest,limit=test_limit,seed=seed)
    batches=replay_batches(base,manifest,train,batch_size=batch_size)
    gradients=pd.DataFrame([gradient_terms(base,b) for b in batches[:3]])
    metrics, histories, times = [],{},{}
    variants=[("saved",None), *[(f"weight={w:g}",float(w)) for w in weights]]
    for name,weight in variants:
        print(name,flush=True)
        model=NodeField.load(run,device=device)
        if weight is not None:
            settings=replace(model.settings.training,head_steps=0,node_steps=steps,
                             graph_weight=weight,learning_rate=learning_rate,seed=seed,
                             feasibility_learning=None,patience=None,restore_best=False)
            model.settings=replace(model.settings,training=settings,
                                   generation=replace(model.settings.generation,use_feasibility=False))
            start=perf_counter()
            histories[name]=model.fit(lambda: (b.to(device) for b in batches),verbose=1)
            times[name]=perf_counter()-start
        else:
            times[name]=0.
        for split,examples in (("validation",validation),("test",test)):
            result=evaluate_field(model,examples,seed=seed)
            result["variant"],result["split"]=name,split
            metrics.append(result)
    return pd.concat(metrics,ignore_index=True),gradients,histories,times


def weight_summary(rows):
    columns=["embedding_rmse","relative_context_error","head_edge_ap","aligned_edge_f1",
             "exact_typed","exact_topology","feasible","violations","valid","cosine","relative_l2",
             "exact","structural_error"]
    return rows.groupby(["variant","split"],sort=False)[[c for c in columns if c in rows]].mean()
