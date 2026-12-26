"""Paired interventions on a fitted NodeField; never used for training."""
from dataclasses import replace
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score
from tqdm.auto import tqdm

from nodefield.contracts import GraphCandidate, NodeProposal
from nodefield.generation.joint_generation import predict_joint_packets
from nodefield.generation.feasibility_repair import FeasibilityRepair


STAGES = ("reference", "oracle_head", "true_nodes", "field_true_inventory", "field_planned_inventory")


def heldout_references(manifest, *, limit, seed):
    """Sample saved held-out instances, not fresh training examples."""
    data = manifest["dataset"]
    rng = np.random.default_rng(seed)
    if data["domain"] == "molecular":
        from .molecular_data import heldout_molecules
        pool = heldout_molecules(data)
    elif data["domain"] == "artificial":
        from .artificial_data import _examples
        from nodefield.domains.artificial.grammar import ArtificialCondition
        classes = [ArtificialCondition.from_vector(row) for row in data["heldout_classes"]]
        # First passes of the original held-out stream give a balanced subset.
        pool = list(_examples(classes, data["heldout_count"] // len(classes),
                              data["seed"] + 1, data["condition_width"]))
        return pool[:limit]
    else:
        raise ValueError("Provide held-out references for your domain")
    return [pool[i] for i in rng.permutation(len(pool))[:limit]]


def true_plan(model, records, planned):
    """Override only inventories that are supplied to the trained model."""
    q = np.stack([r.condition for r in records])
    n = np.array([len(r.nodes) for r in records])
    e = np.array([np.count_nonzero(np.triu(r.adjacency, 1)) for r in records])
    plan = model.planner.training_plan(q, n, e)
    nodes = (np.stack([np.bincount(r.labels, minlength=model.head.n_labels)
                       for r in records]) if planned.inventory is not None else None)
    edges = (np.stack([np.bincount(r.adjacency[np.triu_indices(len(r.nodes), 1)],
                                  minlength=model.head.n_edge_types + 1)[1:]
                       for r in records]) if planned.edge_inventory is not None else None)
    return replace(plan, inventory=nodes, edge_inventory=edges)


def proposal_from_truth(model, rec, plan, i, *, oracle_head=False):
    """Use exact embeddings, optionally bypassing the learned head entirely."""
    n = len(rec.nodes)
    if oracle_head:
        labels = np.eye(model.head.n_labels)[rec.labels]
        degrees = (rec.adjacency > 0).sum(1)
        edges = np.eye(model.head.n_edge_types + 1)[rec.adjacency]
    else:
        model.head.eval()
        x = torch.as_tensor(rec.nodes[None], device=model.device)
        q = torch.as_tensor(rec.condition[None], device=model.device)
        if model.condition_scale is not None:
            q = q / torch.as_tensor(model.condition_scale, device=model.device)
        if model.head_transform is not None:
            x = model.head_transform(x)
        mask = torch.ones((1, n), dtype=torch.bool, device=model.device)
        labels, degrees, edges = (v[0].detach().cpu().numpy()
                                  for v in model.head.predict(x, q, mask))
    counts = np.zeros(model.backbone.n_types, dtype=int)
    counts[0] = n
    return NodeProposal(rec.nodes, labels, degrees, edges, n, int(plan.edge_counts[i]),
                        rec.condition, counts if plan.inventory is None else plan.inventory[i],
                        None if plan.edge_inventory is None else plan.edge_inventory[i])


def field_proposals(model, q, plan, seed):
    return [NodeProposal.from_packet(p) for p in predict_joint_packets(
        model.backbone, model.head, q, plan.node_counts, plan.edge_counts,
        condition_scale=model.condition_scale, inventory_counts=plan.inventory,
        edge_inventory_counts=plan.edge_inventory, additive_goal=plan.additive_goal,
        context_reconstruction=model.context, context_target=plan.reverse_target,
        head_transform=model.head_transform, device=str(model.device), draw_seed=seed,
        latent_noise=model.settings.generation.latent_noise,
        draw_dropout=model.settings.generation.draw_dropout)]


def context_error(model, nodes, target):
    if model.context is None:
        return np.nan
    with torch.no_grad():
        x = torch.as_tensor(nodes[None], device=model.device, dtype=torch.float32)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=model.device)
        value = model.context.predict(x, mask, len(target))[0].cpu().numpy()
    return float(np.linalg.norm(value-target)/max(np.linalg.norm(target), 1e-12))


def match_nodes(true_nodes, predicted_nodes):
    """Permutation-invariant minimum-cost assignment, defined at equal size."""
    if true_nodes.shape != predicted_nodes.shape:
        return None, np.nan
    cost = cdist(true_nodes, predicted_nodes, metric="sqeuclidean")
    i, j = linear_sum_assignment(cost)
    return j, float(np.sqrt(cost[i, j].mean()/true_nodes.shape[1]))


def f1_edges(a, b):
    a, b = np.triu(a > 0, 1), np.triu(b > 0, 1)
    return float(2*np.count_nonzero(a & b)/max(1, a.sum()+b.sum()))


def graph_row(model, ref, record, p, c, alignment, target):
    """Independent graph-level measures; no ground truth enters the repair."""
    a = model.domain_adapter
    truth = record.adjacency
    i, j = np.triu_indices(len(ref), 1)
    row = dict(decoded=c is not None, nodes=p.node_count, edges=p.edge_count,
               node_count_exact=p.node_count == len(ref),
               edge_count_exact=p.edge_count == ref.number_of_edges(),
               relative_context_error=context_error(model, p.nodes, target),
               head_edge_ap=np.nan, head_label_accuracy=np.nan, aligned_edge_f1=np.nan,
               exact_typed=False, exact_topology=False, feasible=False, violations=np.nan)
    if alignment is not None:
        prob = p.edge_probabilities[alignment[:, None], alignment[None, :]]
        row["head_edge_ap"] = float(average_precision_score(truth[i,j] > 0, 1-prob[i,j,0]))
        row["head_label_accuracy"] = float(np.mean(p.node_probabilities[alignment].argmax(-1) == record.labels))
    row.update(a.evaluate(record.condition, c))
    if c is None:
        return row
    g = c.graph
    row["exact_topology"] = nx.is_isomorphic(ref, g)
    row["exact_typed"] = nx.is_isomorphic(ref, g, node_match=lambda x,y: x["label"]==y["label"],
                                         edge_match=lambda x,y: x["label"]==y["label"])
    if alignment is not None:
        oriented = nx.to_numpy_array(g, nodelist=alignment, dtype=int, weight=None)
        row["aligned_edge_f1"] = f1_edges(truth, oriented)
    if model.feasibility_estimator is not None:
        estimator = model.ensure_feasibility()
        row["violations"] = int(estimator.number_of_violations([g])[0])
        row["feasible"] = bool(estimator.predict([g])[0])
    return row


def diagnose(model, references, *, draws=1, repair_budget=48, seed=291, verbose=1):
    """Same conditions and fitted weights, one decoder per arm.

    No best-of-N, rejection resampling or oracle use in ordinary generation.
    Repair uses exactly the starting candidate, with a shared per-proposal cap;
    unsuccessful repairs are retained as raw graphs for diagnostic metrics
    only, and counted as not accepted. Inventory interventions are diagnostic,
    not deployable predictors. Output contains every request, including failures.
    """
    start = perf_counter()
    adapter = model.domain_adapter
    records = adapter.encode(references)
    graphs = [nx.convert_node_labels_to_integers(g) for g in adapter.graphs(references)]
    q = np.stack([r.condition for r in records])
    planned = model.planner(q)
    oracle = true_plan(model, records, planned)
    filter_ = model._resolve_candidate_filter(None, bool(repair_budget))
    repair = FeasibilityRepair.resolve(model, repair_budget, filter_, seed)
    raw_rows = []
    samples = {}
    n = len(records)
    for draw in range(draws):
        proposals = {
            "reference": [proposal_from_truth(model,r,oracle,i,oracle_head=True) for i,r in enumerate(records)],
            "oracle_head": [proposal_from_truth(model,r,oracle,i,oracle_head=True) for i,r in enumerate(records)],
            "true_nodes": [proposal_from_truth(model,r,oracle,i) for i,r in enumerate(records)],
            "field_true_inventory": field_proposals(model,q,oracle,seed+draw),
            "field_planned_inventory": field_proposals(model,q,planned,seed+draw),
        }
        for stage, packets in proposals.items():
            if draw and stage in ("reference","oracle_head","true_nodes"):
                continue
            candidates = ([GraphCandidate(g,p) for g,p in zip(graphs,packets)]
                          if stage=="reference" else repair.decode_many(packets))
            for i,(ref,r,p,c) in enumerate(tqdm(zip(graphs,records,packets,candidates), total=n,
                                  desc=f"{stage} · draw {draw+1}", disable=not verbose)):
                target_plan = planned if stage=="field_planned_inventory" else oracle
                target = (target_plan.additive_goal if model.context and model.context.mode=="sum"
                          else target_plan.reverse_target)[i]
                align, rmse = match_nodes(r.nodes,p.nodes)
                common = dict(query=i,draw=draw,stage=stage,embedding_rmse=rmse,
                              condition=tuple(map(float,r.condition)),
                              true_nodes=len(ref),true_edges=ref.number_of_edges())
                if target_plan.inventory is not None:
                    common["node_inventory_l1"] = int(np.abs(target_plan.inventory[i]-oracle.inventory[i]).sum())
                if target_plan.edge_inventory is not None:
                    common["edge_inventory_l1"] = int(np.abs(target_plan.edge_inventory[i]-oracle.edge_inventory[i]).sum())
                row = graph_row(model,ref,r,p,c,align,target)
                raw_rows.append({**common,**row,"phase":"raw","repair_evaluations":0})
                if i < 4 and draw == 0:
                    samples[(i,stage,"raw")] = c
                if stage in ("true_nodes","field_true_inventory","field_planned_inventory") and repair_budget:
                    fixed = None
                    before = repair.evaluations
                    if c is not None and not row["feasible"]:
                        fixed = repair.recover(r.condition,c)
                    after = graph_row(model,ref,r,p,fixed,align,target) if fixed is not None else row
                    raw_rows.append({**common,**after,"phase":"repaired_or_raw",
                                     "repair_evaluations":repair.evaluations-before})
                    if i < 4 and draw == 0:
                        samples[(i,stage,"repaired_or_raw")] = fixed if fixed is not None else c
    return pd.DataFrame(raw_rows), samples, perf_counter()-start


def summarize(rows):
    """Equal-weight per-reference means, not success-conditioned averages."""
    columns = ["decoded","node_count_exact","edge_count_exact","node_inventory_l1","edge_inventory_l1",
               "embedding_rmse","relative_context_error","head_edge_ap","head_label_accuracy",
               "aligned_edge_f1","exact_typed","exact_topology","feasible","violations",
               "relative_l2","cosine","valid","structural_error","exact","repair_evaluations"]
    cols = [c for c in columns if c in rows and rows[c].notna().any()]
    per_query = rows.groupby(["stage","phase","query"],sort=False)[cols].mean()
    return per_query.groupby(["stage","phase"],sort=False).mean()


def diagnose_training_inventory(model, references, *, seed=291, verbose=1):
    """Hold all inventory inputs to the values used at field training time.

    The earlier oracle-inventory intervention can be out of distribution:
    training provides measured sizes but estimated category histograms.
    This additional comparison separates field error from that intervention.
    No repair or rejection resampling is applied.
    """
    adapter = model.domain_adapter
    records = adapter.encode(references)
    graphs = [nx.convert_node_labels_to_integers(g) for g in adapter.graphs(references)]
    q = np.stack([r.condition for r in records])
    n = np.array([len(r.nodes) for r in records])
    e = np.array([np.count_nonzero(np.triu(r.adjacency,1)) for r in records])
    plan = model.planner.training_plan(q,n,e)
    truth = [proposal_from_truth(model,r,plan,i) for i,r in enumerate(records)]
    generated = field_proposals(model,q,plan,seed)
    decoder = FeasibilityRepair.resolve(model,0,None,seed,workers=1)
    rows = []
    for stage, proposals in (("true_nodes_training_inventory",truth),("field_training_inventory",generated)):
        for i,(r,ref,p,c) in enumerate(tqdm(zip(records,graphs,proposals,decoder.decode_many(proposals)),
                                      total=len(records),desc=stage,disable=not verbose)):
            target = (plan.additive_goal if model.context and model.context.mode=="sum" else plan.reverse_target)[i]
            align, rmse = match_nodes(r.nodes,p.nodes)
            rows.append(dict(query=i,stage=stage,phase="raw",embedding_rmse=rmse,
                             **graph_row(model,ref,r,p,c,align,target)))
    return pd.DataFrame(rows)
