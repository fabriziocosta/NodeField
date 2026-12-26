"""Inference ablation: jointly realize predicted edges and all-pair distances.

The search is domain neutral. It never sees reference graphs, feasibility
labels, or actual conditioning error; these are measured after selection.
Only the fixed node identities, typed edge inventory, edge probabilities and
distance classifier from the same proposal are used.
"""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import shortest_path
from tqdm.auto import tqdm
from nodefield import NodeField
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .abstract_anchor_refinement import _study_data


def _distance_classes(a, max_distance):
    d = shortest_path(a > 0, directed=False, unweighted=True)
    return np.minimum(d, max_distance + 1).astype(int) - 1, np.isfinite(d).all()


def refine_adjacency(a, edge_prob, degree, distance_log_prob, *, weight, budget, seed):
    """Bounded first-improvement rewiring with unchanged labeled edge counts.

    All arms have identical candidate-generation rules and evaluated-move
    budgets. Distance loss is averaged over unordered pairs (not just edges).
    Score is normalized to be comparable across graph sizes.
    """
    a = np.asarray(a).copy()
    n = len(a)
    u, v = np.triu_indices(n, 1)
    ix = np.arange(len(u))
    if not len(ix) or budget == 0:
        return a, dict(scored=0, attempts=0, learned_improvement=0.)
    ep = -np.log(np.maximum(.5*(edge_prob[u,v]+edge_prob[v,u]), 1e-8))
    dl = np.asarray(distance_log_prob)
    cap = dl.shape[-1]-1
    def score(b):
        d, connected = _distance_classes(b, cap)
        if not connected:
            return np.inf
        edge = ep[ix,b[u,v]].mean()
        degree_loss = .5 * np.abs((b>0).sum(1)-degree).sum()/len(u)
        return edge + degree_loss - weight * dl[ix,d[u,v]].mean()
    best = score(a)
    initial = best
    rng = np.random.default_rng(seed)
    seen = {a.tobytes()}
    scored = attempts = 0
    while scored < budget and attempts < 20*budget:
        attempts += 1
        b = a.copy()
        edges = np.flatnonzero(a[u,v])
        if len(edges)>=2 and rng.random()<.5:
            i,j = rng.choice(edges,2,replace=False)
            x,y,s,t = u[i],v[i],u[j],v[j]
            if rng.random()<.5: s,t=t,s
            if len({x,y,s,t})!=4 or b[x,t] or b[s,y]:
                continue
            c,d = b[x,y],b[s,t]
            b[x,y]=b[y,x]=b[s,t]=b[t,s]=0
            b[x,t]=b[t,x]=c
            b[s,y]=b[y,s]=d
        else:
            if not len(edges):break
            i,j = rng.choice(edges),rng.integers(len(u))
            if b[u[j],v[j]]:continue
            c=b[u[i],v[i]]
            b[u[i],v[i]]=b[v[i],u[i]]=0
            b[u[j],v[j]]=b[v[j],u[j]]=c
        key=b.tobytes()
        if key in seen:continue
        seen.add(key)
        value=score(b)
        if not np.isfinite(value):continue
        scored+=1
        if value < best-1e-10:
            a,best=b,value
    return a,dict(scored=scored,attempts=attempts,learned_improvement=initial-best)


@torch.no_grad()
def predict_distances(model, proposals):
    """Evaluate the same head on the emitted embeddings, in exact size groups."""
    result=[None]*len(proposals)
    model.head.eval()
    scale=torch.as_tensor(model.condition_scale,device=model.device)
    for size in sorted({p.node_count for p in proposals}):
        indices=[i for i,p in enumerate(proposals) if p.node_count==size]
        for start in range(0,len(indices),64):
            ix=indices[start:start+64]
            x=torch.as_tensor(np.stack([proposals[i].nodes for i in ix]),device=model.device)
            q=torch.as_tensor(np.stack([proposals[i].condition for i in ix]),device=model.device)/scale
            x=x if model.head_transform is None else model.head_transform(x)
            mask=torch.ones(x.shape[:2],device=model.device,dtype=torch.bool)
            *_,logits=model.head.forward_upper(x,q,mask,return_distance=True)
            for i,values in zip(ix,logits.log_softmax(-1).cpu().numpy()):result[i]=values
    return result


def _adjacency(candidate, labels):
    g=candidate.graph
    a=np.zeros((len(g),len(g)),dtype=np.int16)
    for u,v,d in g.edges(data=True):
        a[u,v]=a[v,u]=labels.index(d['label'])+1
    return a


def _replace_graph(candidate,a,labels):
    g=candidate.graph.copy()
    g.remove_edges_from(list(g.edges()))
    g.add_edges_from((int(u),int(v),{'label':labels[a[u,v]-1]}) for u,v in zip(*np.where(np.triu(a,1)>0)))
    return replace(candidate,graph=g)


def sweep_pair_distance_search(arm, output, *, weights=(0.,.25,.75,1.5), budget=96,
                               device='cpu', seed=1393):
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol,_,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/'model.pkl',device=device)
    labels=tuple(model.decoder.edge_labels)
    error='relative_l2' if protocol['domain']=='molecular' else 'structural_error'
    valid='valid' if protocol['domain']=='molecular' else 'exact'
    def evaluate(refs,draws,settings,split):
        conditions=np.repeat(model.domain_adapter.conditions(refs),draws,axis=0)
        proposals=model.propose(conditions,seed=seed)
        candidates=FeasibilityRepair.resolve(model,0,None,seed,workers=1).decode_many(proposals)
        dist=predict_distances(model,proposals)
        rows=[]
        for setting in settings:
            records=[]
            for i,(q,p,c,logp) in enumerate(tqdm(zip(conditions,proposals,candidates,dist),total=len(proposals),desc=f'{split}: {setting}')):
                start=perf_counter()
                info=dict(scored=0,attempts=0,learned_improvement=0.)
                if c is not None and setting!='raw':
                    a,info=refine_adjacency(_adjacency(c,labels),p.edge_probabilities,p.degrees,logp,
                                           weight=float(setting),budget=budget,seed=seed+i)
                    c=_replace_graph(c,a,labels)
                elapsed=perf_counter()-start
                measured=model.domain_adapter.evaluate(q,c)
                if c is not None:
                    violations=float(np.asarray(model.ensure_feasibility().node_violations([c.graph])[0]).sum())
                else:violations=np.nan
                records.append(dict(query=i//draws,draw=i%draws,**measured,feasible=violations==0,
                                    violations=violations,search_seconds=elapsed,**info))
            table=pd.DataFrame(records)
            table.to_csv(output/f'{split}_{setting}.csv',index=False)
            group=table.groupby('query')
            row={k:float(group[k].mean().mean()) for k in (error,valid,'feasible','violations','search_seconds','scored','learned_improvement')}
            rows.append(dict(setting=setting,**row))
        return pd.DataFrame(rows)
    validation=evaluate(val,2,('raw',*weights),'validation')
    validation.to_csv(output/'validation.csv',index=False)
    # Learned feasibility is the primary independent objective, fidelity the
    # tie-breaker. Compare to a budget-matched edge-only search on test.
    selected=validation[validation.setting!='raw'].sort_values(['feasible',error,'violations'],ascending=[False,True,True]).iloc[0].setting
    result=evaluate(test,3,tuple(dict.fromkeys(('raw',0.,selected))),'test')
    result.to_csv(output/'test.csv',index=False)
    (output/'protocol.json').write_text(json.dumps(dict(arm=str(arm.resolve()),domain=protocol['domain'],
        budget=budget,seed=seed,weights=list(weights),selected=selected,valid=valid,error=error),indent=2))
    print(validation.to_string(index=False),result.to_string(index=False),sep='\n',flush=True)
    return validation,result


def distance_prediction_audit(arm, output, *, seed=1432):
    """Held-out pair geometry accuracy on actual and generated node embeddings.

    Generated node sets are Hungarian-aligned to the reference purely for
    diagnostics. No reference assignment is used during ordinary generation.
    Requests whose generated size differs are reported as unaligned.
    """
    from .error_sources import proposal_from_truth, match_nodes
    arm=Path(arm)
    _,_,_,_,refs=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/'model.pkl',device='cpu')
    adapter=model.domain_adapter
    records=adapter.encode(refs)
    conditions=np.stack([r.condition for r in records])
    plan=model.planner.training_plan(conditions,[len(r.nodes) for r in records],
                                     [int(np.count_nonzero(np.triu(r.adjacency,1))) for r in records])
    actual=[proposal_from_truth(model,r,plan,i) for i,r in enumerate(records)]
    generated=model.propose(conditions,seed=seed)
    rows=[]
    for stage,proposals in (('true',actual),('generated',generated)):
        d=predict_distances(model,proposals)
        for i,(r,p,logp) in enumerate(zip(records,proposals,d)):
            alignment=np.arange(len(r.nodes)) if stage=='true' else match_nodes(r.nodes,p.nodes)[0]
            row=dict(query=i,stage=stage,aligned=alignment is not None)
            if alignment is not None:
                n=len(alignment);u,v=np.triu_indices(n,1)
                matrix=np.zeros((n,n,logp.shape[-1]))
                matrix[u,v]=matrix[v,u]=logp
                scores=matrix[alignment[u],alignment[v]]
                cap=logp.shape[-1]-1
                target=_distance_classes(r.adjacency,cap)[0][u,v]
                pred=scores.argmax(-1)
                row.update(pair_accuracy=float((pred==target).mean()),
                           pair_mae=float(np.abs(pred-target).mean()),
                           pair_nll=float(-scores[np.arange(len(target)),target].mean()))
            rows.append(row)
    table=pd.DataFrame(rows);Path(output).parent.mkdir(parents=True,exist_ok=True);table.to_csv(output,index=False)
    return table
