"""Pilot: transfer an observed B→C structural change to a typed-compatible A.

Analogous to MIMIC categorical displacement, apply a change only where the
anchor shares the source feature. Match node embeddings within label types
and pair edge insertions/deletions to preserve graph size.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from nodefield import NodeField
from nodefield.domains.molecular.features import typed_graph
from nodefield.domains.molecular.adapter import molecule_from_graph, canonical_molecular_identity


def _match(source, other, source_types, other_types):
    """Return the permutation from source-index order to other-index order."""
    if not np.array_equal(np.sort(source_types),np.sort(other_types)):
        raise ValueError("Structural displacement requires identical actual node-label counts")
    difference=source[:,None,:]-other[None,:,:]
    cost=np.mean(difference**2,axis=-1)
    cost=np.where(source_types[:,None]==other_types[None,:],cost,np.inf)
    rows,cols=linear_sum_assignment(cost)
    order=np.empty(len(rows),dtype=int);order[rows]=cols
    return order


def transfers(a,b,c,scale,draws,rng):
    za,ta,aa=a;zb,tb,ab=b;zc,tc,ac=c
    pa=_match(zb,za,tb,ta);pc=_match(zb,zc,tb,tc)
    anchor=aa[np.ix_(pa,pa)]
    dest=ac[np.ix_(pc,pc)]
    i,j=np.triu_indices(len(tb),1)
    valid=(ab[i,j]!=dest[i,j])&(anchor[i,j]==ab[i,j])
    minus=np.flatnonzero(valid&(ab[i,j]>0)&(dest[i,j]==0))
    plus=np.flatnonzero(valid&(ab[i,j]==0)&(dest[i,j]>0))
    relabel=np.flatnonzero(valid&(ab[i,j]>0)&(dest[i,j]>0))
    probability=float(np.clip(scale,0,1))
    for _ in range(draws):
        k=min(len(minus),len(plus))
        k=int(rng.binomial(k,probability))
        rel=relabel[rng.random(len(relabel))<probability]
        edits=np.r_[rng.choice(minus,k,replace=False),rng.choice(plus,k,replace=False),rel].astype(int)
        if not len(edits):continue
        candidate=anchor.copy()
        candidate[i[edits],j[edits]]=dest[i[edits],j[edits]]
        candidate[j[edits],i[edits]]=dest[i[edits],j[edits]]
        graph=typed_graph(tb,candidate)
        if molecule_from_graph(graph) is not None:
            yield graph


def run(args):
    data=torch.load(args.output/'inputs.pt',weights_only=False)
    model=NodeField.load(args.checkpoint,device='cpu')
    model.domain_adapter.workers=1
    encoder_rows=[]
    for batch in data['replay']:
        for i,n in enumerate(batch.node_counts.numpy()):
            encoder_rows.append((batch.nodes[i,:n].numpy(),batch.labels[i,:n].numpy(),
                                 batch.adjacency[i,:n,:n].numpy()))
    known=set(json.loads((args.output/'training_identities.json').read_text()))
    rng=np.random.default_rng(args.seed)
    estimator=model.ensure_feasibility()
    rows=[]
    for query,trace in enumerate(data['displacement_typed_strict']):
        a,b,c,scale,q=trace
        records=[encoder_rows[x] for x in (a,b,c)]
        anchor=typed_graph(records[0][1],records[0][2])
        anchor_error=float(np.sum((model.domain_adapter.descriptor([anchor])[0]-q)**2)/np.sum(q*q))
        seen={canonical_molecular_identity(anchor)}
        graphs=[]
        for g in transfers(*records,scale,args.draws,rng):
            key=canonical_molecular_identity(g)
            if key in seen:continue
            seen.add(key);graphs.append(g)
        row=dict(query=query,requested=args.draws,distinct_hard_valid=len(graphs),anchor_error=anchor_error,
                 feasible=0,novel_feasible=0,beats_anchor=0,beats_observed=0,best_error=None)
        if graphs:
            desc=model.domain_adapter.descriptor(graphs)
            errors=np.sum((desc-q)**2,axis=1)/np.sum(q*q)
            feasible=estimator.predict(graphs)
            novel=np.array([canonical_molecular_identity(g) not in known for g in graphs])
            good=feasible&novel
            nearest=float(data['displacement_typed_strict_nearest'][query])
            row.update(feasible=int(feasible.sum()),novel_feasible=int(good.sum()),
                       beats_anchor=int(np.sum(good&(errors<anchor_error))),
                       beats_observed=int(np.sum(good&(errors<nearest))),
                       best_error=float(errors[good].min()) if good.any() else None)
        rows.append(row)
    summary=dict(requested=len(rows),queries_with_valid=sum(r['distinct_hard_valid']>0 for r in rows),
        queries_with_feasible_novel=sum(r['novel_feasible']>0 for r in rows),
        queries_beating_anchor=sum(r['beats_anchor']>0 for r in rows),
        queries_beating_observed=sum(r['beats_observed']>0 for r in rows),
        distinct_valid=sum(r['distinct_hard_valid'] for r in rows),
        novel_feasible=sum(r['novel_feasible'] for r in rows))
    (args.output/'structural_displacement.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
    print(summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=7712);p.add_argument('--draws',type=int,default=64)
    args=p.parse_args();warnings.filterwarnings('ignore',category=RuntimeWarning);torch.set_num_threads(1);run(args)


if __name__=='__main__':main()
