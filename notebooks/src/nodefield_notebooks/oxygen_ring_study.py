"""Independent oxygen-in-ring diagnostic using a fitted molecular generator.

Explicit rings are targets only for analysis, never generator input or repair.
"""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import json

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nodefield import NodeField
from nodefield.generation.feasibility_repair import FeasibilityRepair
from nodefield_notebooks.molecular_data import heldout_molecules
from nodefield_notebooks.reconstruction_supervision import saved_split
from nodefield_notebooks.reporting import read_manifest


def graph_ring_properties(g):
    """Ring rank and atoms incident to any non-bridge edge (basis independent)."""
    bridge={frozenset((u,v)) for u,v in nx.bridges(g)}
    cyclic={u for a,b in g.edges() if frozenset((a,b)) not in bridge for u in (a,b)}
    oxygens={u for u,d in g.nodes(data=True) if d["label"]=="O"}
    return dict(rank=g.number_of_edges()-len(g)+nx.number_connected_components(g),
                oxygen=len(oxygens),ring_oxygen=len(oxygens&cyclic),size=len(g))


def matched_two_cycle_pool(adapter, cases):
    """Pair each oxygen-ring positive with a negative of the same O count and cycle rank."""
    groups=defaultdict(lambda:[[],[]])
    for case,g in zip(cases,adapter.graphs(cases)):
        m=graph_ring_properties(g)
        if m["rank"]==2 and m["oxygen"]:
            groups[m["oxygen"]][int(m["ring_oxygen"]>0)].append((case,m))
    paired=[]
    for o,(neg,pos) in sorted(groups.items()):
        for case,value in pos:
            if not neg:break
            i=min(range(len(neg)),key=lambda i:abs(neg[i][1]["size"]-value["size"]))
            paired.extend([(case,value),(neg.pop(i))])
    return paired


def _predictability(adapter, train, test):
    """Compare raw NSPPK to inventory-only descriptors under the same held-out split."""
    def data(items):
        gs=adapter.graphs(items)
        q=adapter.conditions(items)
        props=[graph_ring_properties(g) for g in gs]
        labels=np.array([p["ring_oxygen"]>0 for p in props])
        counts=np.array([[p["size"],g.number_of_edges(),p["rank"],
                          *[sum(d["label"]==label for _,d in g.nodes(data=True)) for label in adapter.node_labels],
                          *[sum(d["label"]==label for _,_,d in g.edges(data=True)) for label in adapter.edge_labels]]
                         for p,g in zip(props,gs)],dtype=float)
        return q,counts,labels,props
    X,c,y,_=data(train)
    Xt,ct,yt,props=data(test)
    models={}
    for label,a,b in (("inventory",c,ct),("nsppk",X,Xt)):
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=200,class_weight="balanced",C=.1,random_state=291))
        clf.fit(a,y)
        pred=clf.predict(b)
        prob=clf.predict_proba(b)[:,1]
        models[label]=dict(n_test=len(yt),n_positive=int(yt.sum()),
            n_train=len(y),train_positive=int(y.sum()),balanced_accuracy=float(balanced_accuracy_score(yt,pred)),
            roc_auc=float(roc_auc_score(yt,prob)),recall=float(pred[yt].mean()),
            specificity=float(1-pred[~yt].mean()))
    return models


def study(run,output,*,draws=8,budget=24,seed=291,workers=3,train_limit=4096):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_manifest(run)
    model=NodeField.load(run,device="cpu")
    adapter=model.domain_adapter
    adapter.workers=workers
    pool=heldout_molecules(manifest["dataset"])
    matched=matched_two_cycle_pool(adapter,pool)
    cases=[case for case,_ in matched]
    targets=[p for _,p in matched]
    q=adapter.conditions(cases)
    repeated=np.repeat(q,draws,axis=0)
    rows=[]
    start=perf_counter()
    proposals=model.propose(repeated,seed=seed)
    support=model.ensure_feasibility()
    with FeasibilityRepair.resolve(model,budget,support.predict,seed,workers=workers) as repair:
        candidates=repair.decode_many(proposals)
        def row(i,j,c,phase):
            target=targets[i]
            out=dict(query=i,pair=i//2,draw=j,phase=phase,
                     target_o_ring=target["ring_oxygen"]>0,target_o_count=target["oxygen"],
                     target_ring_o_count=target["ring_oxygen"],target_size=target["size"],decoded=c is not None)
            if c is not None:
                p=graph_ring_properties(c.graph)
                out.update(generated_o_ring=p["ring_oxygen"]>0,rank=p["rank"],oxygen_count=p["oxygen"],
                           ring_oxygen_count=p["ring_oxygen"],feasible=bool(support.predict([c.graph])[0]),
                           **{k:v for k,v in adapter.evaluate(q[i],c).items() if k in ("valid","relative_l2")})
            return out
        for i in range(len(cases)):
            raw=candidates[i*draws:(i+1)*draws]
            keep=repair.keep(raw)
            rejected=[j for j,c in enumerate(raw) if c is not None and not keep[j]]
            fixed=repair._recover_wave(q[i],[raw[j] for j in rejected])
            repairs=dict(zip(rejected,fixed))
            for j,c in enumerate(raw):
                rows.append(row(i,j,c,"raw"))
                rows.append(row(i,j,c if keep[j] else repairs.get(j),"accepted_after_repair"))
            print(f"Finished query {i+1}/{len(cases)}",flush=True)
        scored=repair.evaluations
    table=pd.DataFrame(rows)
    table.to_csv(output/"ring_draws.csv",index=False)
    elapsed=perf_counter()-start
    train=saved_split(manifest,split="train",limit=train_limit)
    classifier=_predictability(adapter,train,cases)
    (output/"ring_protocol.json").write_text(json.dumps(dict(
        source=str(run),source_sha256=manifest.get("model_sha256"),draws=draws,
        budget=budget,queries=len(cases),seed=seed,repair_evaluations=scored,
        generation_seconds=elapsed,classifier=classifier),indent=2))
    return table


def ring_summary(table):
    subsets=[("raw",table[table.phase=="raw"]),
             ("raw feasible",table[(table.phase=="raw") & table.feasible.eq(True)]),
             ("accepted after repair",table[(table.phase=="accepted_after_repair") & table.decoded])]
    result=[]
    for phase,group in subsets:
        for target,rows in group.groupby("target_o_ring"):
            rows=rows[rows.decoded]
            by_query=rows.groupby("query")
            result.append(dict(phase=phase,target_o_ring=bool(target),draws=len(rows),queries=rows["query"].nunique(),
                generated_o_ring=float(by_query.generated_o_ring.mean().mean()),
                ring_rank_2=float(rows["rank"].eq(2).mean()),
                oxygen_inventory_exact=float(rows["oxygen_count"].eq(rows.target_o_count).mean()),
                rdkit_valid=float(rows.valid.mean())))
    return pd.DataFrame(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    table=study(args.run,args.output)
    print(ring_summary(table).to_string(index=False))
