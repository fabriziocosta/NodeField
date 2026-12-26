"""Inventory-consistent soft decoder observer, without changing discrete decoding.

The generic decoder realizes a fixed node/edge inventory. A differentiable
relaxation of those same count constraints brings the soft graph readout
closer to the structure that the discrete decoder will actually produce.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from nodefield import NodeField
from .abstract_anchor_refinement import _study_data
from .soft_graph_context_study import (_fit_observer, observer_audit, _correction_panel,
                                      ProposalContextObserver)


def balance_marginals(prob, row_mass, column_mass, *, iterations=24):
    """Masked iterative proportional fitting with per-row and column totals.

    This is differentiable with respect to the original scores. No ordering,
    category semantics or hidden graph is consulted. Zero-mass rows/columns
    remain zero. The returned row totals are exact to floating-point error.
    """
    allowed=(column_mass[:,None,:]>0)&(row_mass[...,None]>0)
    p=torch.where(allowed,prob.clamp_min(1e-8),0.)
    for _ in range(iterations):
        p=p*(column_mass/p.sum(1).clamp_min(1e-12))[:,None,:]
        p=p*(row_mass/p.sum(-1).clamp_min(1e-12))[...,None]
    return p


def inventory_projection(a,d,e,mask,edge_count,node_inventory=None,edge_inventory=None,*,iterations=16):
    """Approximate the decoder's typed inventory, retaining differentiability.

    Mirror the actual decoder's two-stage objective: best typed edge odds
    determine a fixed-size topology, then typed masses meet the type counts.
    No connectivity or chemistry constraint is guessed by this relaxation.
    """
    if node_inventory is not None:
        a=balance_marginals(a,mask.to(a.dtype),node_inventory,iterations=iterations)
    n=e.shape[1]
    u,v=torch.triu_indices(n,n,1,device=e.device)
    valid=(mask[:,u]&mask[:,v]).to(e.dtype)
    pair=e[:,u,v]
    # The MILP uses the odds of the most likely bond type against no edge.
    no_edge=(1-pair.sum(-1)).clamp_min(1e-8)
    best=pair.amax(-1).clamp_min(1e-8)
    existence=balance_marginals(torch.stack((no_edge,best),-1),valid,
        torch.stack((valid.sum(1)-edge_count,edge_count),-1),iterations=iterations)[...,1]
    if edge_inventory is None:
        typed=existence[...,None]*pair/pair.sum(-1,keepdim=True).clamp_min(1e-8)
    else:
        typed=balance_marginals(pair,existence,edge_inventory,iterations=iterations)
    projected=e.new_zeros(e.shape)
    projected[:,u,v]=typed
    projected[:,v,u]=typed
    degree=projected.sum((2,3))
    return a,degree,projected


class InventoryObserver:
    """Bind a fitted observer to known generic request counts, never reference counts."""
    def __init__(self, model, net, iterations=16):
        self.model,self.net,self.iterations=model,net,iterations
    def project_for(self,q):
        plan=self.model.planner(q.detach().cpu().numpy())
        device=q.device;dtype=q.dtype
        cast=lambda x:torch.as_tensor(x,device=device,dtype=dtype)
        node_inventory=(cast(plan.inventory) if getattr(self.model.decoder,"enforce_node_inventory",False)
                        and plan.inventory is not None else None)
        edge_inventory=(cast(plan.edge_inventory) if getattr(self.model.decoder,"enforce_edge_inventory",False)
                        and plan.edge_inventory is not None else None)
        edge_count=cast(plan.edge_counts)
        return lambda a,d,e,m:inventory_projection(a,d,e,m,edge_count,node_inventory,
                                                  edge_inventory,iterations=self.iterations)
    def __call__(self,*args):
        return self.net(*args)


def project_rows(model,data,device):
    wrapper=InventoryObserver(model,None)
    out=[]
    with torch.no_grad():
        for start in range(0,len(data[0]),128):
            x,m,a,d,e,y,q=(v[start:start+128].to(device) for v in data)
            a,d,e=wrapper.project_for(q)(a,d,e,m)
            out.append(tuple(t.cpu() for t in (x,m,a,d,e,y,q)))
    return tuple(torch.cat([r[j] for r in out]) for j in range(7))


def run_inventory_context_study(arm,observed_cache,output,*,steps=1000,device="cpu",seed=3971):
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    _,_,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/"model.pkl",device=device)
    model.head.eval().requires_grad_(False)
    model.domain_adapter.workers=1
    raw=torch.load(observed_cache,map_location="cpu",weights_only=True)
    projected=tuple(project_rows(model,data,device) for data in raw)
    net,hist=_fit_observer(model,projected[0],projected[1],graph_aware=True,steps=steps,
                           seed=seed-3,device=device)
    hist.to_csv(output/"inventory_training.csv",index=False)
    torch.save(dict(config=net.config,weights=net.state_dict()),output/"inventory.pt")
    for split,data in zip(("validation","test"),projected[1:]):
        audit=observer_audit(model,{"inventory":net},data,device)
        audit.to_csv(output/f"{split}_observer_audit.csv",index=False)
        print(split,audit.to_string(index=False),flush=True)
    # Direct comparison against the matched unconstrained soft graph model.
    prior=Path(observed_cache).parent/"soft_graph.pt"
    observers={"inventory":InventoryObserver(model,net)}
    if prior.exists():
        payload=torch.load(prior,map_location=device,weights_only=True)
        soft=ProposalContextObserver(**payload["config"]).to(device)
        soft.load_state_dict(payload["weights"])
        observers["soft_graph"]=soft.eval().requires_grad_(False)
    options=[("default","original",0.),("uncorrected","original",0.)]
    options += [(f"{name}_{radius:g}",name,radius) for name in observers for radius in (.05,.15,.30)]
    v=_correction_panel(model,observers,val,seed=seed,draws=3,options=options,output=output,split="validation")
    control=v[v.arm=="default"].iloc[0]
    eligible=v[v.feasible>=max(0,control.feasible-.025)]
    chosen=eligible.sort_values(["relative_l2","violations"]).iloc[0].arm
    (output/"selected.json").write_text(json.dumps(dict(selected=chosen,baseline="default",support_margin=.025,
        source=str(arm.resolve()),observations=str(observed_cache),steps=steps,validation_seed=seed,test_seed=seed+1),indent=2))
    return v,_correction_panel(model,observers,test,seed=seed+1,draws=3,
        options=[o for o in options if o[0] in ("default","uncorrected",chosen)],output=output,split="test")
