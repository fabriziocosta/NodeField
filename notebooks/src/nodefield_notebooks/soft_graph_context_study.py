"""Learn a differentiable observer of the actual reconstructed graph.

Unlike a context model trained only on real embeddings, both observers below
see sampled outputs and their *realized* condition, not the requested one.
The graph-aware variant additionally receives the decoder's differentiable
soft node/edge probabilities. No chemistry validator, hidden reference or
discrete search score is used to optimize the samples.
"""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from nodefield import NodeField
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .abstract_anchor_refinement import _study_data
from .conditioning_projection_study import bounded_context_projection, pack_rows, redraw_head
from .error_sources import graph_row, match_nodes


def head_probabilities(model, x, mask, q):
    """Differentiable counterpart of the typed head's standard predict method."""
    q = q if model.condition_scale is None else q / torch.as_tensor(model.condition_scale, device=q.device)
    x = x if model.head_transform is None else model.head_transform(x)
    labels, degrees, exist, edge_types = model.head(x, q, mask)
    valid = mask[:, :, None] & mask[:, None, :]
    valid &= ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)[None]
    p = exist.sigmoid() * valid
    a = labels.softmax(-1)
    d = degrees.softmax(-1)
    d = (d * torch.arange(d.shape[-1], device=x.device, dtype=d.dtype)).sum(-1)
    e = p[..., None] * edge_types.softmax(-1)
    return a, d, e


class ProposalContextObserver(nn.Module):
    """Generic invariant readout from a node set, optionally soft typed edges."""
    def __init__(self, node_dim, condition_dim, n_labels, n_edge_types,
                 width=96, layers=3, graph_aware=True):
        super().__init__()
        self.config = dict(node_dim=node_dim, condition_dim=condition_dim,
                           n_labels=n_labels, n_edge_types=n_edge_types, width=width,
                           layers=layers, graph_aware=graph_aware)
        self.graph_aware = graph_aware
        self.register_buffer("x_mean", torch.zeros(node_dim))
        self.register_buffer("x_std", torch.ones(node_dim))
        self.register_buffer("q_mean", torch.zeros(condition_dim))
        self.register_buffer("q_scale", torch.ones(()))
        self.stem = nn.Sequential(nn.Linear(node_dim+(n_labels+1 if graph_aware else 0), width),
                                  nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(width*(1+(n_edge_types if graph_aware else 1)), 2*width),
                          nn.GELU(), nn.Linear(2*width, width), nn.LayerNorm(width))
            for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(3*width+1, 2*width), nn.LayerNorm(2*width),
                                     nn.GELU(), nn.Linear(2*width, width), nn.GELU(),
                                     nn.Linear(width, condition_dim))

    @torch.no_grad()
    def fit_scaling(self, x, mask, y):
        self.x_mean.copy_(x[mask].mean(0))
        self.x_std.copy_(x[mask].std(0, unbiased=False).clamp_min(.02))
        self.q_mean.copy_(y.mean(0))
        self.q_scale.copy_((y-self.q_mean).square().mean().sqrt().clamp_min(.01))
        return self

    def pooled_features(self, x, mask, a, degree, edge):
        mask3 = mask[..., None]
        n = mask3.sum(1).clamp_min(1)
        features = (x-self.x_mean)/self.x_std
        if self.graph_aware:
            features = torch.cat((features, a, degree[..., None]), dim=-1)
        h = self.stem(features) * mask3
        if self.graph_aware:
            edge = edge * (mask[:, :, None] & mask[:, None, :])[..., None]
            # Typed expected neighborhood messages. Normalize by total
            # expected degree, not independently per rare edge category.
            degree = edge.sum((2, 3)).clamp_min(1.)[..., None, None]
        for layer in self.layers:
            if self.graph_aware:
                message = torch.einsum("bijc,bjh->bich", edge, h)/degree
                message = message.flatten(2)
            else:
                message = (h.sum(1)/n)[:, None, :].expand_as(h)
            h = (h + layer(torch.cat((h, message), -1))) * mask3
        avg = h.sum(1)/n
        var = ((h-avg[:, None]).square()*mask3).sum(1)/n
        mx = h.masked_fill(~mask3, -torch.inf).amax(1)
        return torch.cat((avg, (var+1e-6).sqrt(), mx, n.float().log1p()), -1)

    def forward(self, x, mask, a, degree, edge):
        pooled=self.pooled_features(x,mask,a,degree,edge)
        return self.readout(pooled)*self.q_scale+self.q_mean


def _relative(pred, target):
    return (pred-target).square().sum(1)/target.square().sum(1).clamp_min(1e-8)


def _proposal_rows(model, conditions, *, seed, batch_size=128, workers=2):
    """Actual decoded descriptors on generated states used as training labels."""
    original = model.context.settings
    model.context.settings = replace(original, steps=0)
    output = []
    model.domain_adapter.workers = workers
    try:
        for i in range(0, len(conditions), batch_size):
            q = conditions[i:i+batch_size]
            proposals = model.propose(q, seed=seed+i)
            with FeasibilityRepair.resolve(model, 0, None, seed+i, workers=workers) as decoder:
                candidates = decoder.decode_many(proposals)
            pairs = [(p,c) for p,c in zip(proposals, candidates) if c is not None]
            if not pairs:continue
            proposals = [p for p,_ in pairs]
            target = model.domain_adapter.descriptor([c.graph for _,c in pairs])
            x, mask, query, target = pack_rows(proposals, target, model.device)
            with torch.no_grad():
                a,d,e = head_probabilities(model,x,mask,query)
            pad = model.backbone.capacity-x.shape[1]
            output.append(tuple(t.detach().cpu() for t in (
                F.pad(x,(0,0,0,pad)), F.pad(mask,(0,pad)), F.pad(a,(0,0,0,pad)),
                F.pad(d,(0,pad)), F.pad(e,(0,0,0,pad,0,pad)), target, query)))
            print("Observed realized conditions", min(i+batch_size,len(conditions)), "/", len(conditions), flush=True)
    finally:
        model.context.settings = original
    return tuple(torch.cat([r[j] for r in output]) for j in range(7))


def _fit_observer(model, data, val, *, graph_aware, steps, seed, device):
    torch.manual_seed(seed)
    obs = ProposalContextObserver(model.domain_adapter.node_dim,
        model.domain_adapter.condition_dim, model.head.n_labels, model.head.n_edge_types,
        graph_aware=graph_aware).to(device)
    train = tuple(t.to(device) for t in data[:-1])
    dev = tuple(t.to(device) for t in val[:-1])
    obs.fit_scaling(train[0],train[1],train[-1])
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(obs.parameters(), lr=.001)
    rows, best, best_loss = [], None, float("inf")
    for step in range(1,steps+1):
        ix = torch.as_tensor(rng.integers(len(train[0]), size=96), device=device)
        batch = [t[ix] for t in train]
        loss = _relative(obs(*batch[:-1]),batch[-1]).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(obs.parameters(),5.)
        optimizer.step()
        if step%100 == 0 or step == 1 or step == steps:
            with torch.no_grad():
                dev_error = _relative(obs(*dev[:-1]),dev[-1]).sqrt().mean().item()
            if dev_error < best_loss:
                best_loss=dev_error
                best={k:v.detach().cpu().clone() for k,v in obs.state_dict().items()}
            row=dict(step=step,training_loss=float(loss.detach()),validation_l2=dev_error)
            rows.append(row)
            print("Observer",graph_aware,row,flush=True)
    obs.load_state_dict(best)
    return obs.eval().requires_grad_(False), pd.DataFrame(rows)


def observer_audit(model, observers, data, device):
    x,m,a,d,e,target,request = (t.to(device) for t in data)
    results=[]
    with torch.no_grad():
        predictions={"original":model.context.predict(x,m,target.shape[-1]),
                     **{name:net(x,m,a,d,e) for name,net in observers.items()}}
    actual_error=_relative(target,request).sqrt().cpu().numpy()
    for name,pred in predictions.items():
        pred_error=_relative(pred,request).sqrt().cpu().numpy()
        reconstruction=_relative(pred,target).sqrt().cpu().numpy()
        results.append(dict(observer=name,realized_l2=float(reconstruction.mean()),
            predicted_request_error=float(pred_error.mean()),actual_request_error=float(actual_error.mean()),
            request_error_correlation=float(np.corrcoef(pred_error,actual_error)[0,1])))
    return pd.DataFrame(results)


class _ObserverCorrection:
    """Expose an observer to the generic trust-region projector."""
    def __init__(self, model, observer, q):
        self.model,self.observer,self.q=model,observer,q
        self.settings=model.context.settings
        self.scale=model.context.scale
        self.project=observer.project_for(q) if hasattr(observer,"project_for") else None
    def predict(self,x,mask,target_dim=None):
        a,d,e=head_probabilities(self.model,x,mask,self.q)
        if self.project is not None:
            a,d,e=self.project(a,d,e,mask)
        return self.observer(x,mask,a,d,e)


def _correction_panel(model, observers, refs, *, seed, draws, options, output, split):
    import networkx as nx
    rows=[]
    records=model.domain_adapter.encode(refs)
    actual_refs=[nx.convert_node_labels_to_integers(g) for g in model.domain_adapter.graphs(refs)]
    q=np.repeat(np.stack([r.condition for r in records]),draws,axis=0)
    plan=model.planner(q)
    old=model.context.settings
    model.context.settings=replace(old,steps=0)
    try:base=model.propose(q,seed=seed)
    finally:model.context.settings=old
    x,m,query,target=pack_rows(base,plan.reverse_target,model.device)
    for name,observer,radius in options:
        start=perf_counter()
        if name=="uncorrected":
            z=x
        elif name=="default":
            z=model.context.correct(x,m,target)
        else:
            if observer!="original" and hasattr(observers[observer],"error_for"):
                z=bounded_context_projection(model.context,x,m,target,radius=radius,steps=18,
                    objective=observers[observer].error_for(model,query))
            else:
                ctx=model.context if observer=="original" else _ObserverCorrection(model,observers[observer],query)
                z=bounded_context_projection(ctx,x,m,target,radius=radius,steps=18)
        with torch.no_grad():
            shift=((z-x).square().sum((1,2))/(m.sum(1)*x.shape[-1])).sqrt().cpu().numpy()
            proposals=redraw_head(model,base,z,m,query)
        projection_time=perf_counter()-start
        with FeasibilityRepair.resolve(model,0,None,seed,workers=1) as dec:
            candidates=dec.decode_many(proposals)
        data=[]
        for i,(p,c) in enumerate(zip(proposals,candidates)):
            j=i//draws
            alignment,rmse=match_nodes(records[j].nodes,p.nodes)
            data.append(dict(query=j,draw=i%draws,shift_rmse=float(shift[i]),embedding_rmse=rmse,
                **graph_row(model,actual_refs[j],records[j],p,c,alignment,plan.reverse_target[i])))
        frame=pd.DataFrame(data)
        frame.to_csv(output/f"{split}_{name}.csv",index=False)
        grouped=frame.groupby("query")
        row=dict(arm=name,projection_seconds=projection_time,seconds=perf_counter()-start,
                 **{k:float(grouped[k].mean().mean()) for k in
                    ("relative_l2","valid","feasible","violations","relative_context_error","shift_rmse","decoded")})
        rows.append(row)
        pd.DataFrame(rows).to_csv(output/f"{split}.csv",index=False)
        print(split,row,flush=True)
    return pd.DataFrame(rows)


def run_soft_graph_study(arm,output,*,examples=1024,draws_per_train=2,steps=1000,
                          device="cpu",seed=3971,workers=2):
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    protocol,_,train,val,test=_study_data(arm)
    model=NodeField.load(arm/"model.pkl",device=device)
    model.head.eval().requires_grad_(False)
    model.context.eval().requires_grad_(False)
    rng=np.random.default_rng(seed-5)
    idx=rng.choice(len(train),min(len(train),examples),replace=False)
    selection=[train[i] for i in idx]
    model.domain_adapter.workers=workers
    (output/"protocol.json").write_text(json.dumps(dict(source=str(arm.resolve()),
        examples=len(selection),draws_per_train=draws_per_train,steps=steps,
        train_seed=seed-4,validation_seed=seed,test_seed=seed+1,protocol=protocol),indent=2))
    cache=output/"observed_rows.pt"
    if cache.exists():
        training,development,heldout=torch.load(cache,map_location="cpu",weights_only=True)
    else:
        training=_proposal_rows(model,np.repeat(model.domain_adapter.conditions(selection),draws_per_train,axis=0),
                                seed=seed-4,workers=workers)
        development=_proposal_rows(model,np.repeat(model.domain_adapter.conditions(val),3,axis=0),seed=seed,workers=workers)
        heldout=_proposal_rows(model,np.repeat(model.domain_adapter.conditions(test),3,axis=0),seed=seed+1,workers=workers)
        torch.save((training,development,heldout),cache)
    model.domain_adapter.workers=1
    observers={}
    for name,graph_aware in [("set",False),("soft_graph",True)]:
        observers[name],hist=_fit_observer(model,training,development,graph_aware=graph_aware,
                                           steps=steps,seed=seed-3,device=device)
        hist.to_csv(output/f"{name}_training.csv",index=False)
        torch.save(dict(config=observers[name].config,weights=observers[name].state_dict()),output/f"{name}.pt")
    for split,data in (("validation",development),("test",heldout)):
        audit=observer_audit(model,observers,data,device)
        audit.to_csv(output/f"{split}_observer_audit.csv",index=False)
        print(split,audit.to_string(index=False),flush=True)
    options=[("uncorrected","original",0.),("default","original",0.)]
    options += [(f"{name}_{radius:g}",name,radius) for name in ("original","set","soft_graph")
                for radius in (.05,.15,.30)]
    val_table=_correction_panel(model,observers,val,seed=seed,draws=3,options=options,output=output,split="validation")
    baseline=val_table[val_table.arm=="default"].iloc[0]
    eligible=val_table[val_table.feasible>=max(0,baseline.feasible-.025)]
    best=eligible.sort_values(["relative_l2","violations"]).iloc[0].arm
    chosen=[v for v in options if v[0] in ("default","uncorrected",best)]
    (output/"selected.json").write_text(json.dumps(dict(selected=best,baseline="default",support_margin=.025),indent=2))
    test_table=_correction_panel(model,observers,test,seed=seed+1,draws=3,options=chosen,output=output,split="test")
    return val_table,test_table
