"""Learn the forward context-to-node moment anchor and test actual fidelity.

This is intentionally distinct from set-to-context feedback. Graphs may
share a condition, but their aggregate latent feature populations can still
be predicted reasonably well. Centering an unordered node set towards this
prediction preserves all pairwise coordinate differences.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from nodefield import NodeField
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .conditioning_feedback_study import (
    VALIDATION_SEED,TEST_SEED,_worker_limits,load_replay,METRICS,
)
from .error_sources import graph_row,match_nodes


def _moments(x,mask):
    m=mask[...,None]
    n=m.sum(1).clamp_min(1)
    mean=(x*m).sum(1)/n
    std=(((x-mean[:,None]).square()*m).sum(1)/n).clamp_min(1e-5).sqrt()
    return torch.cat((mean,std.log()),dim=-1)


def _data(batches):
    q=torch.cat([b.q for b in batches]).numpy()
    moments=torch.cat([_moments(b.nodes,b.mask) for b in batches]).numpy()
    return q,moments


def fit_moment_predictor(data,*,alphas=(.1,1.,10.,100.,1000.)):
    q,m=_data(data['batches'])
    vq,vm=_data(data['validation_batches'])
    dim=m.shape[-1]//2
    rows=[];best=None;key=np.inf
    for alpha in alphas:
        estimator=Ridge(alpha=alpha,solver='lsqr',max_iter=500,tol=1e-4).fit(q,m)
        v=estimator.predict(vq)
        mean_rmse=float(np.sqrt(np.mean((v[:,:dim]-vm[:,:dim])**2)))
        scale_rmse=float(np.sqrt(np.mean((v[:,dim:]-vm[:,dim:])**2)))
        rows.append(dict(alpha=alpha,mean_rmse=mean_rmse,log_std_rmse=scale_rmse))
        if mean_rmse<key:
            best=estimator;key=mean_rmse
    return best,pd.DataFrame(rows)


@torch.no_grad()
def _redecode(model,proposals,moved):
    n=np.asarray([p.node_count for p in proposals])
    width=max(n);d=moved[0].shape[-1]
    x=np.zeros((len(proposals),width,d),np.float32);mask=np.arange(width)[None]<n[:,None]
    for i,z in enumerate(moved):x[i,:len(z)]=z
    q=np.stack([p.condition for p in proposals])/np.asarray(model.condition_scale)
    xt=torch.as_tensor(x,device=model.device);qt=torch.as_tensor(q,dtype=torch.float32,device=model.device)
    mt=torch.as_tensor(mask,device=model.device)
    label,degree,edge=(v.cpu().numpy() for v in model.head.predict(xt if model.head_transform is None else model.head_transform(xt),qt,mt))
    return [replace(p,nodes=z,node_probabilities=label[i,:n[i]],degrees=degree[i,:n[i]],
                    edge_probabilities=edge[i,:n[i],:n[i]]) for i,(p,z) in enumerate(zip(proposals,moved))]


def _panel(model,refs,*,seed,draws):
    import networkx as nx
    a=model.domain_adapter
    records=a.encode(refs)
    graphs=[nx.convert_node_labels_to_integers(g) for g in a.graphs(refs)]
    cond=np.repeat(np.stack([r.condition for r in records]),draws,axis=0)
    proposals=model.propose(cond,seed=seed)
    plan=model.planner(cond)
    return cond,proposals,plan,records,graphs


def _correct(proposals,predictor,cond,scale,*,mean_fraction,std_fraction,max_rmse):
    moments=predictor.predict(cond/np.asarray(scale));dim=proposals[0].nodes.shape[-1]
    moved=[];drifts=[];before=[];after=[]
    for p,target in zip(proposals,moments):
        z=p.nodes;u=z.mean(0);std=np.maximum(z.std(0),1e-3)
        factor=np.exp(target[dim:])/std
        shift=mean_fraction*(target[:dim]-u)+std_fraction*(z-u)*(np.clip(factor,.5,2.)-1.)
        rmse=np.sqrt(np.mean(shift**2))
        if max_rmse is not None:shift*=min(1.,max_rmse/max(rmse,1e-12))
        y=z+shift
        moved.append(y.astype(np.float32))
        drifts.append(float(np.sqrt(np.mean(shift**2))))
        before.append(float(np.sqrt(np.mean((u-target[:dim])**2))))
        after.append(float(np.sqrt(np.mean((y.mean(0)-target[:dim])**2))))
    return moved,np.asarray(drifts),np.asarray(before),np.asarray(after)


def _measure(model,panel,variant,predictor,out,*,seed):
    cond,p,plan,records,refs=panel
    name,mf,sf,radius=variant
    t0=perf_counter()
    moved,drift,before,after=_correct(p,predictor,cond,model.condition_scale,mean_fraction=mf,
                                     std_fraction=sf,max_rmse=radius)
    packets=p if mf==sf==0 else _redecode(model,p,moved)
    decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=1)
    candidates=decoder.decode_many(packets)
    rows=[];draws=len(cond)//len(records)
    for k,(proposal,candidate) in enumerate(zip(packets,candidates)):
        i,j=divmod(k,draws)
        truth=records[i];ref=refs[i]
        align,ermse=match_nodes(truth.nodes,proposal.nodes)
        rows.append(dict(query=i,draw=j,embedding_rmse=ermse,latent_drift=drift[k],
                         moment_rmse_before=before[k],moment_rmse_after=after[k],
                         **graph_row(model,ref,truth,proposal,candidate,align,plan.reverse_target[k])))
    t=pd.DataFrame(rows)
    t.to_csv(out/f'{name}_draws.csv',index=False)
    return dict(variant=name,mean_fraction=mf,std_fraction=sf,radius=radius,
        seconds=perf_counter()-t0,**{k:float(t.groupby('query')[k].mean().mean())
        for k in (*METRICS,'latent_drift','moment_rmse_before','moment_rmse_after') if k in t})


def moment_projection_study(arm,cache,output,*,device='mps',workers=2,draws=3,test=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    data=load_replay(cache)
    predictor,audit=fit_moment_predictor(data)
    audit.to_csv(out/'moment_prediction.csv',index=False)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    panel=_panel(model,data['val'],seed=VALIDATION_SEED,draws=draws)
    configs=[('baseline',0.,0.,None)]
    for mf in (.1,.25,.5,1.):
        for r in (.05,.15):
            configs.append((f'mean{mf:g}_radius{r:g}',mf,0.,r))
    for mf,sf in ((0.,.25),(.25,.25),(.5,.25)):
        configs.append((f'mean{mf:g}_std{sf:g}',mf,sf,.15))
    rows=[]
    for variant in configs:
        result=_measure(model,panel,variant,predictor,out,seed=VALIDATION_SEED)
        rows.append(result)
        pd.DataFrame(rows).to_csv(out/'validation.csv',index=False)
        print(result,flush=True)
    baseline=rows[0]
    selected=min((r for r in rows if r['valid']>=baseline['valid']-.1 and
        r['feasible']>=baseline['feasible']-.05),key=lambda r:r['relative_l2'])
    report=dict(moment_predictor_alpha=float(predictor.alpha),selected=selected,baseline=baseline)
    if test:
        final=out/'test';final.mkdir(exist_ok=True)
        panel=_panel(model,data['test'],seed=TEST_SEED,draws=draws)
        for name in sorted(set(('baseline',selected['variant']))):
            config=next(c for c in configs if c[0]==name)
            report['test_'+name]=_measure(model,panel,config,predictor,final,seed=TEST_SEED)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print('Selected moment projection',report,flush=True)
    return report


def confirm_moment_projection(arm,cache,output,*,mean_fraction=.25,std_fraction=0.,
                              radius=.05,device='cpu',workers=2,draws=3,
                              include_validation=False):
    """Confirm a preselected correction on a separate panel without a sweep."""
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    data=load_replay(cache)
    predictor,audit=fit_moment_predictor(data)
    audit.to_csv(out/'moment_prediction.csv',index=False)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    _worker_limits(model,workers)
    configs=[('baseline',0.,0.,None),('selected',mean_fraction,std_fraction,radius)]
    results={}
    for split,seed in ([('validation',VALIDATION_SEED)] if include_validation else [])+[('test',TEST_SEED)]:
        dest=out/split;dest.mkdir(exist_ok=True)
        panel=_panel(model,data['val' if split=='validation' else 'test'],seed=seed,draws=draws)
        results[split]=[_measure(model,panel,config,predictor,dest,seed=seed) for config in configs]
        print(split,pd.DataFrame(results[split]).to_string(index=False),flush=True)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    return results
