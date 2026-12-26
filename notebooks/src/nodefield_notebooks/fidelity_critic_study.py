"""Scalar oracle-feedback alternative to reconstructing all context coordinates.

Train on actual realized distance to the requested condition, including
paired, local changes at the same conditioning vector. The learned critic
receives soft decoder evidence and the requested context, not the hidden
reference. Its only teacher is the observed conditioning discrepancy.
"""
from pathlib import Path
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from nodefield import NodeField
from .abstract_anchor_refinement import _study_data
from .soft_graph_context_study import (ProposalContextObserver, head_probabilities,
                                      _relative,_correction_panel)


class FidelityCritic(nn.Module):
    """Estimate expected realized relative L2, with an optional local ranking loss."""
    def __init__(self,observer,width=96):
        super().__init__()
        self.observer=observer
        qdim=observer.config["condition_dim"]
        self.query=nn.Sequential(nn.Linear(qdim,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        pooled=3*observer.config["width"]+1
        self.score=nn.Sequential(nn.Linear(pooled+width+1,2*width),nn.LayerNorm(2*width),
                                 nn.GELU(),nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,1))
    def forward(self,x,m,a,d,e,q):
        features=self.observer.pooled_features(x,m,a,d,e)
        prediction=self.observer.readout(features)*self.observer.q_scale+self.observer.q_mean
        proxy=_relative(prediction,q).clamp_min(1e-12).sqrt()
        qfeature=self.query(q/q.norm(dim=1,keepdim=True).clamp_min(1e-8))
        return F.softplus(self.score(torch.cat((features,qfeature,proxy[:,None]),-1)).squeeze(-1))
    def error_for(self,model,q):
        def error(x,mask):
            a,d,e=head_probabilities(model,x,mask,q)
            return self(x,mask,a,d,e,q)
        return error


def _score(net,data):
    return net(*data[:5],data[6])


@torch.no_grad()
def audit(net,base,pair):
    bp,pp=_score(net,base),_score(net,pair)
    bactual,pactual=_relative(base[5],base[6]).sqrt(),_relative(pair[5],pair[6]).sqrt()
    shift=(pactual-bactual).cpu().numpy()
    est=(pp-bp).cpu().numpy()
    changed=np.abs(shift)>1e-6
    return dict(scalar_mae=float((pp-pactual).abs().mean()),
                scalar_correlation=float(np.corrcoef(pp.cpu().numpy(),pactual.cpu().numpy())[0,1]),
                delta_mae=float(np.mean(np.abs(shift-est))),
                direction_accuracy=float((np.sign(shift[changed])==np.sign(est[changed])).mean()),
                delta_correlation=float(np.corrcoef(shift,est)[0,1]))


def fit_critic(observer,train_base,train_pair,val_base,val_pair,*,weight,steps,seed,device):
    torch.manual_seed(seed)
    net=FidelityCritic(deepcopy(observer).requires_grad_(True)).to(device)
    train=tuple(t.to(device) for t in train_pair);base=tuple(t.to(device) for t in train_base)
    vb=tuple(t.to(device) for t in val_base);vp=tuple(t.to(device) for t in val_pair)
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=5e-4)
    rows=[];best=None;best_key=float("inf")
    for step in range(1,steps+1):
        ix=torch.as_tensor(rng.integers(len(train[0]),size=96),device=device)
        b=[v[ix] for v in base];p=[v[ix] for v in train]
        bp,pp=_score(net,b),_score(net,p)
        bt,pt=_relative(b[5],b[6]).sqrt(),_relative(p[5],p[6]).sqrt()
        delta=pt-bt
        absolute=((bp-bt).square().mean()+(pp-pt).square().mean())*.5
        # Fit both calibrated differences and their direction; repeated no-change
        # pairs retain a zero-difference target without a classification label.
        difference=(pp-bp)-delta
        changed=delta.abs()>1e-6
        direction=F.softplus(-(pp-bp)*delta.sign()/0.05)
        rank=(direction*changed).sum()/changed.sum().clamp_min(1)
        loss=absolute+weight*(difference.square().mean()+.02*rank)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        if step%100==0 or step==steps:
            result=audit(net,vb,vp)
            score=result["scalar_mae"]+result["delta_mae"]
            if score<best_key:
                best_key=score;best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            row=dict(weight=weight,step=step,loss=float(loss.detach()),**result)
            rows.append(row);print("Critic",row,flush=True)
    net.load_state_dict(best)
    return net.eval().requires_grad_(False),pd.DataFrame(rows)


def fidelity_critic_study(arm,observed_cache,counterfactual_cache,output,*,steps=800,
                          weights=(0.,1.,5.),device="cpu",seed=3971):
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    _,_,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/"model.pkl",device=device)
    model.domain_adapter.workers=1;model.head.eval().requires_grad_(False)
    base=torch.load(observed_cache,map_location="cpu",weights_only=True)
    pairs=torch.load(counterfactual_cache,map_location="cpu",weights_only=False)
    aligned=[(tuple(t[ix] for t in data),perturb) for data,(ix,perturb) in zip(base,pairs)]
    (tb,tp),(vb,vp),(hb,hp)=aligned
    prior=torch.load(Path(observed_cache).parent/"soft_graph.pt",map_location=device,weights_only=True)
    observer=ProposalContextObserver(**prior["config"]).to(device)
    observer.load_state_dict(prior["weights"])
    critics={};audits=[]
    for weight in weights:
        name=f"critic_{weight:g}"
        net,hist=fit_critic(observer,tb,tp,vb,vp,weight=weight,steps=steps,seed=seed-11,device=device)
        hist.to_csv(output/f"{name}_training.csv",index=False)
        torch.save(dict(observer_config=observer.config,weights=net.state_dict()),output/f"{name}.pt")
        critics[name]=net
        for split,b,p in (("validation",vb,vp),("test",hb,hp)):
            audits.append(dict(critic=name,split=split,**audit(net,tuple(t.to(device) for t in b),
                                                                   tuple(t.to(device) for t in p))))
        pd.DataFrame(audits).to_csv(output/"critic_pair_audit.csv",index=False)
    options=[("default","original",0.),("uncorrected","original",0.)]
    options += [(f"{name}_{radius:g}",name,radius) for name in critics for radius in (.05,.15,.30)]
    v=_correction_panel(model,critics,val,seed=seed,draws=3,options=options,output=output,split="validation")
    baseline=v[v.arm=="default"].iloc[0]
    best=v[v.feasible>=max(0,baseline.feasible-.025)].sort_values(["relative_l2","violations"]).iloc[0].arm
    (output/"selected.json").write_text(json.dumps(dict(source=str(arm.resolve()),selected=best,
        baseline="default",support_margin=.025,steps=steps,weights=list(weights),
        validation_seed=seed,test_seed=seed+1),indent=2))
    return v,_correction_panel(model,critics,test,seed=seed+1,draws=3,
        options=[o for o in options if o[0] in ("default","uncorrected",best)],output=output,split="test")
