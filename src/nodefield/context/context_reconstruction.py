"""One context reconstruction setting: exact sum, learned linear or nonlinear.

The mode determines how a node set reconstructs its conditioning context.
A trained reverse estimator is required for learned modes. The same object
supplies a differentiable training loss, inference correction, and actual
graph re-embedding feedback. No graph-family or kernel assumption is made.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from nodefield.context.condition_projection import project_set_condition
from nodefield.context.condition_feedback import PredictedConditionFeedback
from nodefield.context.node_set_condition import NodeSetConditionEstimator, PooledReverseEstimator

CONTEXT_RECONSTRUCTION_MODES=('sum','linear','nonlinear')
# "none" is an explicit unconstrained ablation, not a reconstruction model.
def context_mode(mode,additive_dim=0):
    if isinstance(mode,ContextReconstruction):mode=mode.mode
    if mode is None:mode='sum' if additive_dim else 'none'
    if mode not in (*CONTEXT_RECONSTRUCTION_MODES,'none'):
        raise ValueError(f'Unknown context_reconstruction: {mode!r}')
    return mode

@dataclass(frozen=True)
class ContextReconstructionSettings:
    context_reconstruction:str
    estimator_path:str|None=None
    target_per_node:bool=False
    steps:int=6
    max_rmse:float|None=.025
    damping:float=1e-4
    def __post_init__(self):
        if self.context_reconstruction not in CONTEXT_RECONSTRUCTION_MODES:
            raise ValueError('Select sum, linear or nonlinear')
        if self.steps<0 or self.damping<0 or (self.max_rmse is not None and self.max_rmse<0):
            raise ValueError('Invalid correction settings')

class LinearContextEstimator(nn.Module):
    """Affine regression from summed node coordinates and population size.

    The exact sum is the identity-weight special case. Count permits an
    intercept per node (e.g. undoing standardization). No nonlinear pooling
    or node interactions are introduced.
    """
    def __init__(self,node_dim,condition_dim):
        super().__init__()
        self.config=dict(kind='linear_sum',node_dim=node_dim,condition_dim=condition_dim)
        self.register_buffer('feature_mean',torch.zeros(node_dim+1))
        self.register_buffer('feature_std',torch.ones(node_dim+1))
        self.register_buffer('q_std',torch.ones(condition_dim))
        self.register_buffer('x_std',torch.ones(node_dim))
        self.output=nn.Linear(node_dim+1,condition_dim)
    def pool(self,x,mask):
        return torch.cat(((x*mask[...,None]).sum(1),mask.sum(1,keepdim=True).to(x.dtype)),1)
    def forward(self,x,mask):return self.output((self.pool(x,mask)-self.feature_mean)/self.feature_std)
    @torch.no_grad()
    def fit(self,x,mask,target,alpha=1e-6):
        if alpha<0:raise ValueError('Regularization must be nonnegative')
        p=self.pool(x,mask)
        self.feature_mean.copy_(p.mean(0));self.feature_std.copy_(p.std(0,unbiased=False).clamp_min(1e-6))
        self.q_std.copy_(target.std(0,unbiased=False).clamp_min(1e-6))
        self.x_std.copy_(x[mask].std(0,unbiased=False).clamp_min(.02))
        # The small closed-form solve uses float64 on CPU; MPS does not
        # support casting to float64 on the accelerator itself.
        f=((p-self.feature_mean)/self.feature_std).cpu().double()
        y=target.cpu().double();mean=y.mean(0)
        if alpha:
            beta=torch.linalg.solve(f.T@f+alpha*torch.eye(f.shape[1],dtype=f.dtype),f.T@(y-mean))
        else:beta=torch.linalg.lstsq(f,y-mean,driver='gelsd').solution
        self.output.weight.copy_(beta.T.to(self.output.weight))
        self.output.bias.copy_(mean.to(self.output.bias))
        return self.eval()

def load_context_estimator(path,device='cpu'):
    ck=torch.load(Path(path),map_location='cpu',weights_only=True)
    cfg=dict(ck['config']);kind=cfg.pop('kind',None)
    if kind=='linear_sum':model=LinearContextEstimator(**cfg)
    elif kind=='pooled_ridge':model=PooledReverseEstimator(**cfg)
    elif kind is None:model=NodeSetConditionEstimator(**cfg)
    else:raise ValueError(f'Unknown context estimator kind: {kind}')
    model.load_state_dict(ck['state'],strict=True)
    return model.to(device).eval().requires_grad_(False)

def estimator_mode(estimator):
    if isinstance(estimator,LinearContextEstimator):return 'linear'
    if isinstance(estimator,PooledReverseEstimator) and not estimator.moments and not estimator.random_features:return 'linear'
    return 'nonlinear'

class ContextReconstruction(nn.Module):
    """Frozen reverse map and its three common uses.

    Targets are the original requested context. For estimators trained on
    per-node contexts (e.g. raw molecular NSPPK / N), target_per_node=True
    applies the same normalization consistently in loss and correction.
    """
    def __init__(self,settings:ContextReconstructionSettings,estimator=None,*,local_dim=None,scale=None):
        super().__init__();self.settings=settings;self.mode=settings.context_reconstruction;self.local_dim=local_dim
        estimators=[] if estimator is None else list(estimator) if isinstance(estimator,(list,tuple)) else [estimator]
        if self.mode=='sum' and estimators:raise ValueError('Exact sum needs no learned estimator')
        if self.mode!='sum' and not estimators:raise ValueError(f'{self.mode} requires a fitted reverse estimator')
        for model in estimators:
            if estimator_mode(model)!=self.mode:raise ValueError(f'Estimator does not match {self.mode} mode')
            model.eval().requires_grad_(False)
        self.estimators=nn.ModuleList(estimators)
        if scale is None and estimators:scale=estimators[0].q_std.detach().clone()
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32) if scale is not None else torch.empty(0))
    @classmethod
    def from_settings(cls,settings,*,local_dim=None,device='cpu'):
        model=None if settings.estimator_path is None else load_context_estimator(settings.estimator_path,device)
        return cls(settings,model,local_dim=local_dim).to(device)
    def _predict(self,x,mask,target_dim=None):
        if self.mode=='sum':
            local=self.local_dim if self.local_dim is not None else x.shape[-1]-target_dim
            return (x[...,local:]*mask[...,None]).sum(1)
        return torch.stack([m(x,mask) for m in self.estimators]).mean(0)
    def _target(self,target,mask):
        return target/mask.sum(1,keepdim=True).clamp_min(1) if self.settings.target_per_node and self.mode!='sum' else target
    def predict(self,x,mask,target_dim=None):
        pred=self._predict(x,mask,target_dim)
        return pred*mask.sum(1,keepdim=True) if self.settings.target_per_node and self.mode!='sum' else pred
    def loss(self,x,mask,target):
        target=self._target(target,mask)
        if self.estimators:
            losses=[]
            for estimator in self.estimators:
                pred=estimator(x,mask)
                if pred.shape!=target.shape:raise ValueError("Context dimensions do not match")
                scale=estimator.q_std.to(x)
                losses.append(((pred-target)/scale).square().mean())
            return torch.stack(losses).mean()
        pred=self._predict(x,mask,target.shape[-1])
        if pred.shape!=target.shape:raise ValueError('Context dimensions do not match')
        scale=self.scale.to(x) if self.scale.numel() else torch.ones_like(target[0])
        return ((pred-target)/scale).square().mean()
    def correct(self,x,mask,target):
        if self.mode=='sum':
            from nodefield.generation.joint_set import project_root_sum
            local=self.local_dim if self.local_dim is not None else x.shape[-1]-target.shape[-1]
            return project_root_sum(x,mask,target,local)
        normalized=self._target(target,mask)
        scale=self.scale.to(x) if self.scale.numel() else torch.ones_like(normalized[0])
        steps=self.settings.steps
        if normalized.shape[-1]<=64:
            return project_set_condition(lambda z,m:self._predict(z,m),x,mask,normalized,scale=scale,
                      steps=steps,damping=self.settings.damping,max_rmse=self.settings.max_rmse).nodes
        # High-dimensional maps: avoid a dense condition Jacobian. Bounded
        # first-order least-change optimization uses the same reverse loss.
        origin=x.detach();z=origin.clone();valid=mask[...,None]
        with torch.enable_grad():
            for _ in range(steps):
                z=z.detach().requires_grad_(True)
                errors=((self._predict(z,mask)-normalized)/scale).square().mean(-1)
                grad=torch.autograd.grad(errors.sum(),z)[0]*valid
                norm=grad.square().sum((1,2)).sqrt().clamp_min(1e-12)
                delta=-.01*grad/norm[:,None,None]
                with torch.no_grad():
                    candidate=z+delta
                    shift=(candidate-origin)*valid
                    if self.settings.max_rmse is not None:
                        rmse=(shift.square().sum((1,2))/(mask.sum(1)*x.shape[-1])).sqrt()
                        shift=shift*(self.settings.max_rmse/rmse.clamp_min(1e-12)).clamp_max(1)[:,None,None]
                    candidate=origin+shift
                    improved=((self._predict(candidate,mask)-normalized)/scale).square().mean(-1)<errors.detach()
                    z=torch.where(improved[:,None,None],candidate,z.detach())
        return z.detach()
    def feedback_term(self,target,weight=1.,node_count=None):
        q=np.asarray(target,float)
        def predict(batch):
            device=self.scale.device
            with torch.no_grad():
                x=torch.as_tensor(batch.extras['node_embeddings'],dtype=torch.float32,device=device)
                m=torch.ones(x.shape[:2],dtype=torch.bool,device=device)
                return self.predict(x,m,len(q)).cpu().numpy()
        # Graph-reconstruction batches have a common fixed population; caller
        # can supply the correct raw-target scale to compose other terms.
        scale=self.scale.detach().cpu().numpy() if self.scale.numel() else np.ones_like(q)
        if self.settings.target_per_node and self.mode!="sum":
            if node_count is None or node_count<=0:raise ValueError("Per-node reverse estimator needs a supplied node count for raw feedback")
            scale=scale*node_count
        return PredictedConditionFeedback(q,predict,scale,weight=weight,name='context_reconstruction')

def checkpoint_context_mode(checkpoint,additive_dim=0):
    """Read archived checkpoints. New writers only store the named mode."""
    if 'context_reconstruction' in checkpoint:return context_mode(checkpoint['context_reconstruction'],additive_dim)
    # One read-time metadata migration, no legacy runtime option.
    if 'project_additive' in checkpoint:
        if checkpoint['project_additive']:return 'sum'
        if checkpoint.get('projected_reverse_weight',0):return 'linear'
        if checkpoint.get('reverse_weight',0):return 'nonlinear'
        return 'none'
    return context_mode(checkpoint.get('config',{}).get('context_reconstruction'),additive_dim)
