"""Differentiable, permutation-invariant reverse mapping from node sets to conditions.

The estimator sees only node features and presence masks; domain-specific
labels, motif slots, graph edges, and the target condition are not inputs.
"""
from __future__ import annotations
import torch
from torch import nn

class NodeSetConditionEstimator(nn.Module):
    def __init__(self,node_dim,condition_dim,width=96,layers=2,heads=4):
        super().__init__();self.config=dict(node_dim=node_dim,condition_dim=condition_dim,width=width,layers=layers,heads=heads)
        self.register_buffer('x_mean',torch.zeros(node_dim));self.register_buffer('x_std',torch.ones(node_dim))
        self.register_buffer('q_mean',torch.zeros(condition_dim));self.register_buffer('q_std',torch.ones(condition_dim))
        self.input=nn.Sequential(nn.Linear(node_dim,width),nn.GELU(),nn.Linear(width,width))
        if layers:
            layer=nn.TransformerEncoderLayer(width,heads,2*width,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
            self.context=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        else:self.context=None
        self.output=nn.Sequential(nn.Linear(3*width+1,2*width),nn.LayerNorm(2*width),nn.GELU(),nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,condition_dim))
    def fit_normalizers(self,x,mask,q):
        with torch.no_grad():
            active=x[mask];self.x_mean.copy_(active.mean(0));self.x_std.copy_(active.std(0,unbiased=False).clamp_min(.02));self.q_mean.copy_(q.mean(0));self.q_std.copy_(q.std(0,unbiased=False).clamp_min(1e-6))
        return self
    def pooled_features(self,x,mask):
        h=self.input(torch.where(mask[...,None],(x-self.x_mean)/self.x_std,0.))
        if self.context is not None:h=self.context(h,src_key_padding_mask=~mask)
        m=mask[...,None];n=m.sum(1).clamp_min(1);avg=(h*m).sum(1)/n
        variance=((h-avg[:,None]).square()*m).sum(1)/n
        maximum=h.masked_fill(~m,float('-inf')).amax(1)
        return torch.cat((avg,(variance+1e-6).sqrt(),maximum,n.float().log1p()),dim=-1)
    def normalized_prediction(self,x,mask):return self.output(self.pooled_features(x,mask))
    def forward(self,x,mask):return self.normalized_prediction(x,mask)*self.q_std+self.q_mean


@torch.enable_grad()
def refine_node_conditions(models,initial,mask,target,*,steps=30,lr=.01,anchor=2.,radius=.5,agreement=.25,support_loss=None,support_weight=0.):
    """Anchored, bounded latent inference. Never inspect graph or grammar.

    Optimize ensemble normalized condition error with disagreement penalty
    and normalized displacement. Limits are in train feature-standardized
    coordinates, not instance-specific ground truth. Return best objective
    iterate per graph, including the original.
    """
    if isinstance(models,nn.Module):models=[models]
    if not models:raise ValueError('At least one estimator is required')
    for model in models:model.eval()
    x0=initial.detach();scale=models[0].x_std;d=torch.zeros_like(x0,requires_grad=True);m=mask[...,None];n=m.sum(1).clamp_min(1)
    def objective(delta):
        x=x0+delta*scale*m;p=torch.stack([(model(x,mask)-target)/model.q_std for model in models]);error=p.square().mean((0,2));disagreement=p.var(0,unbiased=False).mean(-1);displacement=(delta.square()*m).sum((1,2))/(n[:,0]*x.shape[-1]);loss=error+agreement*disagreement+anchor*displacement
        if support_loss is not None and support_weight:loss=loss+support_weight*support_loss(x,mask,target)
        return loss
    opt=torch.optim.Adam([d],lr=lr);best=d.detach().clone();best_loss=objective(d).detach()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True);loss=objective(d);grad=torch.autograd.grad(loss.mean(),d)[0];d.grad=grad;opt.step()
        with torch.no_grad():
            d.clamp_(-radius,radius);d.mul_(m);now=objective(d);improved=now<best_loss;best[improved]=d[improved];best_loss=torch.minimum(best_loss,now)
    return (x0+best*scale*m).detach()


class PooledReverseEstimator(nn.Module):
    """Generic differentiable pooled regression, optionally random features.

    This baseline learns the mapping from set statistics; it has no known
    root-sum coefficient, condition input or graph/topology access.
    """
    def __init__(self,node_dim=96,condition_dim=2048,moments=True,random_features=0):
        super().__init__();self.config=dict(kind="pooled_ridge",node_dim=node_dim,condition_dim=condition_dim,moments=moments,random_features=random_features)
        self.moments=moments;self.random_features=random_features;d=node_dim*(3 if moments else 1)+1
        self.register_buffer("x_mean",torch.zeros(node_dim));self.register_buffer("x_std",torch.ones(node_dim))
        self.register_buffer("q_mean",torch.zeros(condition_dim));self.register_buffer("q_std",torch.ones(condition_dim))
        self.register_buffer("feature_mean",torch.zeros(d));self.register_buffer("feature_std",torch.ones(d))
        self.register_buffer("omega",torch.zeros(d,random_features));self.register_buffer("phase",torch.zeros(random_features))
        self.output=nn.Linear(d+random_features,condition_dim)
    def pool(self,x,mask):
        n=mask.sum(1).clamp_min(1);m=mask[...,None]
        h=torch.where(m,(x-self.x_mean)/self.x_std,0.)
        mean=h.sum(1)/n[:,None]
        parts=[mean]
        if self.moments:
            variance=((h-mean[:,None]).square()*m).sum(1)/n[:,None]
            maximum=h.masked_fill(~m,float("-inf")).amax(1)
            parts.extend([(variance+1e-6).sqrt(),maximum])
        return torch.cat([*parts,n.float().log1p()[:,None]],-1)
    def features(self,x,mask):
        f=(self.pool(x,mask)-self.feature_mean)/self.feature_std
        if self.random_features:
            f=torch.cat([f,(2./self.random_features)**.5*torch.cos(f@self.omega+self.phase)],-1)
        return f
    def forward(self,x,mask):
        return self.output(self.features(x,mask))
