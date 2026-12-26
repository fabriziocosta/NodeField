"""Permutation-equivariant conditional flow matching of unordered node sets."""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from nodefield.context.context_reconstruction import context_mode
from nodefield.generation.joint_set import graph_balanced_mse, project_root_sum
from nodefield.training.node_matching import align_node_sets


@dataclass(frozen=True)
class FlowMatch:
    """One simulation-free training path and its estimated terminal node set."""
    loss: torch.Tensor
    endpoint: torch.Tensor
    mask: torch.Tensor
    labels: torch.Tensor
    adjacency: torch.Tensor


class ConditionalGaussianPrior(nn.Module):
    """Exchangeable Gaussian particles centered by a learned request readout."""
    def __init__(self,feature_dim,node_dim):
        super().__init__()
        self.register_buffer("weight",torch.zeros(node_dim,feature_dim))
        self.register_buffer("bias",torch.zeros(node_dim))
        self.register_buffer("scale",torch.ones(node_dim))

    def forward(self,features):
        return F.linear(features,self.weight,self.bias),self.scale

    def particles(self,features,slots,counts):
        center,scale=self(features)
        return center[:,None],scale

    @torch.no_grad()
    def fit(self,features,means,sizes,within_sums,minimum_scale,*,alpha=10.):
        # Ridge estimates the conditional graph-average node embedding. The
        # remaining within-set variation is the exchangeable particle scale.
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        x=features.detach().cpu().numpy().astype(np.float64)
        y=means.detach().cpu().numpy().astype(np.float64)
        scaler=StandardScaler().fit(x)
        normalized=scaler.transform(x)
        estimator=Ridge(alpha=alpha,solver="cholesky").fit(normalized,y)
        weight=estimator.coef_/scaler.scale_
        bias=estimator.intercept_-weight@scaler.mean_
        predicted=estimator.predict(normalized)
        n=sizes.detach().cpu().numpy().astype(np.float64)
        within=within_sums.detach().cpu().numpy().astype(np.float64)
        scale=np.sqrt(np.maximum(0.,(within+n[:,None]*(y-predicted)**2).sum(0)/n.sum()))
        floor=minimum_scale.detach().cpu().numpy()
        self.weight.copy_(torch.as_tensor(weight).to(self.weight))
        self.bias.copy_(torch.as_tensor(bias).to(self.bias))
        self.scale.copy_(torch.as_tensor(np.maximum(scale,floor)).to(self.scale))
        return self


class TypedConditionalGaussianPrior(ConditionalGaussianPrior):
    """A conditional graph mean plus exchangeable category-specific offsets.

    Use only when the request planner supplies meaningful category slots.
    Shrunk category moments are fitted on observed nodes; the requested
    counts determine how category centers combine. All particles of a given
    type are exchangeable, without learned positions or graph serialization.
    """
    def __init__(self,feature_dim,node_dim,n_types):
        super().__init__(feature_dim,node_dim)
        self.n_types=n_types
        self.register_buffer("type_mean",torch.zeros(n_types,node_dim))
        self.register_buffer("type_scale",torch.ones(n_types,node_dim))

    @torch.no_grad()
    def fit_types(self,batches,global_mean,global_scale,*,shrinkage=20.):
        sums=torch.zeros_like(self.type_mean,device="cpu")
        squares=torch.zeros_like(sums)
        count=torch.zeros(self.n_types)
        for batch in batches:
            groups=batch.labels if batch.target_groups is None else batch.target_groups
            groups=groups[batch.mask].cpu().long()
            if self.n_types==1:
                groups=torch.zeros_like(groups)
            rows=batch.nodes[batch.mask].cpu()
            if len(groups) and (groups.min()<0 or groups.max()>=self.n_types):
                raise ValueError("Typed prior target categories disagree with slot vocabulary")
            sums.index_add_(0,groups,rows)
            squares.index_add_(0,groups,rows.square())
            count.index_add_(0,groups,torch.ones(len(groups)))
        gmean=global_mean.cpu()
        gscale=global_scale.cpu()
        norm=count[:,None]+shrinkage
        mean=(sums+shrinkage*gmean)/norm
        second=(squares+shrinkage*(gmean.square()+gscale.square()))/norm
        scale=(second-mean.square()).clamp_min(0.).sqrt().maximum(.05*gscale)
        self.type_mean.copy_(mean.to(self.type_mean))
        self.type_scale.copy_(scale.to(self.type_scale))
        return self

    def particles(self,features,slots,counts):
        center,_=self(features)
        expected=counts@self.type_mean/counts.sum(1,keepdim=True).clamp_min(1.)
        return self.type_mean[slots]+(center-expected)[:,None],self.type_scale[slots]


class AnchoredSetPrior(nn.Module):
    """Exchangeable perturbations of a frozen conditional set proposal.

    Canonically evaluate the anchor by type inventory and randomly assign its
    centers to particles of the same type. Each particle carries an independent
    Gaussian assignment key in addition to its Gaussian coordinate noise.
    Permuting the particles, keys, and types together permutes the prior
    exactly; the anchor does not need a serialization of target graphs.
    """
    def __init__(self,anchor,noise_scale):
        super().__init__()
        if not math.isfinite(noise_scale) or noise_scale<=0:
            raise ValueError("anchor noise_scale must be positive")
        self.anchor=deepcopy(anchor).eval().requires_grad_(False)
        self.noise_scale=float(noise_scale)

    @torch.no_grad()
    def forward(self,q,goal,n,e,counts,slots,mask,noise,scale,mode):
        # Canonical slots depend only on the invariant inventory.
        positions=torch.arange(slots.shape[1],device=q.device)[None,:,None]
        canonical=(positions>=counts.cumsum(1)[:,None]).sum(-1).clamp_max(counts.shape[1]-1)
        canonical=canonical.masked_fill(~mask,0)
        self.anchor.eval()
        centers,_=self.anchor(q,goal,n,e,counts,canonical,context_reconstruction=mode)
        keys=slots.to(q.dtype)+.5*noise[...,-1].sigmoid()
        keys=keys.masked_fill(~mask,counts.shape[1]+1.)
        order=keys.argsort(1)
        inverse=order.argsort(1)
        center=centers.gather(1,inverse[...,None].expand_as(centers))
        return center+self.noise_scale*scale*noise[...,:-1]


class ConditionalFlowSet(nn.Module):
    """A time-dependent velocity field on padded, unordered node sets.

    Each node starts with independent Gaussian noise in fitted coordinates.
    A shared state projection and positional-encoding-free self-attention
    predict velocity conditioned on the request, population, inventory and
    time. Permute active states and slot categories together: the output
    permutes identically. Noise, not a learned absolute slot index, breaks
    symmetry between particles.

    For an additive context, both endpoints lie on the affine sum constraint
    and velocity lies in its zero-sum tangent space. No graph kernel, grammar,
    chemistry or other condition-specific knowledge enters the field.
    """

    stochastic_in_eval = True

    def __init__(self, q_dim, node_dim, local_dim=None, capacity=20, width=128,
                 layers=3, heads=4, n_types=1, context_reconstruction=None,
                 flow_steps=6, flow_solver="euler", prior_mode="global", velocity_loss="normalized",
                 flow_temperature=1.,condition_projection_dim=None):
        super().__init__()
        local_dim = node_dim if local_dim is None else local_dim
        if not 0 <= local_dim <= node_dim:
            raise ValueError("local_dim must be within node dimensions")
        self._validate_solver(flow_steps, flow_solver)
        self._validate_temperature(flow_temperature)
        self.flow_temperature=float(flow_temperature)
        if prior_mode not in ("global","conditional_mean","typed_conditional"):
            raise ValueError("prior_mode must be global, conditional_mean or typed_conditional")
        if velocity_loss not in ("normalized","raw"):
            raise ValueError("velocity_loss must be normalized or raw")
        self.velocity_loss=velocity_loss
        self.node_dim, self.local_dim = node_dim, local_dim
        self.capacity, self.n_types = capacity, n_types
        self.context_reconstruction = context_mode(context_reconstruction, node_dim-local_dim)
        self.flow_steps, self.flow_solver = flow_steps, flow_solver
        self.config = dict(q_dim=q_dim, node_dim=node_dim, local_dim=local_dim, capacity=capacity,
                           width=width, layers=layers, heads=heads, n_types=n_types,
                           context_reconstruction=self.context_reconstruction,
                           flow_steps=flow_steps, flow_solver=flow_solver,prior_mode=prior_mode,velocity_loss=velocity_loss,
                           flow_temperature=flow_temperature,condition_projection_dim=condition_projection_dim)
        from .condition_projection import initialize_condition_projection
        projected_dim=initialize_condition_projection(self,q_dim,condition_projection_dim)
        condition_dim = projected_dim+node_dim-local_dim+n_types+2
        self.condition = nn.Sequential(nn.Linear(condition_dim, width*2),
                                       nn.LayerNorm(width*2), nn.GELU(), nn.Linear(width*2,width))
        self.state = nn.Linear(node_dim,width)
        self.atom = nn.Embedding(n_types,width)
        self.time = nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width))
        self.input_norm = nn.LayerNorm(width)
        layer = nn.TransformerEncoderLayer(width,heads,2*width,dropout=0.,
                                            activation="gelu",batch_first=True,norm_first=True)
        self.self_attention = nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,width*2),
                                    nn.GELU(),nn.Linear(width*2,node_dim))
        nn.init.normal_(self.output[-1].weight,std=.02)
        nn.init.zeros_(self.output[-1].bias)
        self.register_buffer("prior_mean",torch.zeros(node_dim))
        self.register_buffer("prior_scale",torch.ones(node_dim))
        if prior_mode=="typed_conditional":
            self.conditional_prior=TypedConditionalGaussianPrior(condition_dim,node_dim,n_types)
        elif prior_mode=="conditional_mean":
            self.conditional_prior=ConditionalGaussianPrior(condition_dim,node_dim)
        else:
            self.conditional_prior=None
        self.anchor_prior=None

    @staticmethod
    def _validate_solver(steps, solver):
        if isinstance(steps,bool) or not isinstance(steps,int) or steps < 1:
            raise ValueError("flow_steps must be a positive integer")
        if solver not in ("euler","heun"):
            raise ValueError("flow_solver must be 'euler' or 'heun'")

    @staticmethod
    def _validate_temperature(temperature):
        if not math.isfinite(temperature) or temperature<=0:
            raise ValueError("Flow sampling temperature must be finite and positive")

    @torch.no_grad()
    def fit_prior(self,nodes,mask):
        """Fit diagonal Gaussian statistics on real training rows only."""
        rows = nodes[mask]
        if not len(rows) or rows.shape[-1] != self.node_dim or not torch.isfinite(rows).all():
            raise ValueError("Expected nonempty finite training node embeddings")
        mean = rows.mean(0)
        scale = rows.std(0,unbiased=False)
        positive = scale[scale>0]
        floor = max(1e-3, float(positive.median().cpu())*.05 if len(positive) else 1e-3)
        self.prior_mean.copy_(mean.to(self.prior_mean))
        self.prior_scale.copy_(scale.clamp_min(floor).to(self.prior_scale))
        return self

    @property
    def noise_dim(self):
        return self.node_dim+int(getattr(self,"anchor_prior",None) is not None)

    def set_anchor(self,anchor,*,noise_scale=.5):
        """Use a frozen fitted point field as a stochastic conditional source."""
        if getattr(self,"conditional_prior",None) is not None:
            raise ValueError("An anchored prior and a conditional Gaussian prior are alternative sources")
        for name in ("node_dim","local_dim","capacity","n_types","context_reconstruction"):
            if getattr(anchor,name)!=getattr(self,name):
                raise ValueError(f"Anchor {name} must match the flow")
        if anchor.config["q_dim"]!=self.config["q_dim"]:
            raise ValueError("Anchor condition dimension must match the flow")
        if getattr(anchor,"stochastic_in_eval",False):
            raise ValueError("Anchor must be a deterministic point predictor in evaluation mode")
        self.anchor_prior=AnchoredSetPrior(anchor,noise_scale).to(self.prior_mean.device)
        return self

    def _mask(self,q,n,slots):
        if slots.ndim != 2 or slots.shape[0] != len(q) or slots.shape[1] > self.capacity:
            raise ValueError("Slot population outside field capacity")
        return torch.arange(slots.shape[1],device=q.device)[None]<n[:,None]

    def _condition_features(self,q,goal,n,e,counts):
        n_float=n.to(q.dtype)
        additive_dim=self.node_dim-self.local_dim
        if goal is None:
            if additive_dim:
                raise ValueError("A sum-constrained field requires its additive goal")
            goal=q.new_zeros((len(q),0))
        if goal.shape!=(len(q),additive_dim):
            raise ValueError("Additive goal shape does not match configured coordinates")
        from .condition_projection import project_condition
        c=torch.cat((project_condition(self,q),goal/n_float[:,None],counts/n_float[:,None],
                     n_float[:,None]/self.capacity,e[:,None]/(2*self.capacity)),dim=-1)
        return c

    def _condition(self,q,goal,n,e,counts):
        return self.condition(self._condition_features(q,goal,n,e,counts))

    @torch.no_grad()
    def fit_conditional_prior(self,batches,*,alpha=10.):
        """Fit request-dependent particle centers from training graph moments."""
        if self.conditional_prior is None:
            raise ValueError("Select a conditional prior mode first")
        batches=list(batches)
        features,means,sizes,within_sums=[],[],[],[]
        for b in batches:
            n=b.node_counts.to(b.nodes.dtype)
            mask=b.mask[...,None]
            mean=(b.nodes*mask).sum(1)/n[:,None]
            features.append(self._condition_features(b.q,b.goal,b.node_counts,b.edge_counts,b.inventory).cpu())
            means.append(mean.cpu());sizes.append(n.cpu())
            within_sums.append((((b.nodes-mean[:,None])**2)*mask).sum(1).cpu())
        if not features:
            raise ValueError("Conditional prior needs training batches")
        values=[torch.cat(v) for v in (features,means,sizes,within_sums)]
        self.conditional_prior.fit(*values,self.prior_scale*.05,alpha=alpha)
        if isinstance(self.conditional_prior,TypedConditionalGaussianPrior):
            self.conditional_prior.fit_types(batches,self.prior_mean,self.prior_scale)
        return self

    def set_integration(self,*,steps=None,solver=None,temperature=None):
        """Choose the inference budget without changing trained weights."""
        steps=self.flow_steps if steps is None else steps
        solver=self.flow_solver if solver is None else solver
        self._validate_solver(steps,solver)
        temperature=getattr(self,"flow_temperature",1.) if temperature is None else temperature
        self._validate_temperature(temperature)
        self.flow_steps,self.flow_solver,self.flow_temperature=steps,solver,float(temperature)
        self.config.update(flow_steps=steps,flow_solver=solver,flow_temperature=temperature)
        return self

    def _mode(self,override):
        mode=context_mode(self.context_reconstruction if override is None else override,
                          self.node_dim-self.local_dim)
        if mode=="sum" and self.node_dim==self.local_dim:
            raise ValueError("Exact sum requires an additive coordinate subspace")
        return mode

    def _project(self,x,mask,goal,mode):
        return project_root_sum(x,mask,goal if mode=="sum" else None,self.local_dim)

    def prior(self,q,goal,n,slots,*,e=None,counts=None,noise=None,temperature=1.,context_reconstruction=None):
        """Return particles, mask; supplied noise is in standard-normal coordinates."""
        mask=self._mask(q,n,slots)
        shape=(*slots.shape,self.noise_dim)
        if noise is None:
            noise=torch.randn(shape,device=q.device,dtype=q.dtype)
        elif noise.shape!=shape:
            raise ValueError("Flow noise must align with the node slots")
        self._validate_temperature(temperature)
        mode=self._mode(context_reconstruction)
        anchor=getattr(self,"anchor_prior",None)
        prior=getattr(self,"conditional_prior",None)
        if anchor is not None:
            if e is None or counts is None:
                raise ValueError("Anchored prior needs the full inventory")
            # Temperature affects the coordinate residuals, not the independent assignment keys.
            noise=torch.cat((noise[...,:-1]*temperature,noise[...,-1:]),dim=-1)
            x=anchor(q,goal,n,e,counts,slots,mask,noise.to(q),self.prior_scale,mode)
        elif prior is not None:
            if e is None or counts is None:
                raise ValueError("Conditional Gaussian prior needs the full inventory")
            center,scale=prior.particles(self._condition_features(q,goal,n,e,counts),slots,counts)
            x=center+temperature*noise.to(q)*scale
        else:
            x=self.prior_mean+temperature*noise.to(q)*self.prior_scale
        return self._project(x,mask,goal,mode),mask

    def _time_embedding(self,t):
        t=t.reshape(-1,1)
        angles=math.pi*t
        return self.time(torch.cat((t,angles.sin(),angles.cos(),
                                    (2*angles).sin(),(2*angles).cos()),dim=-1))

    def _velocity(self,x,timing,condition,atom,mask,goal,mode):
        normalized=(x-self.prior_mean)/self.prior_scale
        state=self.state(normalized*mask[...,None])
        h=self.input_norm(state+atom+(condition+timing)[:,None])
        h=self.self_attention(h,src_key_padding_mask=~mask)
        v=self.output(h)*self.prior_scale
        # The tangent constraint is a linear zero-sum projection, rather
        # than projecting the velocity itself onto the affine context.
        tangent=torch.zeros_like(goal) if mode=="sum" else None
        return project_root_sum(v,mask,tangent,self.local_dim)

    def velocity(self,x,t,q,goal,n,e,counts,slots,*,mask=None,context_reconstruction=None):
        """One equivariant velocity evaluation in the actual embedding space."""
        if mask is None:
            mask=self._mask(q,n,slots)
        if x.shape!=(*slots.shape,self.node_dim) or mask.shape!=slots.shape:
            raise ValueError("Flow states and mask must align with slots")
        time=torch.as_tensor(t,device=q.device,dtype=q.dtype)
        if time.ndim==0:
            time=time.expand(len(q))
        if time.numel()!=len(q):
            raise ValueError("Supply one time per graph")
        return self._velocity(x,self._time_embedding(time),self._condition(q,goal,n,e,counts),
                              self.atom(slots),mask,goal,self._mode(context_reconstruction))

    def flow_match(self,batch,*,type_weight=0.,context_reconstruction=None,
                   noise=None,time=None):
        """One exact within-set transport assignment and one velocity pass.

        Noise/target pairs are matched by Hungarian assignment in scaled
        coordinates, never by serialized graph position. The straight path
        is sampled at a uniform random time. The graph head supervises the
        terminal estimate from this one velocity evaluation, not an unrolled
        integration through all sampling steps.
        """
        q,slots=batch.q,batch.slots
        # Validation uses a stable path sample for each padded batch shape;
        # training and ordinary generation remain stochastic.
        if not self.training and (noise is None or time is None):
            rng=torch.Generator(device="cpu").manual_seed(1763)
            if noise is None:
                noise=torch.randn((*slots.shape,self.noise_dim),generator=rng,dtype=q.dtype).to(q.device)
            if time is None:
                time=torch.rand(len(q),generator=rng,dtype=q.dtype).to(q.device)
        mode=self._mode(context_reconstruction)
        x0,mask=self.prior(q,batch.goal,batch.node_counts,slots,e=batch.edge_counts,counts=batch.inventory,noise=noise,
                           context_reconstruction=mode)
        target=self._project(batch.nodes,mask,batch.goal,mode)
        _,labels,adj,order=align_node_sets(
            (x0-self.prior_mean)/self.prior_scale,
            (target-self.prior_mean)/self.prior_scale,batch.labels,batch.adjacency,
            slots,batch.node_counts,type_weight,target_groups=batch.target_groups,
            return_order=True)
        x1=target.gather(1,order[...,None].expand_as(target))
        if time is None:
            time=torch.rand(len(q),device=q.device,dtype=q.dtype)
        else:
            time=torch.as_tensor(time,device=q.device,dtype=q.dtype)
            if time.ndim==0:
                time=time.expand(len(q))
        if time.shape!=(len(q),):
            raise ValueError("Supply one interpolation time per graph")
        t=time[:,None,None]
        delta=x1-x0
        xt=x0+t*delta
        v=self.velocity(xt,time,q,batch.goal,batch.node_counts,batch.edge_counts,
                        batch.inventory,slots,mask=mask,context_reconstruction=mode)
        scale=self.prior_scale if getattr(self,"velocity_loss","normalized")=="normalized" else 1.
        loss=graph_balanced_mse(v/scale,delta/scale,mask)
        endpoint=self._project(xt+(1-t)*v,mask,batch.goal,mode)
        return FlowMatch(loss,endpoint,mask,labels,adj)

    def sample(self,q,goal,n,e,counts,slots,*,steps=None,solver=None,noise=None,temperature=None,
               context_reconstruction=None):
        """Integrate a shared batched ODE; return final node states and mask.

        The request and category embeddings are evaluated once. Euler needs
        exactly one velocity evaluation per step; Heun needs two. No learned
        or heuristic dependence on arbitrary node order is introduced.
        """
        steps=self.flow_steps if steps is None else steps
        solver=self.flow_solver if solver is None else solver
        self._validate_solver(steps,solver)
        mode=self._mode(context_reconstruction)
        temperature=getattr(self,"flow_temperature",1.) if temperature is None else temperature
        x,mask=self.prior(q,goal,n,slots,e=e,counts=counts,noise=noise,temperature=temperature,context_reconstruction=mode)
        condition=self._condition(q,goal,n,e,counts)
        atom=self.atom(slots)
        dt=1./steps
        # All requests use the same integration grid; embed it once rather
        # than repeatedly evaluating identical time vectors for each graph.
        timings=self._time_embedding(torch.arange(steps+1,device=q.device,dtype=q.dtype)*dt)
        for i in range(steps):
            v=self._velocity(x,timings[i:i+1],condition,atom,mask,goal,mode)
            nxt=self._project(x+dt*v,mask,goal,mode)
            if solver=="heun":
                v2=self._velocity(nxt,timings[i+1:i+2],condition,atom,mask,goal,mode)
                nxt=self._project(x+.5*dt*(v+v2),mask,goal,mode)
            x=nxt
        return x,mask

    forward=sample
