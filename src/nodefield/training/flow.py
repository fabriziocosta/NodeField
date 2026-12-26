"""Train an anchored conditional flow from a fitted point field."""
from dataclasses import replace
from numbers import Integral

import torch

from nodefield.generation.conditional_flow import ConditionalFlowSet


def fit_flow(self, batches, *, node_steps=1600, flow_steps=4, flow_solver="euler",
             temperature=1., anchor_noise=.5, velocity_loss="normalized",
             prior_examples=2048, learning_rate=None, graph_weight=None,
             validation_batches=None, verbose=0):
    """Fit an equivariant flow around the current fitted regression field.

    The previous point field, graph head, representation and context readout
    are frozen. A bounded training-side subset calibrates the Gaussian
    residual scale; the actual training then uses the repeatable batch factory.
    No target graph information is used at generation. Existing learned
    support is retained, but this refinement stage is ordinary imitation
    rather than an interleaved experimental-learning refresh.

    Call after fitting the direct point field. Its frozen weights become
    the conditional anchor of the new field. If fitting fails, restore the
    previous backbone and settings.
    """
    if not callable(batches):
        raise ValueError("Supply a repeatable training batch factory")
    for name,value in (("node_steps",node_steps),("prior_examples",prior_examples)):
        if isinstance(value,bool) or not isinstance(value,Integral) or value<1:
            raise ValueError(f"{name} must be a positive integer")
    previous=self.backbone
    previous_settings=self.settings
    if getattr(previous,"stochastic_in_eval",False):
        raise ValueError("Fit the anchored flow from a deterministic point field")
    torch.manual_seed(previous_settings.training.seed)
    config=dict(previous.config)
    config.pop("dropout",None)
    flow=ConditionalFlowSet(**config,flow_steps=flow_steps,flow_solver=flow_solver,
                            flow_temperature=temperature,velocity_loss=velocity_loss).to(self.device)
    projection=getattr(previous,"condition_projection",None)
    if projection is not None:
        flow.condition_projection.copy_(projection.to(flow.condition_projection))
    rows=[]
    seen=0
    for batch in batches():
        take=min(len(batch.q),prior_examples-seen)
        if take<1:break
        rows.append(batch.nodes[:take][batch.mask[:take]].detach().cpu())
        seen+=take
        if seen==prior_examples:break
    if not rows:
        raise ValueError("Cannot fit the prior on an empty training source")
    values=torch.cat(rows,dim=0)[None]
    flow.fit_prior(values,torch.ones(values.shape[:2],dtype=torch.bool))
    flow.set_anchor(previous,noise_scale=anchor_noise)
    settings=replace(previous_settings.training,head_steps=0,node_steps=int(node_steps),
                     learning_rate=previous_settings.training.learning_rate if learning_rate is None else learning_rate,
                     graph_weight=previous_settings.training.graph_weight if graph_weight is None else graph_weight,
                     feasibility_learning=None,
                     patience=previous_settings.training.patience if validation_batches is not None else None)
    self.backbone=flow
    self.settings=replace(previous_settings,training=settings,
                          generation=replace(previous_settings.generation,latent_noise=0.))
    try:
        return self.fit(batches,validation_batches=validation_batches,verbose=verbose)
    except BaseException:
        self.backbone=previous
        self.settings=previous_settings
        raise
