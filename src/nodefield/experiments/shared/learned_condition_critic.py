"""Generic supervised graph/condition compatibility scoring backend."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

class LearnedConditionCritic:
    """A nonnegative supervised score; the task adapter owns features/targets."""
    def __init__(self,adapter,model):self.adapter=adapter;self.model=model
    def _predict_features(self,*args,**adapter_kwargs):
        transform=getattr(self.adapter,"transform",self.adapter)
        x=transform(*args,**adapter_kwargs)
        return np.maximum(self.model.predict(x),0.)

    def score_candidates(self,labels,adjacencies,condition,**adapter_kwargs):
        """Domain-neutral typed graph batch API; task adapter owns any extras.

        Existing molecular adapters accept precomputed raw descriptor as
        ``actual_q``; another adapter can accept a different representation.
        Labels and condition may be broadcast by the feature adapter.
        """
        return self._predict_features(labels,adjacencies,condition,**adapter_kwargs)

    def predict(self,*args,**kwargs):
        """Backward-compatible arbitrary adapter input, including legacy calls."""
        if not args and {'labels','adjacencies','condition'}<=kwargs.keys():
            labels=kwargs.pop('labels');adjacencies=kwargs.pop('adjacencies');condition=kwargs.pop('condition')
            return self.score_candidates(labels,adjacencies,condition,**kwargs)
        return self._predict_features(*args,**kwargs)


def fit_critic(adapter,x,y,workers=4,seed=914,weights=None,estimator=None):
    """Any sklearn-style nonnegative regression score on adapter features."""
    model=estimator if estimator is not None else HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=31,min_samples_leaf=15,l2_regularization=.1,learning_rate=.1,random_state=seed)
    with threadpool_limits(limits=workers):
        if weights is None:model.fit(x,y)
        else:model.fit(x,y,sample_weight=weights)
    return LearnedConditionCritic(adapter,model)
