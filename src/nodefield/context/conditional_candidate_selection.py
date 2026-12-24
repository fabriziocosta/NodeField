"""General conditional portfolio selection with composable feedback terms."""
from __future__ import annotations
import numpy as np
from nodefield.context.condition_feedback import CandidateFeedbackBatch, ConditionFeedback

def rank_conditioned_candidates(batch:CandidateFeedbackBatch,feedback:ConditionFeedback,*,top_k=None):
    """Stable ranking by the sum of weighted condition discrepancies.

    Both direct and learned vector/scalar feedback are allowed. Feasibility
    filtering belongs to the caller; no hidden target graph is required.
    """
    terms=feedback.discrepancies(batch)
    scores=sum(terms.values())
    order=np.argsort(scores,kind='stable')
    if top_k is not None:
        if top_k<1:raise ValueError('top_k must be positive')
        order=order[:top_k]
    return order,scores,terms
