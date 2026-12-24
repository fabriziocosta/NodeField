"""Shared direct/scalar/hybrid feedback numerical contract."""
import numpy as np
import pytest
from conditional_node_field_graph_generator.condition_feedback import (
    CandidateFeedbackBatch,ConditionFeedback,DirectDescriptorFeedback,ScalarErrorFeedback,
)


def test_weighted_mixed_terms_match_explicit_error_without_double_squaring():
    q=np.array([2.,3.,0.],np.float32);x=np.array([[2,1,0],[0,3,1]],float)
    predicted=np.array([.5,2.]);violations=np.array([1.,4.])
    ctx=CandidateFeedbackBatch(q,[None,None],actual_descriptor=x,extras={"violations":violations})
    f=ConditionFeedback([
        DirectDescriptorFeedback(q,weight=1.),
        ScalarErrorFeedback(lambda b:predicted,weight=1.,scale=.2,name="critic"),
        ScalarErrorFeedback(lambda b:b.extras["violations"]/5,weight=.25,name="feasibility"),
    ])
    expected=np.sum((x/np.linalg.norm(q)-q/np.linalg.norm(q))**2,axis=1)+.2*predicted+.25*violations/5
    actual=np.sum((f.encode(ctx)-f.target)**2*f.weights,axis=1)
    np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)
    kw=f.search_kwargs()
    assert kw["condition_weight"]==f.weights.sum()
    np.testing.assert_array_equal(kw["condition_feature_weights"],f.weights)


def test_scalar_feedback_requires_finite_nonnegative_per_graph_error():
    ctx=CandidateFeedbackBatch(np.ones(2),[None,None])
    with pytest.raises(ValueError):
        ConditionFeedback([ScalarErrorFeedback(lambda b:np.array([0.,-1.]))]).encode(ctx)


def test_direct_feedback_reproduces_legacy_vector_and_feasibility_exactly():
    q=np.array([2,4,1,0],np.float32);raw=np.array([[2,3,1,0],[2,4,0,1]],int);v=np.array([1.,0.])
    f=ConditionFeedback([DirectDescriptorFeedback(q,weight=2.),ScalarErrorFeedback(lambda b:v/2,weight=.25)])
    # Distinct term names (default direct_descriptor/scalar_error).
    ctx=CandidateFeedbackBatch(q,[None,None],actual_descriptor=raw)
    np.testing.assert_array_equal(f.target,np.r_[q/float(np.linalg.norm(q)),0.])
    np.testing.assert_array_equal(f.weights,np.r_[np.full(len(q),2.),.25])
    np.testing.assert_array_equal(f.encode(ctx),np.c_[raw/float(np.linalg.norm(q)),np.sqrt(v/2)])


def test_learned_vector_feedback_reuses_node_set_and_scales():
    from conditional_node_field_graph_generator.condition_feedback import (
        PredictedConditionFeedback, CandidateFeedbackBatch, ConditionFeedback)
    import numpy as np
    q=np.array([2.,4.]);scale=np.array([2.,4.])
    rows=np.array([[[1.,3.],[2.,5.]],[[3.,6.],[5.,10.]]])
    b=CandidateFeedbackBatch(q,[None,None],extras={'node_embeddings':rows})
    term=PredictedConditionFeedback(q,lambda b:b.extras['node_embeddings'].sum(1),scale,weight=.4)
    f=ConditionFeedback([term])
    np.testing.assert_allclose(f.discrepancies(b)[term.name],.4*np.mean(((rows.sum(1)-q)/scale)**2,axis=1))
