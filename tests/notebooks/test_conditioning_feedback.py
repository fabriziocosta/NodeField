import numpy as np
import torch

from nodefield_notebooks.conditioning_feedback_study import gradient_ratio, relative_squared
from nodefield_notebooks.conditioning_discrimination import contrastive_relative_loss
from nodefield_notebooks.conditioning_experimentation import _unit_rms


def test_gradient_balance_measures_actual_parameter_gradients():
    p=torch.tensor([1., 2.],requires_grad=True)
    base=(p**2).sum();aux=(3*p**2).sum()
    coefficient,a,b,cosine=gradient_ratio(base,aux,(p,),.6)
    assert np.isclose(coefficient,.2)
    assert np.isclose(coefficient*b/a,.6)
    assert np.isclose(cosine,1.)
    (base+coefficient*aux).backward()
    assert torch.allclose(p.grad,3.2*p.detach())


def test_relative_context_loss_uses_per_condition_not_global_feature_scale():
    target=torch.tensor([[2.,0.],[0.,4.]])
    pred=torch.tensor([[1.,0.],[0.,2.]])
    assert torch.allclose(relative_squared(pred,target),torch.tensor(.25))


def test_contrastive_context_change_cancels_shared_prediction_bias():
    target1=torch.tensor([[1.,2.],[2.,1.]])
    target2=torch.tensor([[3.,2.],[2.,3.]])
    bias=torch.tensor([10.,-8.])
    error,projection,sign=contrastive_relative_loss(target1+bias,target2+bias,target1,target2)
    assert error.item()==0.
    assert projection.item()==1.
    assert sign.item()==1.
    error,projection,sign=contrastive_relative_loss(target2,target1,target1,target2)
    assert error.item()==4.
    assert projection.item()==-1.
    assert sign.item()==0.


def test_latent_probe_radius_is_independent_of_active_population_and_padding():
    mask=torch.tensor([[True,True,False],[True,True,True]])
    x=torch.randn(2,3,4)
    z=_unit_rms(x,mask)
    assert torch.all(z[~mask]==0.)
    rms=(z.square().sum((1,2))/(mask.sum(1)*z.shape[-1])).sqrt()
    assert torch.allclose(rms,torch.ones_like(rms))


def test_gradient_projection_does_not_oppose_ordinary_descent():
    from nodefield_notebooks.conditioning_feedback_study import projected_auxiliary_gradients
    p=torch.tensor([1.,1.],requires_grad=True)
    base=p[0]
    aux=-2*p[0]+3*p[1]
    (g,),scale,info=projected_auxiliary_gradients(base,aux,(p,),.5)
    assert info['gradient_cosine']<0
    assert np.isclose(scale,1/6)
    assert torch.allclose(g,torch.tensor([1.,.5]))


def test_preference_score_is_higher_for_supported_edge_and_padding_is_ignored():
    from nodefield_notebooks.conditioning_experimentation import graph_preference_scores,_head_trust
    u,v=torch.triu_indices(3,3,1)
    mask=torch.tensor([[True,True,False]])
    # One strong candidate edge between the two active nodes.
    atom=torch.zeros(1,3,1);degree=torch.zeros(1,3,3)
    edge=torch.tensor([[4.,-100.,100.]],requires_grad=True)
    types=torch.zeros(1,3,1)
    outputs=(atom,degree,edge,types,u,v)
    labels=torch.zeros(1,3,dtype=torch.long)
    good=torch.tensor([[[0,1,0],[1,0,0],[0,0,0]]])
    bad=torch.zeros_like(good)
    preferred=graph_preference_scores(outputs,mask,labels,good)
    rejected=graph_preference_scores(outputs,mask,labels,bad)
    assert preferred.item()>rejected.item()
    assert torch.allclose(_head_trust(outputs,outputs,mask),torch.tensor(0.),atol=1e-6)
    (preferred-rejected).sum().backward()
    assert edge.grad[0,0]>0
    assert edge.grad[0,1]==0 and edge.grad[0,2]==0
