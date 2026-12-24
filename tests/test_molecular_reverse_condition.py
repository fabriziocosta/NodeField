"""Focused tests for the learned pooled molecular reverse maps."""
import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.molecular_reverse_condition import PooledReverseEstimator
from conditional_node_field_graph_generator.condition_projection import project_set_condition


def test_pooled_reverse_is_invariant_to_order_and_padding_and_differentiable():
    torch.manual_seed(17)
    net=PooledReverseEstimator(node_dim=4,condition_dim=3,moments=True,random_features=8)
    with torch.no_grad():
        net.omega.normal_()
        net.phase.uniform_()
    x=torch.randn(2,5,4,requires_grad=True)
    mask=torch.tensor([[True,True,False,True,False],[True,False,True,True,True]])
    y=net(x,mask)
    perm=torch.tensor([3,1,0,4,2])
    assert torch.allclose(y,net(x[:,perm],mask[:,perm]),atol=1e-6)
    padding=torch.randn(2,4,4)*100
    assert torch.allclose(y,net(torch.cat((x,padding),dim=1),torch.cat((mask,torch.zeros(2,4,dtype=torch.bool)),dim=1)),atol=1e-6)
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[mask].abs().sum()>0
    assert torch.count_nonzero(x.grad[~mask])==0


def test_learned_affine_map_recovers_an_unknown_set_to_condition_law():
    torch.manual_seed(19)
    n,d,q=4,5,3
    x=torch.randn(200,n,d)
    m=torch.ones(200,n,dtype=torch.bool)
    w=torch.randn(d,q)
    b=torch.randn(q)
    target=x.mean(1)@w+b
    net=PooledReverseEstimator(node_dim=d,condition_dim=q,moments=False)
    # Fit from paired sets/conditions only; no prior knowledge of w or b.
    f=net.features(x,m)
    design=torch.cat([f,torch.ones(len(f),1)],dim=1)
    beta=torch.linalg.lstsq(design.double(),target.double()).solution.float()
    with torch.no_grad():
        net.output.weight.copy_(beta[:-1].T)
        net.output.bias.copy_(beta[-1])
    test=torch.randn(8,n,d)
    actual=test.mean(1)@w+b
    assert torch.allclose(net(test,m[:8]),actual,atol=2e-6)
    # The learned regression remains a differentiable set function.
    zz=test.clone().requires_grad_(True)
    g=torch.autograd.grad(net(zz,m[:8]).sum(),zz)[0]
    assert torch.allclose(g,w.sum(-1).view(1,1,-1).expand_as(g)/n,atol=2e-6)
