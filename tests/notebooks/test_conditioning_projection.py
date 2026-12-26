import torch
from torch import nn

from nodefield_notebooks.conditioning_projection_study import bounded_context_projection
from nodefield_notebooks.soft_graph_context_study import ProposalContextObserver, head_probabilities
from nodefield.reconstruction.typed_graph_head import TypedGraphHead


class SumObserver(nn.Module):
    scale = torch.ones(2)

    def predict(self, x, mask, target_dim=None):
        return (x*mask[..., None]).sum(1)


def test_context_projection_is_bounded_monotone_and_equivariant():
    torch.manual_seed(92)
    x = torch.randn(3, 5, 2)
    mask = torch.tensor([[True]*5, [True]*3+[False]*2, [True]*4+[False]])
    goal = torch.randn(3, 2)
    obs = SumObserver()
    z = bounded_context_projection(obs, x, mask, goal, radius=.2, steps=12)
    assert torch.equal(z[~mask], x[~mask])
    assert (((z-x).square().sum((1, 2))/(mask.sum(1)*2)).sqrt() <= .200001).all()
    assert ((obs.predict(z, mask)-goal).norm(dim=-1) <= (obs.predict(x, mask)-goal).norm(dim=-1)).all()
    p = torch.tensor([4, 2, 1, 3, 0])
    zp = bounded_context_projection(obs, x[:, p], mask[:, p], goal, radius=.2, steps=12)
    torch.testing.assert_close(zp, z[:, p], atol=2e-5, rtol=2e-5)


def test_graph_observer_is_invariant_and_differentiable():
    torch.manual_seed(92)
    x = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[True]*5, [True]*3+[False]*2])
    a = torch.randn(2, 5, 3).softmax(-1)
    degree = torch.randn(2, 5).sigmoid()
    e = torch.rand(2, 5, 5, 2)
    e = (e+e.transpose(1, 2))/2
    p = torch.tensor([3, 1, 4, 0, 2])
    for aware in (False, True):
        obs = ProposalContextObserver(4, 6, 3, 2, width=16, layers=2, graph_aware=aware)
        y = obs(x,mask,a,degree,e)
        yp = obs(x[:,p],mask[:,p],a[:,p],degree[:,p],e[:,p][:,:,p])
        torch.testing.assert_close(y,yp,atol=1e-5,rtol=1e-5)
        g = torch.autograd.grad(y.square().mean(),x)[0]
        assert torch.isfinite(g).all()
        assert g[mask].abs().sum()>0


def test_differentiable_typed_head_matches_inference():
    from types import SimpleNamespace
    torch.manual_seed(12)
    head=TypedGraphHead(4,3,hidden_dim=8,heads=2,layers=1,n_labels=2,n_edge_types=2).eval()
    model=SimpleNamespace(head=head,head_transform=None,condition_scale=None)
    x=torch.randn(2,5,4,requires_grad=True)
    q=torch.randn(2,3)
    mask=torch.tensor([[True]*5,[True]*3+[False]*2])
    a,d,e=head_probabilities(model,x,mask,q)
    a0,d0,e0=head.predict(x.detach(),q,mask)
    torch.testing.assert_close(a,a0);torch.testing.assert_close(d,d0)
    torch.testing.assert_close(e,e0[...,1:])
    assert torch.autograd.grad(e.sum(), x)[0].abs().sum()>0


def test_inventory_projection_balances_expected_counts_and_gradients():
    from nodefield_notebooks.inventory_context_study import inventory_projection
    torch.manual_seed(93)
    mask=torch.tensor([[True]*5,[True]*3+[False]*2])
    node=torch.randn(2,5,3,requires_grad=True).softmax(-1)
    v=torch.randn(2,5,5,3,requires_grad=True)
    p=((v+v.transpose(1,2))/2).softmax(-1)[...,1:]
    edge_count=torch.tensor([5.,2.])
    node_count=torch.tensor([[2.,2.,1.],[0.,2.,1.]])
    edge_types=torch.tensor([[3.,2.],[2.,0.]])
    a,d,e=inventory_projection(node,torch.zeros(2,5),p,mask,edge_count,node_count,
                               edge_types,iterations=60)
    torch.testing.assert_close(a.sum(1),node_count,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(e.sum((1,2))/2,edge_types,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(d.sum(1),2*edge_count,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(e,e.transpose(1,2))
    assert torch.equal(e[:,torch.arange(5),torch.arange(5)],torch.zeros(2,5,2))
    grad=torch.autograd.grad(e.square().sum()+a.square().sum(),(v,node))
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grad)
    perm=torch.tensor([2,0,4,1,3])
    ap,dp,ep=inventory_projection(node[:,perm],torch.zeros(2,5),p[:,perm][:,:,perm],
                                  mask[:,perm],edge_count,node_count,edge_types,iterations=60)
    torch.testing.assert_close(ap,a[:,perm])
    torch.testing.assert_close(dp,d[:,perm])
    torch.testing.assert_close(ep,e[:,perm][:,:,perm])


def test_scalar_critic_objective_accepts_differentiable_decoder():
    from types import SimpleNamespace
    from nodefield_notebooks.fidelity_critic_study import FidelityCritic
    torch.manual_seed(193)
    head=TypedGraphHead(4,3,hidden_dim=8,heads=2,layers=1,n_labels=2,n_edge_types=2).eval()
    model=SimpleNamespace(head=head,head_transform=None,condition_scale=None)
    observer=ProposalContextObserver(4,3,2,2,width=16,layers=1,graph_aware=True)
    net=FidelityCritic(observer,width=16).eval()
    q=torch.randn(2,3)
    mask=torch.ones(2,5,dtype=torch.bool)
    x=torch.randn(2,5,4)
    objective=net.error_for(model,q)
    # The objective is scalar but remains a function of the node set.
    z=bounded_context_projection(SumObserver(),x,mask,q,radius=.05,steps=8,objective=objective)
    assert (objective(z,mask)<=objective(x,mask)+1e-6).all()
    assert (((z-x).square().mean((1,2))).sqrt()<=.050001).all()
