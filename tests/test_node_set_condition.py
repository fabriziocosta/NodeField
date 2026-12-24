import torch
from conditional_node_field_graph_generator.node_set_condition import NodeSetConditionEstimator,refine_node_conditions

def test_mask_and_permutation_invariance():
 torch.manual_seed(5);m=NodeSetConditionEstimator(6,4,width=16,layers=1).eval();x=torch.randn(3,8,6);mask=torch.arange(8)[None]<torch.tensor([4,6,8])[:,None];p=m(x,mask);ix=torch.randperm(8);q=m(x[:,ix],mask[:,ix]);torch.testing.assert_close(p,q,atol=3e-6,rtol=1e-5)
 changed=x.clone();changed[~mask]=10000;torch.testing.assert_close(p,m(changed,mask),atol=0,rtol=0)

def test_anchored_guidance_is_differentiable_bounded_and_masked():
 torch.manual_seed(4);m=NodeSetConditionEstimator(4,2,width=16,layers=0).eval().requires_grad_(False);x=torch.randn(2,5,4);mask=torch.arange(5)[None]<torch.tensor([3,5])[:,None];goal=m(x,mask).detach()+.5
 with torch.no_grad():z=refine_node_conditions(m,x,mask,goal,steps=12,lr=.02,anchor=.1,radius=.15)
 assert (z-x).abs().max()<=.150001 and torch.equal(z[~mask],x[~mask]);assert (m(z,mask)-goal).square().mean()< (m(x,mask)-goal).square().mean();assert all(p.grad is None for p in m.parameters())
