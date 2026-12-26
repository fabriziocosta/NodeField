import torch
from nodefield.context.node_set_condition import NodeSetConditionEstimator

def test_mask_and_permutation_invariance():
 torch.manual_seed(5);m=NodeSetConditionEstimator(6,4,width=16,layers=1).eval();x=torch.randn(3,8,6);mask=torch.arange(8)[None]<torch.tensor([4,6,8])[:,None];p=m(x,mask);ix=torch.randperm(8);q=m(x[:,ix],mask[:,ix]);torch.testing.assert_close(p,q,atol=3e-6,rtol=1e-5)
 changed=x.clone();changed[~mask]=10000;torch.testing.assert_close(p,m(changed,mask),atol=0,rtol=0)
