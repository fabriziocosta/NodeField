import numpy as np
import torch
import pytest
from nodefield.generation.joint_set import ConditionalJointSet, slot_labels, project_root_sum
from nodefield.reconstruction.typed_graph_head import TypedGraphHead, typed_loss


def inputs():
    torch.manual_seed(123);q=torch.rand(2,4);n=torch.tensor([3,5]);e=n.float();counts=torch.tensor([[2.,1.],[3.,2.]]);slots=torch.as_tensor(slot_labels(counts.numpy(),5));return q,n,e,counts,slots


def test_common_backbone_does_not_project_without_additive_goal():
    q,n,e,c,s=inputs();net=ConditionalJointSet(4,8,width=16,layers=1,heads=4,n_types=2,capacity=5).eval()
    a,m=net(q,None,n,e,c,s);b,mm=net(q,q.new_empty((2,0)),n,e,c,s)
    assert torch.equal(a,b) and torch.equal(m,mm)
    assert torch.count_nonzero(a[~m])==0
    with pytest.raises(ValueError):net(q,torch.ones(2,1),n,e,c,s)
