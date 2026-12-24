import numpy as np
import torch
import pytest
from conditional_node_field_graph_generator.joint_set import ConditionalJointSet,slot_labels,project_root_sum
from conditional_node_field_graph_generator.typed_graph_head import TypedGraphHead,typed_loss
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet as MolecularJointSet
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead as MolecularTypedHead


def inputs():
    torch.manual_seed(123);q=torch.rand(2,4);n=torch.tensor([3,5]);e=n.float();counts=torch.tensor([[2.,1.],[3.,2.]]);slots=torch.as_tensor(slot_labels(counts.numpy(),5));return q,n,e,counts,slots


def test_common_backbone_does_not_project_without_additive_goal():
    q,n,e,c,s=inputs();net=ConditionalJointSet(4,8,width=16,layers=1,heads=4,n_types=2,capacity=5).eval()
    a,m=net(q,None,n,e,c,s);b,mm=net(q,q.new_empty((2,0)),n,e,c,s)
    assert torch.equal(a,b) and torch.equal(m,mm)
    assert torch.count_nonzero(a[~m])==0
    with pytest.raises(ValueError):net(q,torch.ones(2,1),n,e,c,s)


def test_legacy_checkpoint_layout_and_optional_projection_ablation():
    q,n,e,c,s=inputs();goal=torch.randn(2,4);old=MolecularJointSet(q_dim=4,node_dim=8,local_dim=4,capacity=5,width=16,layers=1,heads=4,n_types=2).eval()
    new=ConditionalJointSet(**old.config).eval();new.load_state_dict(old.state_dict(),strict=True)
    a,m=old(q,goal,n,e,c,s);b,mm=new(q,goal,n,e,c,s)
    assert old.config==new.config and torch.equal(a,b) and torch.equal(m,mm)
    torch.testing.assert_close(a[...,4:].sum(1),goal,atol=1e-6,rtol=1e-6)
    unprojected,_=new(q,goal,n,e,c,s,context_reconstruction="none")
    assert not torch.allclose(unprojected[...,4:].sum(1),goal)
    torch.testing.assert_close(project_root_sum(unprojected,m,goal,4),a,atol=0,rtol=0)
    with pytest.raises(ValueError):new(q,None,n,e,c,s)


def test_common_head_generic_category_counts_and_legacy_state_dict():
    q,n,e,c,s=inputs();x=torch.randn(2,5,8);mask=torch.arange(5)[None]<n[:,None]
    old=MolecularTypedHead(8,4,hidden_dim=16,layers=1,heads=4).eval();new=TypedGraphHead(8,4,hidden_dim=16,layers=1,heads=4,n_labels=9).eval();new.load_state_dict(old.state_dict(),strict=True)
    for a,b in zip(old.predict(x,q,mask),new.predict(x,q,mask)):assert torch.equal(a,b)
    generic=TypedGraphHead(8,4,hidden_dim=16,layers=1,heads=4,n_labels=2,n_edge_types=2).eval();a,d,p=generic.predict(x,q,mask);assert a.shape==(2,5,2) and p.shape==(2,5,5,3)
    labels=torch.zeros((2,5),dtype=torch.long);adj=torch.zeros((2,5,5),dtype=torch.long);adj[:,0,1]=adj[:,1,0]=2
    loss=typed_loss(generic,x,q,mask,labels,adj);loss.backward();assert torch.isfinite(loss)
