import numpy as np
import torch
from scripts.molecular_joint_set_generator import ConditionalJointSet,project_root_sum,assignment,slot_labels,graph_balanced_mse
from scripts.train_molecular_structural_matching import structure_assignment_one
from scripts.molecular_joint_set_codebook import support_project

def test_joint_set_exact_additive_sum_and_padding():
    g=ConditionalJointSet(q_dim=5,node_dim=6,local_dim=2,capacity=4,width=16,layers=1,heads=4,n_types=3)
    g.eval();q=torch.randn(2,5);goal=torch.randn(2,4);n=torch.tensor([3,2]);e=torch.tensor([2.,1.])
    counts=torch.tensor([[2.,1.,0.],[0.,1.,1.]])
    slots=torch.as_tensor(slot_labels(counts.numpy(),4))
    z,m=g(q,goal,n,e,counts,slots)
    assert z.shape==(2,4,6)
    assert torch.allclose(z[...,2:].sum(1),goal,atol=1e-6)
    assert torch.all(z[~m]==0)

def test_permutation_matching_aligns_graph_and_labels():
    x=torch.tensor([[[0.,1.],[3.,0.],[2.,-1.],[0.,0.]]])
    p=x[:,[2,0,1,3]]
    labels=torch.tensor([[4,2,1,0]])
    adj=torch.tensor([[[0,1,2,0],[1,0,0,0],[2,0,0,0],[0,0,0,0]]])
    xx,l,a=assignment(p,x,labels,adj,torch.zeros_like(labels),torch.tensor([3]),type_cost=0.)
    assert torch.allclose(xx,p)
    assert torch.equal(l,labels[:,[2,0,1,3]])
    assert torch.equal(a,adj[:,[2,0,1,3]][:,:,[2,0,1,3]])
    assert graph_balanced_mse(p,xx,torch.tensor([[True,True,True,False]])).item()==0

def test_structural_matching_never_accepts_worse_cost():
    true=np.array([[0.,0.],[0.,0.],[0.,1.]])
    pred=true.copy();labels=np.array([0,0,1]);slot=labels.copy()
    adj=np.array([[0,1,0],[1,0,2],[0,2,0]])
    perm=np.array([1,0,2]);pa=np.full((3,2),.05);pa[np.arange(3),labels[perm]]=.95
    edges=np.full((3,3,4),.01);a=adj[np.ix_(perm,perm)]
    for i in range(3):
        for j in range(3):edges[i,j,a[i,j]]=.97
    p,before,after=structure_assignment_one(pred,true,labels,adj,slot,pa,(a>0).sum(1),edges,weight=.4)
    assert sorted(p.tolist())==[0,1,2]
    assert after<=before+1e-8
    assert after<before

def test_support_projection_preserves_mask_and_sum():
    z=torch.tensor([[[.2,1.,1.],[9.,2.,1.],[0.,0.,0.]]])
    m=torch.tensor([[True,True,False]]);slots=torch.tensor([[0,1,0]])
    goal=torch.tensor([[3.5,1.]])
    p=torch.tensor([[0.,1.,1.],[10.,1.,1.]])
    t=torch.tensor([0,1])
    out=support_project(z,m,slots,goal,p,t,local_dim=1,blend=1.)
    assert torch.allclose(out[0,:2,0],torch.tensor([0.,10.]))
    assert torch.allclose(out[...,1:].sum(1),goal)
    assert torch.all(out[~m]==0)

def test_full_raw_allocation_exact_query_and_zero_bins():
    from scripts.molecular_joint_raw_allocation import RawAllocationSet,allocation_loss
    projection=torch.randn(5,4);q=torch.tensor([[3.,4.,0.,2.,1.],[2.,2.,1.,0.,2.]])
    n=torch.tensor([3,2]);e=torch.tensor([2.,1.]);counts=torch.tensor([[2.,1.,0.],[0.,1.,1.]])
    slots=torch.as_tensor(slot_labels(counts.numpy(),4))
    model=RawAllocationSet(projection,torch.zeros(4),torch.ones(4),torch.ones(5),
                          q_dim=5,node_dim=6,local_dim=2,capacity=4,width=16,layers=1,heads=4,n_types=3)
    goal=q@projection
    z,mask,raw,share=model.allocate(q,goal,n,e,counts,slots,raw_q=q)
    assert torch.all(raw>=0) and torch.all(raw[~mask]==0)
    assert torch.allclose(raw.sum(1),q,atol=1e-6)
    assert torch.allclose(z[...,2:].sum(1),goal,atol=1e-6)
    assert torch.all(raw[0,:,2]==0) and torch.all(raw[1,:,3]==0)
    loss=allocation_loss(share,raw.detach(),q)
    assert abs(loss.item())<1e-6
    (loss+z.square().mean()).backward()
    assert torch.isfinite(model.allocation[-1].weight.grad).all()
