import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,project_root_sum,assignment,slot_labels,graph_balanced_mse
from conditional_node_field_graph_generator.experiments.train_molecular_structural_matching import structure_assignment_one
from conditional_node_field_graph_generator.experiments.molecular_joint_set_codebook import support_project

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
    from conditional_node_field_graph_generator.experiments.molecular_joint_raw_allocation import RawAllocationSet,allocation_loss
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


def test_cropped_joint_slots_match_full_mask_and_gradients():
    torch.manual_seed(8)
    g=ConditionalJointSet(q_dim=7,node_dim=10,local_dim=4,capacity=20,width=32,layers=2,heads=4,n_types=3,dropout=0.)
    q=torch.randn(2,7);goal=torch.randn(2,6);n=torch.tensor([3,8]);e=torch.tensor([2.,9.])
    counts=torch.tensor([[2.,1.,0.],[3.,1.,4.]])
    slots=torch.as_tensor(slot_labels(counts.numpy(),20));full,m=g(q,goal,n,e,counts,slots)
    crop,cm=g(q,goal,n,e,counts,slots[:,:8])
    torch.testing.assert_close(full[:,:8],crop,atol=5e-7,rtol=1e-5)
    assert torch.equal(cm,m[:,:8])
    torch.testing.assert_close(crop[...,4:].sum(1),goal,atol=1e-6,rtol=1e-6)
    a=torch.autograd.grad(full.square().sum(),tuple(g.parameters()));b=torch.autograd.grad(crop.square().sum(),tuple(g.parameters()))
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)


def test_crop_training_batch_preserves_condition_and_prefix():
    from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import crop_training_batch
    data={'n':torch.tensor([2,6,12]),'q':torch.randn(3,8),'x':torch.randn(3,12,3),'slots':torch.arange(36).reshape(3,12),'labels':torch.zeros(3,12,dtype=torch.long),'adj':torch.arange(3*12*12).reshape(3,12,12)}
    ix=np.array([1,0]);b=crop_training_batch(data,ix,'cpu')
    for k in ('n','q'):torch.testing.assert_close(b[k],data[k][ix])
    for k in ('x','slots','labels'):torch.testing.assert_close(b[k],data[k][ix,:6])
    torch.testing.assert_close(b['adj'],data['adj'][ix,:6,:6])


def test_batched_matching_cost_matches_individual_hungarian():
    torch.manual_seed(5)
    n=torch.full((8,),14);x=torch.randn(8,20,96);p=torch.randn_like(x)
    labels=torch.randint(0,6,(8,20));slots=torch.randint(0,6,(8,20));adj=torch.randint(0,4,(8,20,20))
    a=assignment(p,x,labels,adj,slots,n,batched_cost=True)
    b=assignment(p,x,labels,adj,slots,n,batched_cost=False)
    for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=0,rtol=0)


def test_raw_allocator_cropped_slots_preserve_allocation_and_sum():
    from conditional_node_field_graph_generator.experiments.molecular_joint_raw_allocation import RawAllocationSet
    torch.manual_seed(13)
    projection=torch.randn(5,4);q=torch.tensor([[3.,4.,0.,2.,1.],[2.,2.,1.,0.,2.]])
    n=torch.tensor([3,2]);e=torch.tensor([2.,1.]);counts=torch.tensor([[2.,1.,0.],[0.,1.,1.]])
    slots=torch.as_tensor(slot_labels(counts.numpy(),8));model=RawAllocationSet(projection,torch.zeros(4),torch.ones(4),torch.ones(5),q_dim=5,node_dim=6,local_dim=2,capacity=8,width=16,layers=1,heads=4,n_types=3).eval()
    goal=q@projection
    full,mask,root,_=model.allocate(q,goal,n,e,counts,slots,raw_q=q)
    crop,cm,r,_=model.allocate(q,goal,n,e,counts,slots[:,:3],raw_q=q)
    torch.testing.assert_close(full[:,:3],crop,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(root[:,:3],r,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(r.sum(1),q,atol=1e-6,rtol=1e-6)
    assert torch.equal(cm,mask[:,:3])
