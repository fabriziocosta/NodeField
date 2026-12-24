import numpy as np
import torch
from conditional_node_field_graph_generator.learned_inventory import LearnedLabelInventory
from conditional_node_field_graph_generator.joint_set import ConditionalJointSet
from conditional_node_field_graph_generator.typed_graph_head import TypedGraphHead
from conditional_node_field_graph_generator.joint_generation import predict_joint_packets
from conditional_node_field_graph_generator.node_set_condition import NodeSetConditionEstimator
from conditional_node_field_graph_generator.node_set_support import NodeSetSupportEstimator

def test_learned_inventory_discovers_arbitrary_category_groups():
    rng=np.random.default_rng(9);qs=[];labs=[];masks=[]
    for a in range(2,6):
        for b in range(2,6):
            for _ in range(32):
                labels=np.concatenate([rng.choice([0,2],a),rng.choice([1,3],b)])
                rng.shuffle(labels);m=np.arange(10)<len(labels)
                x=np.zeros(10,int);x[m]=labels
                qs.append([a,b]);labs.append(x);masks.append(m)
    inventory=LearnedLabelInventory().fit(qs,labs,masks,n_labels=4)
    assert inventory.groups==((0,2),(1,3))
    assert inventory.stable_groups
    np.testing.assert_array_equal(inventory.predict_groups([5,4],9),[5,4])
    p=rng.random((9,4));p/=p.sum(1,keepdims=True);labels=inventory.assign(p,[5,4])
    np.testing.assert_array_equal(np.bincount(inventory.label_group[labels]),[5,4])

def test_generic_packet_predictor_works_with_arbitrary_q_and_no_inventory():
    torch.manual_seed(14)
    backbone=ConditionalJointSet(5,8,capacity=7,width=16,layers=1,heads=2,n_types=2)
    head=TypedGraphHead(8,5,hidden_dim=16,layers=1,heads=2,n_labels=4,n_edge_types=2)
    q=np.ones((2,5),np.float32)
    packets=predict_joint_packets(backbone,head,q,[4,6],[3,7])
    assert packets[0]['z'].shape==(4,8)
    assert packets[1]['prob'].shape==(6,6,3)
    np.testing.assert_array_equal(packets[1]['counts'],[6,0])

def test_support_invariant_and_differentiable():
    torch.manual_seed(8)
    reverse=NodeSetConditionEstimator(8,5,width=16,layers=1,heads=2)
    s=NodeSetSupportEstimator(reverse,width=16).eval()
    x=torch.randn(2,7,8,requires_grad=True);mask=torch.tensor([[True]*5+[False]*2,[True]*7]);q=torch.randn(2,5)
    a=s.nonnegative_error(x,mask,q);a.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[mask].abs().sum()>0
    assert x.grad[~mask].abs().sum()==0
    perm=torch.tensor([5,3,1,6,2,0,4])
    torch.testing.assert_close(a,s.nonnegative_error(x[:,perm],mask[:,perm],q),atol=1e-6,rtol=1e-6)


def test_conditional_node_flow_equivariance_and_padding():
    from conditional_node_field_graph_generator.node_set_flow import ConditionalNodeSetFlow
    torch.manual_seed(3)
    flow=ConditionalNodeSetFlow(6,3,width=16,layers=1,heads=2,dropout=0).eval()
    template=torch.randn(2,5,6);q=torch.randn(2,3)
    mask=torch.tensor([[True,True,True,False,False],[True]*5])
    noise=torch.randn_like(template)
    y=flow.sample(template,q,mask,steps=3,noise=noise)
    perm=torch.tensor([4,1,3,0,2])
    yp=flow.sample(template[:,perm],q,mask[:,perm],steps=3,noise=noise[:,perm])
    torch.testing.assert_close(y[:,perm],yp,atol=2e-6,rtol=2e-6)
    assert torch.all(y[~mask]==0)

def test_cached_deepsets_matches_full_model():
    from conditional_node_field_graph_generator.deepsets_cache import CachedDeepSetsInference
    torch.manual_seed(9)
    model=NodeSetConditionEstimator(5,3,width=16,layers=0,heads=2).eval()
    x=torch.randn(3,7,5);x[1,:4]=x[0,:4];x[2,:5]=x[0,:5]
    m=torch.tensor([[True]*7,[True]*5+[False]*2,[True]*6+[False]])
    c=CachedDeepSetsInference(model)
    with torch.no_grad():torch.testing.assert_close(c(x,m),model(x,m),atol=2e-6,rtol=2e-6)
    assert c.hits>0 and c.misses>0

def test_condition_guided_moves_uses_generic_gradient_and_budget():
    from conditional_node_field_graph_generator.condition_guided_moves import ConditionGuidedMoves
    from conditional_node_field_graph_generator.reencoding import MoveContext,_connected
    n=6;a=np.zeros((n,n),np.int8)
    for u,v in zip(range(n-1),range(1,n)):a[u,v]=a[v,u]=1
    # Any generic node feature extractor and differentiable sum map.
    enc=lambda batch:(np.asarray(batch)>0).sum(-1)[...,None].astype(np.float32)
    f=lambda x,m:(x.square()*m[...,None]).sum(1)
    moves=ConditionGuidedMoves(enc,f,[24.],[1.],screen_factor=3)
    result=list(moves(a,MoveContext(np.zeros(n),np.random.default_rng(8),5)))
    assert 0<len(result)<=5 and moves.gradient_calls==1 and moves.screened>=len(result)
    for edit in result:
        b=edit.apply(a);assert _connected(b) and np.count_nonzero(b)==np.count_nonzero(a)
