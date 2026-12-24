import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import GenericConditionalJointSet,make_head,align,predict_conditions
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition


def test_artificial_parameter_only_generation_shapes_and_counts():
    model=GenericConditionalJointSet(24,[6.,4.,5.,4.],width=32,layers=1,heads=4).eval();head=make_head(hidden=32,layers=1).eval()
    q=[[3,1,2,1],[5,2,3,2]];outputs=predict_conditions(model,head,q)
    for condition,p in zip(map(ArtificialCondition.from_vector,q),outputs):
        n=condition.node_count;assert p['n']==n and p['e']==condition.edge_count
        assert p['z'].shape==(n,32) and p['prob'].shape==(n,n,4) and p['atom_prob'].shape==(n,9)
        assert p['goal'].size==0 # no hidden NSPPK graph/sum condition
        np.testing.assert_array_equal(p['counts'],condition.component_counts)
        np.testing.assert_allclose(p['prob'].sum(-1),1.,atol=1e-6)
        np.testing.assert_allclose(p['prob'],p['prob'].transpose(1,0,2),atol=1e-6)


def test_whole_set_is_independent_of_motif_slot_tags():
    torch.manual_seed(6);model=GenericConditionalJointSet(10,[6.,4.,5.,4.],width=32,layers=1,heads=4,motif_slots=False).eval()
    q=torch.tensor([[3.,1.,2.,2.]]);n=torch.tensor([9]);e=torch.tensor([9.]);a=torch.tensor([[3.,1.,5.]]);b=torch.tensor([[0.,9.,0.]])
    sa=torch.tensor([[0,0,0,1,2,2,2,2,2]]);sb=torch.ones_like(sa)
    z,mask,_=model(q,n,e,a,sa);zz,mm,_=model(q,n,e,b,sb)
    torch.testing.assert_close(z,zz,atol=0,rtol=0);assert torch.equal(mask,mm)


def test_generic_alignment_keeps_actual_typed_labels_and_edges():
    x=torch.tensor([[[0.,1.],[3.,0.],[2.,-1.]]]);p=x[:,[2,0,1]]
    labels=torch.tensor([[2,4,7]]);slots=torch.tensor([[2,0,1]])
    a=torch.tensor([[[0,2,0],[2,0,3],[0,3,0]]]);n=torch.tensor([3])
    z,l,adj=align(p,x,labels,a,slots,n)
    torch.testing.assert_close(z,p);assert torch.equal(l,labels[:,[2,0,1]]);assert torch.equal(adj,a[:,[2,0,1]][:,:,[2,0,1]])


def test_generic_typed_realization_differentiates_to_node_features():
    head=make_head(hidden=32,layers=1).eval().requires_grad_(False);x=torch.randn(2,7,32,requires_grad=True);q=torch.rand(2,4);mask=torch.ones(2,7,dtype=torch.bool)
    labels=torch.tensor([[0,1,2,3,4,5,8],[8,7,6,5,4,3,2]]);adj=torch.zeros(2,7,7,dtype=torch.long);u=torch.arange(6);adj[:,u,u+1]=adj[:,u+1,u]=(u%3)+1
    loss=typed_loss(head,x,q,mask,labels,adj);loss.backward();assert torch.isfinite(loss) and torch.isfinite(x.grad).all()


def test_balanced_generic_existence_loss_differentiates_jointly():
    from conditional_node_field_graph_generator.experiments.train_artificial_joint_variants import balanced_graph_loss
    head=make_head(hidden=32,layers=1);x=torch.randn(2,8,32,requires_grad=True);q=torch.rand(2,4);mask=torch.ones(2,8,dtype=torch.bool);labs=torch.zeros(2,8,dtype=torch.long)
    adj=torch.zeros(2,8,8,dtype=torch.long);i=torch.arange(7);adj[:,i,i+1]=adj[:,i+1,i]=1
    loss=balanced_graph_loss(head,x,q,mask,labs,adj);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all() and torch.isfinite(head.edge_exist.weight.grad).all()
