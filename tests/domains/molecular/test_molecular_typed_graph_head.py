import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead,fit_typed_decoder,typed_loss
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts,joint_discrete
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS

def test_typed_head_is_permutation_equivariant_and_symmetric():
    torch.manual_seed(31)
    model=TypedGraphHead(4,6,hidden_dim=16,layers=1,heads=2).eval()
    x=torch.randn(2,5,4);q=torch.randn(2,6)
    mask=torch.tensor([[True,True,True,False,False],[True,True,True,True,True]])
    a,d,e=model.predict(x,q,mask)
    perm=torch.tensor([4,2,1,0,3])
    aa,dd,ee=model.predict(x[:,perm],q,mask[:,perm])
    torch.testing.assert_close(aa,a[:,perm],atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(dd,d[:,perm],atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(ee,e[:,perm][:,:,perm],atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(e,e.transpose(1,2))
    torch.testing.assert_close(e.sum(-1),torch.ones_like(e[...,0]))
    assert torch.all(e[0,3:,:,0]==1)

def test_typed_decoder_trains_on_proposals_without_target_at_inference():
    x=torch.randn(3,5,4);z=x+.1*torch.randn_like(x);q=torch.randn(3,6)
    mask=torch.ones(3,5,dtype=torch.bool);atoms=torch.zeros(3,5,dtype=torch.long)
    adj=torch.zeros(3,5,5,dtype=torch.long)
    for i in range(4):adj[:,i,i+1]=adj[:,i+1,i]=1
    adj[1,0,4]=adj[1,4,0]=1
    model,loss=fit_typed_decoder((x,z,q,mask,atoms,adj),device="cpu",steps=4,batch_size=3,
                                 proposal_fraction=.75,hidden_dim=16,layers=1)
    assert len(loss)==4 and np.isfinite(loss).all()
    a,d,p=model.predict(z,q,mask)
    assert a.shape==(3,5,len(ELEMENTS)) and d.shape==(3,5) and p.shape==(3,5,5,4)

def test_coherent_integer_inventory_projection_has_correct_totals():
    p=project_integer_counts([1.2,2.8,-.3],4)
    np.testing.assert_array_equal(p,[1,3,0])
    raw=np.array([[8.1,*([6.4,1.2,.6]+[0.]*6),6.7,2.1,.3,1.9]])
    y=joint_discrete(raw)[0]
    assert y[0]==8 and y[-1]==2
    assert y[1:1+len(ELEMENTS)].sum()==8
    assert y[1+len(ELEMENTS):-1].sum()==9


def test_upper_triangle_objective_matches_dense_value_and_gradients():
    from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss_dense
    torch.manual_seed(794)
    model=TypedGraphHead(8,11,hidden_dim=32,layers=2,heads=4).eval()
    x=torch.randn(3,12,8,requires_grad=True);q=torch.randn(3,11)
    sizes=torch.tensor([4,8,12]);mask=torch.arange(12)[None]<sizes[:,None]
    atoms=torch.randint(0,len(ELEMENTS),mask.shape);atoms[~mask]=-1
    adj=torch.zeros(3,12,12,dtype=torch.long)
    for b,n in enumerate(sizes):
        i=torch.arange(n-1);bonds=(i%3)+1
        adj[b,i,i+1]=adj[b,i+1,i]=bonds
    upper=typed_loss(model,x,q,mask,atoms,adj)
    ref=typed_loss_dense(model,x,q,mask,atoms,adj)
    torch.testing.assert_close(upper,ref,atol=1e-6,rtol=1e-6)
    params=(x,*model.parameters())
    ug=torch.autograd.grad(upper,params);dg=torch.autograd.grad(ref,params)
    for a,b in zip(ug,dg):torch.testing.assert_close(a,b,atol=5e-7,rtol=2e-5)


def test_predict_upper_matches_original_dense_probabilities():
    torch.manual_seed(12)
    model=TypedGraphHead(14,8,hidden_dim=32,layers=1,heads=4).eval()
    x=torch.randn(3,16,14);q=torch.randn(3,8);mask=torch.arange(16)[None]<torch.tensor([2,9,16])[:,None]
    actual=model.predict(x,q,mask);dense=model.predict(x,q,mask,use_upper=False)
    for a,b in zip(actual,dense):torch.testing.assert_close(a,b,atol=5e-7,rtol=1e-6)
    assert torch.equal(actual[2],actual[2].transpose(1,2))


def test_factored_and_chunked_pair_mlp_matches_gradient():
    torch.manual_seed(3)
    m=TypedGraphHead(10,8,hidden_dim=24,layers=1,heads=4).eval()
    x=torch.randn(2,14,10,requires_grad=True);q=torch.randn(2,8);mask=torch.arange(14)[None]<torch.tensor([9,14])[:,None]
    labels=torch.zeros(2,14,dtype=torch.long);adj=torch.zeros(2,14,14,dtype=torch.long);adj[:,0,1]=adj[:,1,0]=1
    ref=typed_loss(m,x,q,mask,labels,adj);params=(x,*m.parameters());gr=torch.autograd.grad(ref,params)
    for factor,chunk in [(True,None),(False,17),(True,17)]:
        val=typed_loss(m,x,q,mask,labels,adj,factor_sum=factor,pair_chunk_size=chunk)
        g=torch.autograd.grad(val,params)
        torch.testing.assert_close(val,ref,atol=1e-6,rtol=1e-6)
        for a,b in zip(g,gr):torch.testing.assert_close(a,b,atol=5e-7,rtol=2e-5)
        for a,b in zip(m.predict(x,q,mask,factor_sum=factor,pair_chunk_size=chunk),m.predict(x,q,mask)):
            torch.testing.assert_close(a,b,atol=5e-7,rtol=2e-6)
