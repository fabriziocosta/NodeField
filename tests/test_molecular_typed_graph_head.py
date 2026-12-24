import numpy as np
import torch
from scripts.molecular_typed_graph_head import TypedGraphHead,fit_typed_decoder,typed_loss
from scripts.molecular_absolute_count_curve import project_integer_counts,joint_discrete
from scripts.molecular_nsppk_features import ELEMENTS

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
