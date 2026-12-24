import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from conditional_node_field_graph_generator.graph_denoiser import ConditionalGraphDenoiser,denoising_loss
from conditional_node_field_graph_generator.experiments.train_artificial_graph_denoiser import corrupt

def test_graph_denoiser_is_permutation_equivariant():
 torch.manual_seed(12);m=ConditionalGraphDenoiser(8,4,5,2,width=32,layers=2).eval();x=torch.randn(2,7,8);q=torch.randn(2,4);mask=torch.arange(7)[None]<torch.tensor([5,7])[:,None];l=torch.randint(0,5,(2,7));a=torch.zeros(2,7,7,dtype=torch.long);i=torch.arange(4);a[:,i,i+1]=a[:,i+1,i]=1
 p=m.predict(x,mask,q,l,a);ix=torch.randperm(7);pp=m.predict(x[:,ix],mask[:,ix],q,l[:,ix],a[:,ix][:,:,ix]);torch.testing.assert_close(pp[0],p[0][:,ix],atol=2e-6,rtol=1e-5);torch.testing.assert_close(pp[1],p[1][:,ix],atol=2e-6,rtol=1e-5);torch.testing.assert_close(pp[2],p[2][:,ix][:,:,ix],atol=2e-6,rtol=1e-5)
 assert torch.all(p[2][...,0][~(mask[:,:,None]&mask[:,None,:])]==1)
 loss,_=denoising_loss(m,x,mask,q,l,a,l,a);loss.backward();assert torch.isfinite(loss) and torch.isfinite(m.pair[-1].weight.grad).all()

def test_arbitrary_corruptions_keep_counts_and_connectivity():
 rng=np.random.default_rng(4);n=15;l=rng.integers(0,9,n);a=np.zeros((n,n),np.int8);i=np.arange(n-1);a[i,i+1]=a[i+1,i]=1
 for rate in (0.,.3,.8,1.):
  c,b=corrupt(l,a,rng,rate);assert len(c)==n and np.count_nonzero(np.triu(b,1))==n-1 and connected_components(b>0,directed=False)[0]==1;assert np.array_equal(b,b.T) and np.all(np.diag(b)==0)

def test_edit_weight_is_optional_and_finite_for_sparse_targets():
 torch.manual_seed(3);m=ConditionalGraphDenoiser(4,2,3,2,width=16,layers=1).eval();x=torch.rand(1,6,4);q=torch.rand(1,2);mask=torch.ones(1,6,dtype=torch.bool);l=torch.zeros(1,6,dtype=torch.long);a=torch.zeros(1,6,6,dtype=torch.long);i=torch.arange(5);a[:,i,i+1]=a[:,i+1,i]=1;b=a.clone();b[:,0,1]=b[:,1,0]=0;b[:,0,2]=b[:,2,0]=2
 r,_=denoising_loss(m,x,mask,q,l,a,l,b);same,_=denoising_loss(m,x,mask,q,l,a,l,b,edit_weight=1.);torch.testing.assert_close(r,same,atol=0,rtol=0)
 changed,_=denoising_loss(m,x,mask,q,l,a,l,b,edit_weight=3.);assert torch.isfinite(changed);changed.backward();assert torch.isfinite(m.pair[-1].weight.grad).all()
