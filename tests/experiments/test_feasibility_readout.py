import torch

from nodefield.experiments.molecular.feasibility_readout_study import FeasibilityReadout


def test_readout_permutation_equivariance_and_masking():
    torch.manual_seed(2)
    z=torch.randn(2,5,6)
    mask=torch.tensor([[True,True,True,True,False],[True,True,True,False,False]])
    order=torch.tensor([2,0,4,1,3])
    target=torch.arange(10,dtype=torch.float32).reshape(2,5)*mask
    for mode in ('local','count'):
        model=FeasibilityReadout(6,mode,width=16).eval()
        first=model(z,mask)
        second=model(z[:,order],mask[:,order])
        torch.testing.assert_close(second,first[:,order] if mode=='local' else first)
        if mode=='local':
            assert torch.equal(first[~mask],torch.zeros_like(first[~mask]))
        loss=model.loss(z,mask,target)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
