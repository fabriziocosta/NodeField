import torch
from conditional_node_field_graph_generator.experiments.molecular_root_surrogate import RootFeatureDecoder,RootSumGuidance

def test_surrogate_gradient_is_finite_and_directly_conditioned():
    torch.manual_seed(7)
    # First coordinate reserved for count, remaining toy basis follows
    # the same linear root representation across all active rows.
    model=RootFeatureDecoder(3,[1,2],[[0.,1.,0.],[0.,0.,1.]],[1.,1.,1.],[0.,0.,0.],hidden=8)
    x=torch.tensor([[[.1,.4,.2],[.2,.4,.2],[.9,.9,.9]]],requires_grad=True)
    mask=torch.tensor([[True,True,False]])
    q=torch.tensor([[2.,1.2,.8]])
    b=torch.ones_like(x)*.1
    guide=RootSumGuidance(model,q,strength=.3)
    v=guide(x,torch.zeros(1,1),mask,b)
    assert torch.isfinite(v).all()
    assert torch.allclose(v[~mask],b[~mask])
    # Requested root features exceed the current aggregate, hence guidance
    # adds a positive correction in their coordinates.
    assert (v[mask][:,1:]>b[mask][:,1:]).all()
