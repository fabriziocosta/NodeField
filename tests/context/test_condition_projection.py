import torch
from conditional_node_field_graph_generator.condition_projection import project_set_condition
from conditional_node_field_graph_generator.joint_set import project_root_sum

def test_linear_sum_is_exact_special_case():
    torch.manual_seed(8)
    x=torch.randn(2,5,7,dtype=torch.float64)
    mask=torch.tensor([[True,True,True,False,False],[True]*5])
    x=x*mask[...,None]
    q=torch.randn(2,4,dtype=x.dtype)
    f=lambda z,m:(z[...,3:]*m[...,None]).sum(1)
    r=project_set_condition(f,x,mask,q,steps=1,damping=0,max_rmse=None)
    expected=project_root_sum(x,mask,q,3)
    torch.testing.assert_close(r.nodes,expected,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(f(r.nodes,mask),q,atol=1e-12,rtol=1e-12)

def test_nonlinear_permutation_equivariant_bounded_correction():
    torch.manual_seed(49)
    x=torch.randn(2,6,3)*.3;mask=torch.tensor([[True]*4+[False]*2,[True]*6])
    f=lambda z,m:(z.square()*m[...,None]).sum(1)/m.sum(1)[:,None]
    target=f(x,mask)+.1
    r=project_set_condition(f,x,mask,target,steps=6,max_rmse=.05)
    assert torch.all(r.after<r.before)
    assert torch.all(r.displacement_rmse<=.050001)
    torch.testing.assert_close(r.nodes[~mask],x[~mask])
    p=torch.tensor([4,2,0,3,5,1])
    rp=project_set_condition(f,x[:,p],mask[:,p],target,steps=6,max_rmse=.05)
    torch.testing.assert_close(rp.nodes,r.nodes[:,p],atol=3e-6,rtol=3e-6)
