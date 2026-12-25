import numpy as np
import torch
import pytest
from nodefield import (
    ContextReconstruction,
    ContextReconstructionSettings,
    LinearContextEstimator,
    NodeSetConditionEstimator,
    ConditionalJointSet,
    predict_joint_packets,
    TypedGraphHead,
)
from nodefield.context.context_reconstruction import checkpoint_context_mode, load_context_estimator

def test_linear_learns_general_sum_and_size():
    torch.manual_seed(2);x=torch.randn(100,7,5);n=torch.arange(100)%6+1;mask=torch.arange(7)[None]<n[:,None];w=torch.randn(5,3)
    q=(x*mask[...,None]).sum(1)@w + n[:,None]*torch.tensor([.4,-.2,.5])+1.
    m=LinearContextEstimator(5,3).fit(x,mask,q)
    ctx=ContextReconstruction(ContextReconstructionSettings('linear',max_rmse=None,damping=0),m)
    assert ctx.loss(x,mask,q)<1e-10
    p=torch.tensor([4,0,3,1,5,2,6]);torch.testing.assert_close(ctx.predict(x[:,p],mask[:,p]),q,atol=5e-5,rtol=1e-5)
    corrected=ctx.correct(x+.2,mask,q)
    torch.testing.assert_close(ctx.predict(corrected,mask),q,atol=5e-5,rtol=1e-5)

def test_exact_sum_and_named_backbone_selection():
    torch.manual_seed(2);x=torch.randn(3,5,6);m=torch.ones(3,5,dtype=torch.bool);q=torch.randn(3,2)
    ctx=ContextReconstruction(ContextReconstructionSettings('sum'),local_dim=4)
    y=ctx.correct(x,m,q);torch.testing.assert_close(ctx.predict(y,m),q,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(x[...,:4],y[...,:4])
    net=ConditionalJointSet(3,6,4,capacity=5,width=16,layers=1,heads=2,n_types=1,context_reconstruction='sum').eval()
    n=torch.full((3,),5);raw=torch.randn(3,3);e=torch.full((3,),4.)
    z,mask=net(raw,q,n,e,n[:,None].float(),torch.zeros(3,5,dtype=torch.long));torch.testing.assert_close(z[...,4:].sum(1),q,atol=2e-6,rtol=2e-6)
    z,_=net(raw,q,n,e,n[:,None].float(),torch.zeros(3,5,dtype=torch.long),context_reconstruction='linear')
    assert not torch.allclose(z[...,4:].sum(1),q)
    assert checkpoint_context_mode({'project_additive':False,'projected_reverse_weight':5})=='linear'
    assert net.config['context_reconstruction']=='sum'

def test_mode_validation_and_inference_entry_point(tmp_path):
    torch.manual_seed(3);head=TypedGraphHead(5,3,hidden_dim=16,layers=1,heads=2,n_labels=2)
    net=ConditionalJointSet(3,5,capacity=5,width=16,layers=1,heads=2)
    x=torch.randn(30,5,5);mask=torch.ones(30,5,dtype=torch.bool);q=x.sum(1)[:,:3]
    fit=LinearContextEstimator(5,3).fit(x,mask,q)
    p=tmp_path/'linear.pt';torch.save(dict(config=fit.config,state=fit.state_dict()),p)
    setting=ContextReconstructionSettings('linear',str(p),steps=1,max_rmse=None,damping=0)
    ctx=ContextReconstruction.from_settings(setting)
    desired=np.array([[.5,.2,-.1],[1.,-1.,.3]],np.float32)
    packets=predict_joint_packets(net,head,desired,[4,5],[3,4],context_reconstruction=ctx)
    for packet,target in zip(packets,desired):
        z=torch.from_numpy(packet['z'])[None];m=torch.ones(z.shape[:2],dtype=torch.bool)
        np.testing.assert_allclose(ctx.predict(z,m).numpy(),target[None],atol=1e-5)
    with pytest.raises(ValueError):ContextReconstruction(ContextReconstructionSettings('nonlinear'),fit)
    nl=NodeSetConditionEstimator(5,3,width=16,layers=1,heads=2)
    wrapper=ContextReconstruction(ContextReconstructionSettings('nonlinear'),nl)
    z=torch.randn(2,5,5,requires_grad=True);q=torch.randn(2,3);m=torch.ones(2,5,dtype=torch.bool)
    wrapper.loss(z,m,q).backward();assert z.grad.abs().sum()>0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Requires Apple Metal")
def test_linear_context_fit_on_mps_uses_cpu_float64_solve():
    torch.manual_seed(12)
    x = torch.randn(64, 7, 5)
    mask = torch.arange(7)[None] < (torch.arange(64) % 6 + 1)[:, None]
    target = (x * mask[..., None]).sum(1) @ torch.randn(5, 3)
    cpu = LinearContextEstimator(5, 3).fit(x, mask, target, alpha=1.)
    metal = LinearContextEstimator(5, 3).to("mps").fit(
        x.to("mps"), mask.to("mps"), target.to("mps"), alpha=1.)
    torch.testing.assert_close(metal(x.to("mps"), mask.to("mps")).cpu(),
                               cpu(x, mask), atol=1e-5, rtol=1e-5)
