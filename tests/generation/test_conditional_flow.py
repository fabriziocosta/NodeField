"""The field is an equivariant transport, not a serialized sequence."""
import numpy as np
import pytest
import torch

from nodefield import ConditionalFlowSet, NodeField, GraphAdapter, MetadataCondition
from nodefield.contracts import EncodedBatch
from nodefield.generation.joint_set import slot_labels
from nodefield.training.loss import joint_training_loss
from nodefield.settings import TrainingSettings
from nodefield.reconstruction.typed_graph_head import TypedGraphHead


def inputs(additive=False):
    torch.manual_seed(17)
    q=torch.tensor([[.3,.1],[.2,.4]])
    n=torch.tensor([3,5])
    e=torch.tensor([2.,4.])
    counts=torch.tensor([[2.,1.],[3.,2.]])
    slots=torch.as_tensor(slot_labels(counts.numpy(),5))
    goal=torch.tensor([[1.2,-.5],[.3,.9]]) if additive else None
    return q,goal,n,e,counts,slots


def test_velocity_and_sampling_commute_with_permutations():
    model=ConditionalFlowSet(2,4,capacity=5,width=16,layers=1,heads=4,n_types=2).eval()
    q,goal,n,e,counts,slots=inputs()
    noise=torch.randn(2,5,4)
    x,mask=model.prior(q,goal,n,slots,noise=noise)
    # Permute all rows, including padding, when the mask is supplied explicitly.
    p=torch.tensor([[4,1,3,0,2],[2,4,1,3,0]])
    ix=p[...,None].expand(-1,-1,4)
    v=model.velocity(x,.37,q,goal,n,e,counts,slots,mask=mask)
    vp=model.velocity(x.gather(1,ix),.37,q,goal,n,e,counts,slots.gather(1,p),mask=mask.gather(1,p))
    torch.testing.assert_close(vp,v.gather(1,ix),atol=1e-6,rtol=1e-5)
    # In ordinary integration valid rows are packed first; permute active nodes.
    p=torch.tensor([[2,0,1,3,4],[4,0,2,3,1]])
    ix=p[...,None].expand(-1,-1,4)
    with torch.no_grad():
        y,_=model.sample(q,goal,n,e,counts,slots,noise=noise,steps=3)
        yp,_=model.sample(q,goal,n,e,counts,slots.gather(1,p),noise=noise.gather(1,ix),steps=3)
    torch.testing.assert_close(yp,y.gather(1,ix),atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize("solver",["euler","heun"])
def test_exact_sum_is_preserved_by_prior_velocity_and_integration(solver):
    model=ConditionalFlowSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,
                             n_types=2,context_reconstruction="sum").eval()
    q,goal,n,e,counts,slots=inputs(True)
    x,mask=model.prior(q,goal,n,slots)
    torch.testing.assert_close(x[...,2:].sum(1),goal,atol=1e-6,rtol=1e-6)
    v=model.velocity(x,.4,q,goal,n,e,counts,slots)
    torch.testing.assert_close(v[...,2:].sum(1),torch.zeros_like(goal),atol=1e-6,rtol=0)
    with torch.no_grad():
        z,m=model.sample(q,goal,n,e,counts,slots,steps=4,solver=solver)
    torch.testing.assert_close(z[...,2:].sum(1),goal,atol=1e-6,rtol=1e-6)
    assert torch.equal(mask,m) and not z[~mask].any()
    assert not v[~mask].any()


def test_flow_matching_uses_one_differentiable_velocity_and_stable_validation():
    q,goal,n,e,counts,slots=inputs(True)
    model=ConditionalFlowSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,
                             n_types=2,context_reconstruction="sum")
    x,mask=model.prior(q,goal,n,slots)
    adjacency=torch.zeros(2,5,5,dtype=torch.long)
    for i,k in enumerate(n.tolist()):
        for j in range(k-1):adjacency[i,j,j+1]=adjacency[i,j+1,j]=1
    batch=EncodedBatch(q,x,slots,adjacency,n,e,counts,slots,goal=goal,reverse_target=goal)
    model.fit_prior(x,mask)
    head=TypedGraphHead(4,2,hidden_dim=16,layers=1,heads=4,n_labels=2,n_edge_types=1)
    result=joint_training_loss(model,head,batch,settings=TrainingSettings(graph_weight=.035))
    result.total.backward()
    assert torch.isfinite(result.total)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    torch.testing.assert_close(result.nodes[...,2:].sum(1),goal,atol=1e-6,rtol=1e-6)
    model.eval()
    a,b=model.flow_match(batch),model.flow_match(batch)
    torch.testing.assert_close(a.endpoint,b.endpoint)
    torch.testing.assert_close(a.loss,b.loss)


@pytest.mark.parametrize("device",["cpu","mps"])
def test_flow_fit_generate_and_checkpoint(tmp_path,device):
    if device=="mps" and not torch.backends.mps.is_available():
        pytest.skip("Requires Apple Metal")
    pytest.importorskip("nsppk")
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.domains.artificial.study import artificial_condition, artificial_measurements
    from nodefield.training.prepare import ExperimentConfig, prepare_experiment
    from nodefield.settings import GenerationSettings
    corpus=artificial_corpus("simple",train_per_class=2,heldout_per_class=1,seed=17)
    domain=GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
                        node_labels=range(9),edge_labels=range(3),evaluator=artificial_measurements)
    config=ExperimentConfig("flow-smoke",capacity=20,embedding_dim=4,width=16,layers=1,
        heads=4,batch_size=4,representation_examples=8,reverse_steps=2,context_mode="linear",
        field_model="flow",flow_steps=2,device=device,training=TrainingSettings(head_steps=2,node_steps=4,
        reverse_weight=.005),generation=GenerationSettings(draws=1))
    model,batches=prepare_experiment(domain,corpus,config)
    assert isinstance(model.backbone,ConditionalFlowSet)
    model.fit(batches)
    q=domain.conditions(list(corpus.heldout()))
    p=model.propose(q,seed=2)[0]
    same=model.propose(q,seed=2)[0]
    other=model.propose(q,seed=3)[0]
    np.testing.assert_array_equal(p.nodes,same.nodes)
    assert not np.allclose(p.nodes,other.nodes)
    assert model.generate(q,seed=2)[0] is not None
    path=tmp_path/"model.pkl"
    model.save(path)
    loaded=NodeField.load(path,device=device)
    np.testing.assert_array_equal(loaded.propose(q,seed=2)[0].nodes,p.nodes)


def test_conditional_prior_is_exchangeable_and_learns_request_dependent_center():
    torch.manual_seed(11)
    q=torch.linspace(-1,1,64)[:,None]
    n=torch.full((64,),3,dtype=torch.long)
    e=torch.full((64,),2.)
    slots=torch.zeros((64,3),dtype=torch.long)
    counts=torch.full((64,1),3.)
    centers=torch.cat((2*q,-3*q),dim=1)
    nodes=centers[:,None].expand(-1,3,-1)+torch.tensor([[-.3,0.],[0.,0.],[.3,0.]])
    adj=torch.zeros((64,3,3),dtype=torch.long)
    batch=EncodedBatch(q,nodes,slots,adj,n,e,counts,slots)
    model=ConditionalFlowSet(1,2,capacity=3,width=16,heads=4,layers=1,prior_mode="conditional_mean")
    model.fit_prior(nodes,batch.mask).fit_conditional_prior([batch],alpha=.01)
    base,mask=model.prior(q,None,n,slots,e=e,counts=counts,noise=torch.zeros_like(nodes))
    torch.testing.assert_close(base.mean(1),centers,atol=.001,rtol=.001)
    noise=torch.randn_like(nodes)
    x,_=model.prior(q,None,n,slots,e=e,counts=counts,noise=noise)
    p=torch.tensor([2,0,1])
    xp,_=model.prior(q,None,n,slots[:,p],e=e,counts=counts,noise=noise[:,p])
    torch.testing.assert_close(xp,x[:,p])


def test_typed_prior_preserves_mean_and_category_equivariance():
    q=torch.linspace(-1,1,32)[:,None]
    n=torch.full((32,),4,dtype=torch.long)
    e=torch.full((32,),3.)
    slots=torch.tensor([0,0,1,1]).expand(32,-1)
    counts=torch.full((32,2),2.)
    center=torch.cat((q,q),dim=1)
    offsets=torch.tensor([[2.,0.],[2.,0.],[-2.,0.],[-2.,0.]])
    nodes=center[:,None]+offsets[None]
    adj=torch.zeros((32,4,4),dtype=torch.long)
    batch=EncodedBatch(q,nodes,slots,adj,n,e,counts,slots)
    model=ConditionalFlowSet(1,2,capacity=4,width=16,heads=4,layers=1,n_types=2,prior_mode="typed_conditional")
    model.fit_prior(nodes,batch.mask).fit_conditional_prior([batch],alpha=.01)
    x,_=model.prior(q,None,n,slots,e=e,counts=counts,noise=torch.zeros_like(nodes))
    torch.testing.assert_close(x.mean(1),center,atol=.001,rtol=.001)
    assert (x[:,0,0]>x[:,2,0]).all()
    p=torch.tensor([3,1,2,0])
    noise=torch.randn_like(nodes)
    x,_=model.prior(q,None,n,slots,e=e,counts=counts,noise=noise)
    xp,_=model.prior(q,None,n,slots[:,p],e=e,counts=counts,noise=noise[:,p])
    torch.testing.assert_close(xp,x[:,p])


def test_padded_flow_bucketing_preserves_seeded_sample_and_pair_mask():
    from nodefield.generation.joint_generation import predict_joint_packets,_size_groups
    model=ConditionalFlowSet(2,4,capacity=9,width=16,layers=1,heads=4,n_types=1,flow_steps=3).eval()
    head=TypedGraphHead(4,2,hidden_dim=16,layers=1,heads=4,n_labels=1,n_edge_types=1)
    q=np.array([[.1,.2],[.3,.4],[.4,.1],[.2,.3]],np.float32)
    n=np.array([8,9,8,9])
    e=n-1
    kw=dict(draw_seed=31,device="cpu")
    exact=predict_joint_packets(model,head,q,n,e,size_bucket_utilization=1.,**kw)
    padded=predict_joint_packets(model,head,q,n,e,size_bucket_utilization=.8,**kw)
    assert len(_size_groups(n,.8))==1
    for a,b,k in zip(exact,padded,n):
        assert a["n"]==b["n"]==k
        np.testing.assert_allclose(a["z"],b["z"],atol=1e-5,rtol=1e-5)
        np.testing.assert_allclose(a["prob"],b["prob"],atol=1e-5,rtol=1e-5)
        assert b["prob"].shape[:2]==(k,k)


def test_frozen_anchor_prior_is_pathwise_equivariant_and_sum_conserving():
    from nodefield import ConditionalJointSet
    q,goal,n,e,counts,slots=inputs(True)
    anchor=ConditionalJointSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,n_types=2,
                               context_reconstruction="sum")
    flow=ConditionalFlowSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,n_types=2,
                            context_reconstruction="sum").set_anchor(anchor,noise_scale=.4)
    noise=torch.randn(2,5,5)
    x,mask=flow.prior(q,goal,n,slots,e=e,counts=counts,noise=noise)
    p=torch.tensor([[2,0,1,3,4],[4,0,2,3,1]])
    xp,_=flow.prior(q,goal,n,slots.gather(1,p),e=e,counts=counts,
                    noise=noise.gather(1,p[...,None].expand_as(noise)))
    torch.testing.assert_close(xp,x.gather(1,p[...,None].expand_as(x)),atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(x[...,2:].sum(1),goal,atol=1e-6,rtol=1e-6)
    assert not any(p.requires_grad for p in flow.anchor_prior.parameters())
    flow.train()
    y,_=flow.sample(q,goal,n,e,counts,slots,noise=noise,steps=2)
    assert torch.isfinite(y).all() and not flow.anchor_prior.anchor.training


def test_sampling_temperature_scales_prior_not_condition():
    model=ConditionalFlowSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,
                             n_types=2,context_reconstruction="sum")
    q,goal,n,e,counts,slots=inputs(True)
    noise=torch.randn(2,5,4)
    a,mask=model.prior(q,goal,n,slots,noise=noise,temperature=1.)
    b,_=model.prior(q,goal,n,slots,noise=noise,temperature=.5)
    center,_=model.prior(q,goal,n,slots,noise=torch.zeros_like(noise))
    torch.testing.assert_close(b-center,.5*(a-center),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(b[...,2:].sum(1),goal,atol=1e-6,rtol=1e-6)
    model.set_integration(temperature=.5)
    assert model.flow_temperature==.5
    with pytest.raises(ValueError,match="temperature"):
        model.set_integration(temperature=0.)


def test_public_fit_flow_freezes_original_head_and_frozen_anchor():
    from nodefield import ConditionalJointSet
    from nodefield.contracts import RequestPlan
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
    q=torch.tensor([[.1],[.3]])
    n=torch.full((2,),3,dtype=torch.long)
    e=torch.full((2,),2.)
    counts=torch.full((2,1),3.)
    slots=torch.zeros((2,3),dtype=torch.long)
    x=torch.randn(2,3,2)
    adj=torch.tensor([[0,1,0],[1,0,1],[0,1,0]],dtype=torch.long).expand(2,-1,-1)
    b=EncodedBatch(q,x,slots,adj,n,e,counts,slots,raw_condition=q)
    planner=lambda q: RequestPlan(np.full(len(q),3),np.full(len(q),2),np.full((len(q),1),3))
    point=ConditionalJointSet(1,2,capacity=3,width=16,layers=1,heads=4)
    head=TypedGraphHead(2,1,hidden_dim=16,layers=1,heads=4,n_edge_types=1)
    model=NodeField(point,head,planner=planner,decoder=GenericTypedDecoder())
    saved_head={k:v.detach().clone() for k,v in head.state_dict().items()}
    saved_anchor={k:v.detach().clone() for k,v in point.state_dict().items()}
    history=model.fit_flow(lambda:iter([b]),node_steps=3,flow_steps=2,prior_examples=2)
    assert len(history)==3 and isinstance(model.backbone,ConditionalFlowSet)
    assert all(torch.equal(v,head.state_dict()[k]) for k,v in saved_head.items())
    assert all(torch.equal(v,model.backbone.anchor_prior.anchor.state_dict()[k]) for k,v in saved_anchor.items())
    proposal=model.propose(q.numpy(),seed=10)[0]
    assert proposal.nodes.shape==(3,2) and np.isfinite(proposal.nodes).all()


def test_sampled_head_adaptation_freezes_field_and_preserves_sampling_settings():
    from nodefield import ConditionalJointSet
    from nodefield.contracts import RequestPlan
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
    q=torch.tensor([[.1],[.3],[.5],[.7]])
    n=torch.full((4,),3,dtype=torch.long)
    e=torch.full((4,),2.)
    counts=torch.full((4,1),3.)
    slots=torch.zeros((4,3),dtype=torch.long)
    x=torch.randn(4,3,2)
    adj=torch.tensor([[0,1,0],[1,0,1],[0,1,0]],dtype=torch.long).expand(4,-1,-1)
    b=EncodedBatch(q,x,slots,adj,n,e,counts,slots,raw_condition=q)
    planner=lambda q: RequestPlan(np.full(len(q),3),np.full(len(q),2),np.full((len(q),1),3))
    backbone=ConditionalFlowSet(1,2,capacity=3,width=16,layers=1,heads=4,flow_steps=2)
    head=TypedGraphHead(2,1,hidden_dim=16,layers=1,heads=4,n_edge_types=1)
    model=NodeField(backbone,head,planner=planner,decoder=GenericTypedDecoder())
    snapshot={k:v.detach().clone() for k,v in backbone.state_dict().items()}
    settings=model.settings
    h=model.fit_head_on_samples(lambda:iter([b]),steps=2,generated_fraction=.5,max_examples=3)
    assert len(h)==2 and model.settings==settings
    assert all(torch.equal(v,backbone.state_dict()[k]) for k,v in snapshot.items())
    p=model.propose(q.numpy(),seed=11)
    assert len(p)==4 and np.isfinite(p[0].edge_probabilities).all()


def test_node_only_sampling_matches_full_proposal():
    from nodefield.generation.joint_generation import predict_joint_nodes,predict_joint_packets
    model=ConditionalFlowSet(1,2,capacity=4,width=16,layers=1,heads=4,flow_steps=2)
    head=TypedGraphHead(2,1,hidden_dim=16,layers=1,heads=4)
    q=np.array([[.1],[.2]])
    n=np.array([3,4]);e=n-1
    nodes=predict_joint_nodes(model,q,n,e,draw_seed=8)
    proposals=predict_joint_packets(model,head,q,n,e,draw_seed=8)
    for node,proposal in zip(nodes,proposals):
        np.testing.assert_array_equal(node,proposal["z"])


def test_on_policy_rollout_supervision_is_differentiable_and_deterministic_on_validation():
    q,goal,n,e,counts,slots=inputs(True)
    model=ConditionalFlowSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,
                             n_types=2,context_reconstruction="sum")
    x,mask=model.prior(q,goal,n,slots)
    adjacency=torch.zeros(2,5,5,dtype=torch.long)
    for i,k in enumerate(n.tolist()):
        for j in range(k-1):
            adjacency[i,j,j+1]=adjacency[i,j+1,j]=1
    batch=EncodedBatch(q,x,slots,adjacency,n,e,counts,slots,goal=goal,reverse_target=goal)
    model.fit_prior(x,mask)
    head=TypedGraphHead(4,2,hidden_dim=16,layers=1,heads=4,n_labels=2,n_edge_types=1,
                       pair_distance_weight=.7)
    head.eval().requires_grad_(False)
    settings=TrainingSettings(graph_weight=.035,rollout_weight=.3,rollout_steps=2)
    result=joint_training_loss(model,head,batch,settings=settings)
    assert result.rollout is not None and result.rollout.item()>0
    result.rollout.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert all(p.grad is None for p in head.parameters())
    model.eval()
    with torch.no_grad():
        a=joint_training_loss(model,head,batch,settings=settings)
        b=joint_training_loss(model,head,batch,settings=settings)
        torch.testing.assert_close(a.rollout,b.rollout)
        no=joint_training_loss(model,head,batch,settings=TrainingSettings(graph_weight=.035))
        torch.testing.assert_close(a.total-no.total,.3*a.rollout)
    with pytest.raises(ValueError):TrainingSettings(rollout_weight=-1)
    with pytest.raises(ValueError):TrainingSettings(rollout_steps=0)


def test_free_running_context_feedback_needs_no_node_target_assignment(monkeypatch):
    from nodefield.context.context_reconstruction import ContextReconstruction,ContextReconstructionSettings
    from nodefield.context.node_set_condition import NodeSetConditionEstimator
    q,goal,n,e,counts,slots=inputs(False)
    model=ConditionalFlowSet(2,4,capacity=5,width=16,layers=1,heads=4,n_types=2,
                             context_reconstruction="nonlinear")
    x,mask=model.prior(q,goal,n,slots)
    adjacency=torch.zeros(2,5,5,dtype=torch.long)
    for i,k in enumerate(n.tolist()):
        for j in range(k-1):adjacency[i,j,j+1]=adjacency[i,j+1,j]=1
    batch=EncodedBatch(q,x,slots,adjacency,n,e,counts,slots,reverse_target=q)
    model.fit_prior(x,mask)
    head=TypedGraphHead(4,2,hidden_dim=16,layers=1,heads=4,n_labels=2,n_edge_types=1)
    estimator=NodeSetConditionEstimator(4,2,width=16,layers=1,heads=4).fit_normalizers(x,mask,q)
    context=ContextReconstruction(ContextReconstructionSettings("nonlinear"),estimator)
    def reject_assignment(*args,**kwargs):
        raise AssertionError("Context-only rollout should not align a target graph")
    # The ordinary flow matcher has its own assignment; no extra assignment
    # is allowed at the free-running endpoint.
    monkeypatch.setattr("nodefield.training.loss.align_node_sets",reject_assignment)
    out=joint_training_loss(model,head,batch,
        settings=TrainingSettings(graph_weight=0.,rollout_context_weight=.5),context=context)
    assert out.rollout_context.item()>0
    out.rollout_context.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert all(p.grad is None for p in context.parameters())


def test_field_only_capacity_configuration_does_not_resize_head():
    from nodefield.training.prepare import ExperimentConfig,prepare_experiment
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.domains.artificial.study import artificial_condition,artificial_measurements
    corpus=artificial_corpus("simple",train_per_class=2,heldout_per_class=1,seed=17)
    domain=GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
                         node_labels=range(9),edge_labels=range(3),evaluator=artificial_measurements)
    config=ExperimentConfig("field-capacity",capacity=20,embedding_dim=4,width=16,layers=2,heads=4,
        field_width=32,field_layers=3,batch_size=4,representation_examples=8,reverse_steps=2,
        context_mode="linear",field_model="flow",training=TrainingSettings(head_steps=0,node_steps=0))
    model,_=prepare_experiment(domain,corpus,config)
    assert model.backbone.config['width']==32 and model.backbone.config['layers']==3
    assert model.head.node.out_features==16 and len(model.head.transformer.layers)==1
    with pytest.raises(ValueError):ExperimentConfig("bad",field_width=17)


def test_optional_condition_projection_preserves_public_raw_context_and_equivariance():
    from nodefield.generation.condition_projection import fit_condition_projection
    from nodefield import ConditionalJointSet
    q,goal,n,e,counts,slots=inputs(False)
    q=torch.cat((q,q.square(),q+1),dim=1)
    training=torch.randn(20,6)
    point=ConditionalJointSet(6,4,capacity=5,width=16,layers=1,heads=4,n_types=2,condition_projection_dim=3)
    fit_condition_projection(point,training)
    z,m=point(q,goal,n,e,counts,slots)
    assert z.shape==(2,5,4) and point.condition[0].in_features==3+2+2
    flow=ConditionalFlowSet(6,4,capacity=5,width=16,layers=1,heads=4,n_types=2,condition_projection_dim=3).eval()
    flow.condition_projection.copy_(point.condition_projection)
    flow.set_anchor(point)
    noise=torch.randn(2,5,flow.noise_dim)
    y,_=flow.sample(q,goal,n,e,counts,slots,noise=noise,steps=2)
    p=torch.tensor([[2,0,1,3,4],[4,0,2,3,1]])
    ix=p[...,None].expand(-1,-1,flow.noise_dim)
    yp,_=flow.sample(q,goal,n,e,counts,slots.gather(1,p),noise=noise.gather(1,ix),steps=2)
    torch.testing.assert_close(yp,y.gather(1,p[...,None].expand(-1,-1,4)),atol=1e-6,rtol=1e-5)


def test_endpoint_rematching_does_not_change_flow_matching_velocity_target():
    q,goal,n,e,counts,slots=inputs(True)
    model=ConditionalFlowSet(2,4,local_dim=2,capacity=5,width=16,layers=1,heads=4,
                             n_types=2,context_reconstruction="sum").eval()
    x,mask=model.prior(q,goal,n,slots)
    adjacency=torch.zeros(2,5,5,dtype=torch.long)
    for i,k in enumerate(n.tolist()):
        for j in range(k-1):
            adjacency[i,j,j+1]=adjacency[i,j+1,j]=1
    batch=EncodedBatch(q,x,slots,adjacency,n,e,counts,slots,goal=goal,reverse_target=goal)
    model.fit_prior(x,mask)
    head=TypedGraphHead(4,2,hidden_dim=16,layers=1,heads=4,n_labels=2,n_edge_types=1).eval()
    a=joint_training_loss(model,head,batch,settings=TrainingSettings(graph_weight=.14))
    b=joint_training_loss(model,head,batch,settings=TrainingSettings(graph_weight=.14,endpoint_rematch=True))
    torch.testing.assert_close(a.node,b.node)
    torch.testing.assert_close(a.nodes,b.nodes)
    assert torch.isfinite(b.total)
    b.total.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())


def test_multiple_head_draw_snapshots_alternate_real_sample_membership():
    from dataclasses import replace
    from nodefield.training.head_adaptation import mixed_head_batches
    q,goal,n,e,counts,slots=inputs(False)
    x=torch.zeros(2,5,4)
    a=torch.zeros(2,5,5,dtype=torch.long)
    real=EncodedBatch(q,x,slots,a,n,e,counts,slots)
    synthetic=replace(real,nodes=torch.ones_like(x))
    first=next(mixed_head_batches([real],[synthetic],.5,offset=0))
    second=next(mixed_head_batches([real],[synthetic],.5,offset=1))
    torch.testing.assert_close(first.nodes+second.nodes,torch.ones_like(x))


def test_sampled_head_refresh_keeps_optimizer_and_fixed_validation(monkeypatch):
    from nodefield import ConditionalJointSet
    from nodefield.contracts import RequestPlan
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
    import nodefield.training.head_adaptation as adaptation
    q=torch.tensor([[.1],[.3],[.5],[.7]])
    n=torch.full((4,),3,dtype=torch.long)
    e=torch.full((4,),2.)
    counts=torch.full((4,1),3.)
    slots=torch.zeros((4,3),dtype=torch.long)
    x=torch.randn(4,3,2)
    adj=torch.tensor([[0,1,0],[1,0,1],[0,1,0]],dtype=torch.long).expand(4,-1,-1)
    b=EncodedBatch(q,x,slots,adj,n,e,counts,slots,raw_condition=q)
    planner=lambda q: RequestPlan(np.full(len(q),3),np.full(len(q),2),np.full((len(q),1),3))
    backbone=ConditionalFlowSet(1,2,capacity=3,width=16,layers=1,heads=4,flow_steps=2)
    head=TypedGraphHead(2,1,hidden_dim=16,layers=1,heads=4,n_edge_types=1)
    model=NodeField(backbone,head,planner=planner,decoder=GenericTypedDecoder())
    snapshot={k:v.detach().clone() for k,v in backbone.state_dict().items()}
    settings=model.settings
    real_sampler=adaptation.sampled_head_batches
    seed_calls=[]
    def record(*args,seed,**kwargs):
        seed_calls.append(seed)
        return real_sampler(*args,seed=seed,**kwargs)
    monkeypatch.setattr(adaptation,"sampled_head_batches",record)
    real_optimizer=torch.optim.AdamW
    optimizers=[]
    def record_optimizer(*args,**kwargs):
        opt=real_optimizer(*args,**kwargs);optimizers.append(opt);return opt
    monkeypatch.setattr(torch.optim,"AdamW",record_optimizer)
    history=model.fit_head_on_samples(lambda:iter([b]),steps=5,generated_fraction=.5,
        max_examples=4,seed=13,sample_refresh_interval=2,validation_batches=lambda:iter([b]))
    assert len(history)==5 and len(optimizers)==1
    assert seed_calls==[100016,13,13+7919,13+2*7919]
    assert model.settings==settings
    assert all(torch.equal(v,backbone.state_dict()[k]) for k,v in snapshot.items())
    assert len(model.propose(q.numpy(),seed=11))==4
    with pytest.raises(ValueError,match="sample_refresh_interval"):
        model.fit_head_on_samples(lambda:iter([b]),steps=1,sample_refresh_interval=0)
