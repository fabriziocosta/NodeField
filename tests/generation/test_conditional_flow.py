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
