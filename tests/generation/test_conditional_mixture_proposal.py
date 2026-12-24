import numpy as np
import pytest
import torch

from conditional_node_field_graph_generator import ConditionalMixtureProposal
from conditional_node_field_graph_generator.conditional_mixture_proposal import fit_mixture_proposal


@pytest.fixture
def toy():
    torch.manual_seed(7)
    model = ConditionalMixtureProposal(3, 2, components=4, hidden_dim=16, layers=1, heads=2)
    x = torch.randn(2, 4, 3)
    c = torch.randn(2, 2)
    presence = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    visible = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 0]], dtype=torch.bool)
    return model, x, c, presence, visible


def test_hidden_values_never_leak_and_context_is_permutation_invariant(toy):
    model, x, c, presence, visible = toy
    model.eval()
    expected = model(x, c, visible, presence)
    masked = x.clone()
    masked[~visible] = torch.nan
    torch.testing.assert_close(model(masked, c, visible, presence), expected)
    perm = torch.tensor([2, 3, 0, 1])
    torch.testing.assert_close(model(x[:, perm], c, visible[:, perm], presence[:, perm]), expected)
    assert not torch.allclose(model(x, c.flip(0), visible, presence), expected)


def test_loss_excludes_padding_and_detaches_hidden_targets(toy):
    model, x, c, presence, visible = toy
    x.requires_grad_()
    loss = model.loss(x, c, presence, visible=visible)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.gate.weight.grad.abs().sum() > 0
    assert model.centers.grad.abs().sum() > 0
    assert model.raw_scales.grad.abs().sum() > 0
    assert torch.all(x.grad[~visible] == 0)
    x2 = x.detach().clone()
    x2[~presence] = float("nan")
    torch.testing.assert_close(model.loss(x2, c, presence, visible=visible), loss)


def test_gaussian_density_matches_distribution(toy):
    model, x, _, _, _ = toy
    expected = torch.distributions.Normal(model.centers, model.scales).log_prob(
        x[..., None, :]
    ).sum(-1)
    torch.testing.assert_close(model.component_log_prob(x), expected)


def test_random_visibility_and_subset_completion(toy):
    model, x, c, presence, visible = toy
    for seed in range(10):
        v = model.random_visibility(presence, torch.Generator().manual_seed(seed))
        assert not torch.any(v & ~presence)
        assert torch.all((presence & ~v).sum(1) > 0)
    x[~visible] = float("nan")
    out = model.complete(x, c, visible, presence, generator=torch.Generator().manual_seed(11))
    assert model.training
    assert torch.isfinite(out.embeddings).all()
    torch.testing.assert_close(out.embeddings[visible], x[visible])
    torch.testing.assert_close(out.embeddings[~presence], torch.zeros_like(out.embeddings[~presence]))
    assert torch.equal(out.presence_mask, presence)


def test_generation_reproducible_counts_and_serialization(toy):
    model, x, c, presence, _ = toy
    h = fit_mixture_proposal(model, x, c, presence, steps=3, batch_size=2, seed=42)
    assert len(h) == 3 and np.isfinite(h).all()
    a = model.sample(c, [2, 4], capacity=5, generator=torch.Generator().manual_seed(42))
    clone = ConditionalMixtureProposal(**model.get_config())
    clone.load_state_dict(model.state_dict())
    b = clone.sample(c, [2, 4], capacity=5, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(a.embeddings, b.embeddings)
    assert a.presence_mask.sum(1).tolist() == [2, 4]
    assert (a.embeddings[~a.presence_mask] == 0).all()
    with pytest.raises(ValueError, match="positive integers"):
        model.sample(c, [2.5, 4])
    with pytest.raises(ValueError, match="capacity"):
        model.sample(c, [2, 4], capacity=3)


def test_sequential_feedback_is_used(toy, monkeypatch):
    model, _, c, _, _ = toy
    observed = []
    original = model.forward
    def record(x, condition, visible, presence):
        observed.append(visible.sum(1).tolist())
        return original(x, condition, visible, presence)
    monkeypatch.setattr(model, "forward", record)
    model.sample(c, [3, 3])
    assert observed == [[0, 0], [1, 1], [2, 2]]
    observed.clear()
    model.sample(c, [3, 3], independent=True)
    assert observed == [[0, 0], [0, 0], [0, 0]]


def test_low_level_field_warm_start_and_head_projection():
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    m = ConditionalNodeFieldModule(
        number_of_rows_per_example=3, input_feature_dimension=3, condition_feature_dimension=2,
        latent_embedding_dimension=8, number_of_transformer_layers=1,
        transformer_attention_head_count=2, transformer_dropout=0, max_degree=2,
    )
    c = torch.randn(2, 2)
    x = torch.randn(2, 3, 3)
    saved = x.clone()
    y = m.generate(c, initial_embeddings=x, total_steps=0, use_heads_projection=True)
    torch.testing.assert_close(x, y)
    assert m._last_deg_classes.shape == (2, 3)
    y = m.generate(c, initial_embeddings=x, total_steps=2, use_heads_projection=True)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(x, saved)
    with pytest.raises(ValueError, match="shape"):
        m.generate(c, initial_embeddings=x[:, :1], total_steps=0)
    with pytest.raises(ValueError, match="finite"):
        m.generate(c, initial_embeddings=x * torch.nan, total_steps=0)


def test_wrapper_scales_proposals_and_reuses_existing_heads():
    from conditional_node_field_graph_generator.conditional_node_field_generator import (
        ConditionalNodeFieldGenerator, GraphConditioningBatch, NodeGenerationBatch,
    )
    g = ConditionalNodeFieldGenerator(latent_embedding_dimension=8, number_of_transformer_layers=1,
                                      transformer_attention_head_count=2, sampling_steps=2, verbose=False)
    x = [np.array([[10., 2.], [20., 4.]]), np.array([[30., 6.], [40., 8.], [50., 10.]])]
    p = np.array([[1, 1, 0], [1, 1, 1]], dtype=bool)
    nodes = NodeGenerationBatch(node_embeddings_list=x, node_presence_mask=p,
                                node_degree_targets=np.ones((2, 3), dtype=int))
    cond = GraphConditioningBatch(graph_embeddings=np.array([[1.], [2.]]),
                                  node_counts=np.array([2, 3]), edge_counts=np.array([1, 2]))
    g.setup(nodes, cond)
    before = {k: v.clone() for k, v in g.model.state_dict().items()}
    model, history = g.fit_mixture_proposals(nodes, cond, components=4, hidden_dim=16, layers=1,
                                             heads=2, steps=3, batch_size=2, seed=11)
    for key, value in before.items():
        torch.testing.assert_close(g.model.state_dict()[key], value)
    assert len(history) == 3
    # Reproduce the direct proposal in scaled space then invert using the field
    # scaler. The facade may select only a subset using the existing heads.
    c = torch.as_tensor(g._transform_condition_array(g._compose_condition_array(cond)), dtype=torch.float32)
    c = c.to(next(g.model.parameters()).device)
    seed = 123
    direct = model.sample(c, [2, 3], capacity=3,
                          generator=torch.Generator(device=c.device).manual_seed(seed))
    rng = torch.Generator(device=c.device).manual_seed(seed)
    batch = g.predict_with_mixture_proposals(cond, model, refinement_steps=0, generator=rng)
    assert len(batch) == 2 and batch.node_degree_predictions.shape == (2, 3)
    # All occupied slots' unscaled values agree whenever selected by the
    # normal existence head (inactive proposal slots start as Gaussian noise).
    proposal_orig = g._inverse_transform_input(direct.embeddings.detach().cpu().numpy())
    for i, vals in enumerate(batch.node_embeddings_list):
        mask = batch.node_presence_mask[i]
        if not mask.any():
            continue
        keep = p[i][mask]
        np.testing.assert_allclose(vals[keep], proposal_orig[i][mask][keep], rtol=1e-5, atol=1e-5)
    masked_score = g.predict(cond, preserve_conditioned_population=True)
    np.testing.assert_array_equal(masked_score.node_presence_mask, p)
    assert [len(v) for v in masked_score.node_embeddings_list] == [2,3]
    masked = g.predict_with_mixture_proposals(cond, model, refinement_steps=2,
                 preserve_proposal_mask=True,generator=torch.Generator(device=c.device).manual_seed(seed))
    np.testing.assert_array_equal(masked.node_presence_mask,p)
    assert [len(v) for v in masked.node_embeddings_list]==[2,3]
    assert model.scaler_signature.any()
    g.x_scaler.min_ = g.x_scaler.min_ + 0.1
    with pytest.raises(ValueError, match="different fitted scaler"):
        g.predict_with_mixture_proposals(cond, model)


def test_synthetic_metrics_reject_incoherent_sets():
    from conditional_node_field_graph_generator.extensions.demo.conditional_mixture_experiment import make_sets, evaluate
    x, c, _ = make_sets(1024, 17)
    assert evaluate(x, c)["valid_set"] > 0.89
    # Shuffle nodes between graphs of the same condition: preserve marginals,
    # destroy the coherent joint configuration.
    y = x.clone()
    for v in (0, 1):
        rows = (c.argmax(1) == v).nonzero(as_tuple=True)[0]
        for j in range(x.shape[1]):
            y[rows, j] = x[rows.roll(j * 7), j]
    assert evaluate(y, c)["node_support"] > .95
    assert evaluate(y, c)["valid_set"] < .08


def test_warm_start_preserves_active_proposals_and_noise_is_reproducible(toy):
    model, _, c, _, _ = toy
    proposal = model.sample(c, [2, 3], capacity=4,
                            generator=torch.Generator().manual_seed(17))
    a = proposal.warm_start(generator=torch.Generator().manual_seed(18))
    b = proposal.warm_start(generator=torch.Generator().manual_seed(18))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[proposal.presence_mask],
                               proposal.embeddings[proposal.presence_mask])
    assert a[~proposal.presence_mask].abs().sum() > 0


def test_set_geometry_metric_is_permutation_invariant():
    from conditional_node_field_graph_generator.extensions.demo.conditional_mixture_experiment import make_sets, evaluate
    x, c, _ = make_sets(128, 12)
    a, b = evaluate(x,c), evaluate(x[:,torch.tensor([3,1,4,2,0,5])],c)
    assert a["set_projection_w1"] == pytest.approx(b["set_projection_w1"], abs=1e-7)
    assert a["node_sliced_w1"] == pytest.approx(b["node_sliced_w1"], abs=1e-7)


def test_exhaustive_small_catalogue_and_embedding_assignment():
    import networkx as nx
    from sklearn.preprocessing import MinMaxScaler
    from conditional_node_field_graph_generator.extensions.demo.conditional_mixture_graph_diagnostic import (
        unicyclic_catalogue, nearest_embedding_graph,
    )
    from conditional_node_field_graph_generator.extensions.demo.embedding_mixture_experiment import LocalStructureEmbedding
    catalogue = unicyclic_catalogue(5)
    assert all(len(g)==5 and g.number_of_edges()==5 and nx.is_connected(g) for g in catalogue)
    assert {len(nx.cycle_basis(g)[0]) for g in catalogue} == {3,4,5}
    assert not any(nx.is_isomorphic(a,b) for i,a in enumerate(catalogue) for b in catalogue[:i])
    vectors = np.stack(LocalStructureEmbedding().transform(catalogue))
    scaler = MinMaxScaler().fit(vectors.reshape(-1,vectors.shape[-1]))
    features = scaler.transform(vectors.reshape(-1,vectors.shape[-1])).reshape(vectors.shape)
    for graph, x in zip(catalogue,vectors):
        nearest = nearest_embedding_graph(x[::-1], catalogue, features, scaler)
        assert len(nx.cycle_basis(graph)[0]) == len(nx.cycle_basis(nearest)[0])


def test_refinement_override_does_not_change_normal_sampler():
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    m = ConditionalNodeFieldModule(
        number_of_rows_per_example=3,input_feature_dimension=3,condition_feature_dimension=2,
        latent_embedding_dimension=8,number_of_transformer_layers=1,
        transformer_attention_head_count=2,transformer_dropout=0,max_degree=2,
        sampling_step_size=.01,langevin_noise_scale=.1,
    )
    c,x = torch.randn(2,2),torch.randn(2,3,3)
    gentle = m.generate(c,total_steps=2,initial_embeddings=x,
                        refinement_step_size=.001,refinement_noise_scale=0.)
    assert torch.isfinite(gentle).all()
    assert m.sampling_step_size == .01 and m.langevin_noise_scale == .1
    with pytest.raises(ValueError,match="positive"):
        m.generate(c,total_steps=2,initial_embeddings=x,refinement_step_size=0)


def test_masked_joint_refinement_ignores_padding_and_keeps_population():
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    m = ConditionalNodeFieldModule(
        number_of_rows_per_example=3,input_feature_dimension=3,condition_feature_dimension=2,
        latent_embedding_dimension=8,number_of_transformer_layers=1,
        transformer_attention_head_count=2,transformer_dropout=0,max_degree=2)
    c=torch.randn(2,2);x=torch.randn(2,3,3)
    mask=torch.tensor([[True,True,False],[True,False,False]])
    other=x.clone();other[~mask]+=1000
    a=m.generate(c,total_steps=3,initial_embeddings=x,initial_node_mask=mask,
                 refinement_noise_scale=0.,use_heads_projection=True)
    b=m.generate(c,total_steps=3,initial_embeddings=other,initial_node_mask=mask,
                 refinement_noise_scale=0.,use_heads_projection=True)
    torch.testing.assert_close(a,b)
    assert torch.count_nonzero(a[~mask])==0
    assert torch.equal(m._last_node_presence_mask,mask)
    with pytest.raises(ValueError,match="Boolean"):
        m.generate(c,total_steps=1,initial_embeddings=x,initial_node_mask=mask.float())


def test_absolute_node_coordinates_can_affect_field_energy():
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    torch.manual_seed(23)
    kwargs=dict(number_of_rows_per_example=3,input_feature_dimension=5,condition_feature_dimension=2,
                latent_embedding_dimension=8,number_of_transformer_layers=1,transformer_attention_head_count=2,max_degree=3)
    x=torch.randn(2,3,5);c=torch.randn(2,2);mask=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    shift=torch.tensor([.8,-.5,.4])[None,:,None]
    legacy=ConditionalNodeFieldModule(**kwargs).eval()
    score,e,_=legacy._compute_score_field(x.clone().requires_grad_(),c,node_mask=mask,create_graph=False)
    _,shift_e,_=legacy._compute_score_field((x+shift).requires_grad_(),c,node_mask=mask,create_graph=False)
    torch.testing.assert_close(e,shift_e,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(score.sum(-1),torch.zeros_like(score.sum(-1)),atol=1e-6,rtol=0)
    raw=ConditionalNodeFieldModule(**kwargs,normalize_node_inputs=False).eval()
    score2,e2,_=raw._compute_score_field(x.clone().requires_grad_(),c,node_mask=mask,create_graph=False)
    _,shift_e2,_=raw._compute_score_field((x+shift).requires_grad_(),c,node_mask=mask,create_graph=False)
    assert (e2-shift_e2).abs().max()>1e-4
    assert score2.sum(-1)[mask].abs().max()>1e-4


def test_proposal_aware_joint_score_uses_same_condition_and_active_mask():
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    class Score(torch.nn.Module):
        input_feature_dimension=3
        condition_feature_dimension=2
        number_of_rows_per_example=3
        def _compute_score_field(self,x,c,node_mask,create_graph):
            self.condition=c.detach().clone();self.mask=node_mask.detach().clone()
            return torch.ones_like(x),None,None
    model=ConditionalNodeFieldModule(number_of_rows_per_example=3,input_feature_dimension=3,
        condition_feature_dimension=2,latent_embedding_dimension=8,number_of_transformer_layers=1,
        transformer_attention_head_count=2,max_degree=2)
    z=torch.randn(2,3,3);c=torch.randn(2,2);m=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    ref=Score()
    refined=model.generate(c,total_steps=2,initial_embeddings=z,initial_node_mask=m,
        refinement_step_size=.01,refinement_noise_scale=0.,joint_score_model=ref)
    torch.testing.assert_close(ref.condition,c)
    torch.testing.assert_close(ref.mask,m)
    torch.testing.assert_close(refined[m],z[m]+.02)
    assert torch.count_nonzero(refined[~m])==0
    with pytest.raises(ValueError,match="population mask"):
        model.generate(c,total_steps=1,initial_embeddings=z,joint_score_model=ref)


def test_joint_alignment_is_permutation_invariant():
    from conditional_node_field_graph_generator.experiments.molecular_proposal_refinement import aligned_clean
    x=np.array([[[1.,2.],[3.,4.],[8.,7.],[0.,0.]]])
    z=x[:,[2,0,1,3]];mask=np.array([[1,1,1,0]],bool)
    np.testing.assert_array_equal(aligned_clean(x,z,mask),z)
    np.testing.assert_array_equal(aligned_clean(x[:,[1,2,0,3]],z,mask),z)


def test_additive_condition_is_preserved_through_joint_dynamics():
    from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
    g=ConditionalNodeFieldModule(number_of_rows_per_example=3,input_feature_dimension=4,
        condition_feature_dimension=2,latent_embedding_dimension=8,number_of_transformer_layers=1,
        transformer_attention_head_count=2,max_degree=2)
    c=torch.randn(2,2);z=torch.randn(2,3,4)
    m=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    goal=torch.tensor([[2.,-1.],[1.,3.]])
    y=g.generate(c,total_steps=0,initial_embeddings=z,initial_node_mask=m,
                 additive_feature_indices=[1,3],additive_sum_target=goal)
    torch.testing.assert_close(y[:,:,[1,3]].sum(1),goal)
    torch.testing.assert_close(y[:,:,[0,2]][m],z[:,:,[0,2]][m])
    assert torch.count_nonzero(y[~m])==0
    y=g.generate(c,total_steps=5,initial_embeddings=z,initial_node_mask=m,
        refinement_step_size=.01,refinement_noise_scale=.25,
        additive_feature_indices=[1,3],additive_sum_target=goal)
    torch.testing.assert_close(y[:,:,[1,3]].sum(1),goal,atol=1e-5,rtol=1e-5)
    assert torch.count_nonzero(y[~m])==0
