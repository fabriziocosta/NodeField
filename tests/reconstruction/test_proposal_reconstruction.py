import networkx as nx
import numpy as np
import pytest
import torch

from conditional_node_field_graph_generator.proposal_reconstruction import (
    ProposalReconstructionHead,
    calibrate_proposal_noise,
    fit_proposal_reconstruction,
    refine_embedding_adjacency,
)


def test_head_equivariant_masked_symmetric():
    torch.manual_seed(17)
    m = ProposalReconstructionHead(3, 2, 4, hidden_dim=16, layers=1, heads=2)
    x = torch.randn(2, 5, 3)
    c = torch.randn(2, 2)
    p = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    x[~p] = float("nan")
    d, e = m(x, c, p)
    perm = torch.tensor([3, 0, 4, 1, 2])
    dp, ep = m(x[:, perm], c, p[:, perm])
    torch.testing.assert_close(dp[p[:, perm]], d[:, perm][p[:, perm]], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ep, e[:, perm][:, :, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(e, e.transpose(1, 2))
    deg, prob = m.predict(x, c, p)
    assert (deg[~p] == 0).all() and (deg[0] <= 2).all()
    assert (prob[~(p[:, :, None] & p[:, None, :])] == 0).all()
    assert (torch.diagonal(prob, dim1=1, dim2=2) == 0).all()
    clone = ProposalReconstructionHead(**m.get_config())
    clone.load_state_dict(m.state_dict())
    dd, pp = clone.predict(x, c, p)
    torch.testing.assert_close(dd, deg)
    torch.testing.assert_close(pp, prob)


def test_calibration_and_training():
    rng = np.random.default_rng(2)
    train = np.repeat(np.arange(3.0)[:, None], 2, axis=1)
    generated = train + rng.normal(0, 0.01, train.shape)
    sigma = calibrate_proposal_noise(train, generated, min_noise=0.003, max_noise=0.1)
    assert sigma.shape == (2,) and np.all((sigma >= 0.003) & (sigma <= 0.1))
    m = ProposalReconstructionHead(2, 1, 2, hidden_dim=8, layers=1, heads=2)
    x = torch.randn(3, 3, 2)
    c = torch.ones(3, 1)
    p = torch.ones(3, 3, dtype=torch.bool)
    a = torch.tensor([[[0, 1, 0], [1, 0, 1], [0, 1, 0]]] * 3, dtype=torch.float32)
    old = m.edge[-1].weight.clone()
    loss = fit_proposal_reconstruction(
        m, x, c, a, p, steps=5, batch_size=2, noise_scale=sigma, seed=1
    )
    assert len(loss) == 5 and np.isfinite(loss).all()
    assert not torch.equal(old, m.edge[-1].weight)
    a[0, 0, 0] = 1
    with pytest.raises(ValueError, match="self loops"):
        fit_proposal_reconstruction(m, x, c, a, p, steps=1)


def encoder(matrices):
    # Generic rooted degree and triangle features, same node order.
    a = np.asarray(matrices, dtype=np.int64)
    return np.stack([a.sum(-1), np.diagonal(a @ a @ a, axis1=1, axis2=2) // 2], -1)


def test_reconstruction_preserves_constraints_and_reduces_loss():
    initial = nx.to_numpy_array(nx.cycle_graph(5), dtype=int)
    graph = nx.cycle_graph(3)
    graph.add_edges_from([(0, 3), (3, 4)])
    target = encoder(nx.to_numpy_array(graph, dtype=int)[None])[0]
    original = initial.copy()
    result = refine_embedding_adjacency(
        initial, target, encoder, edge_weight=0, max_evaluations=200, seed=5
    )
    assert np.array_equal(initial, original)
    assert result.final_loss < result.initial_loss
    assert result.final_loss == 0
    assert result.evaluated <= 200
    assert result.adjacency.sum() == initial.sum()
    assert nx.is_connected(nx.from_numpy_array(result.adjacency))
    assert np.array_equal(result.adjacency, result.adjacency.T)
    assert not np.diag(result.adjacency).any()


def test_assignment_option_and_budget():
    graph = nx.path_graph(5)
    a = nx.to_numpy_array(graph, dtype=int)
    target = encoder(a[None])[0][[2, 1, 0, 3, 4]]
    result = refine_embedding_adjacency(
        a, target, encoder, allow_node_reassignment=True, edge_weight=0, max_evaluations=2
    )
    assert result.evaluated == 2 and result.final_loss == 0
    tiny = refine_embedding_adjacency(a, target, encoder, max_evaluations=1)
    assert tiny.evaluated == 1 and np.array_equal(tiny.adjacency, a)
    with pytest.raises(ValueError, match="connected"):
        refine_embedding_adjacency(np.zeros_like(a), target, encoder)


def test_vectorized_demo_matches_networkx():
    from conditional_node_field_graph_generator.extensions.demo.proposal_decoder_experiment import (
        LocalStructureEmbedding,
        diverse_graph_pool,
        edge_array,
        structural_features_batch,
        summarize_diverse,
    )

    graphs = diverse_graph_pool(12, 3)
    x = np.stack(LocalStructureEmbedding().transform(graphs))
    assert np.array_equal(structural_features_batch(edge_array(graphs, 10)), x)
    result = summarize_diverse(
        graphs, len(graphs), expected_edges=[g.number_of_edges() for g in graphs]
    )
    assert result["support_rate"] == pytest.approx(1.0)
    assert result["tv_distance"] == pytest.approx(0.0)


def test_graph_facade_direct_reconstruction_and_refinement(tmp_path):
    from conditional_node_field_graph_generator import (
        ConditionalNodeFieldGenerator,
        ConditionalNodeFieldGraphDecoder,
        ConditionalNodeFieldGraphGenerator,
    )
    from conditional_node_field_graph_generator.conditional_node_field_generator import (
        GeneratedNodeBatch,
    )
    from conditional_node_field_graph_generator.extensions.demo.embedding_mixture_experiment import (
        LocalStructureEmbedding,
        graph_pool,
    )

    class TriangleCondition:
        def fit(self, graphs):
            return self

        def transform(self, graphs):
            return np.asarray([[sum(nx.triangles(g).values()) / 3] for g in graphs])

    graphs = graph_pool(6, 123)
    field = ConditionalNodeFieldGenerator(
        latent_embedding_dimension=8,
        number_of_transformer_layers=1,
        transformer_attention_head_count=2,
        maximum_epochs=1,
        batch_size=3,
        enable_early_stopping=False,
        restore_best_checkpoint=False,
        train_on_all_examples=True,
        artifact_root_dir=str(tmp_path),
        verbose=False,
    )
    g = ConditionalNodeFieldGraphGenerator(
        graph_vectorizer=TriangleCondition(),
        node_graph_vectorizer=LocalStructureEmbedding(),
        conditional_node_generator_model=field,
        use_embedding_svd=False,
        use_feasibility_filtering=False,
        graph_decoder=ConditionalNodeFieldGraphDecoder(
            verbose=False, n_jobs=1, edge_count_slack_penalty=None
        ),
        verbose=False,
    )
    g.fit(graphs)
    proposal, _ = g.fit_mixture_proposals(
        graphs, components=4, hidden_dim=8, layers=1, heads=2, steps=3, batch_size=3
    )
    head, loss, noise = g.fit_proposal_reconstruction(
        graphs, proposal, hidden_dim=8, layers=1, heads=2, steps=3, batch_size=3
    )
    assert len(loss) == 3 and noise.shape == (12,) and head.scaler_signature.any()
    cond = g.graph_encode(graphs[:2])
    decoded, batch = g.decode_with_mixture_proposals(
        cond,
        proposal,
        reconstruction_head=head,
        generator=torch.Generator().manual_seed(11),
        return_generated_nodes=True,
    )
    assert batch.node_presence_mask.all() and len(decoded) == 2
    assert all(len(h) == 8 and h.number_of_edges() == 8 for h in decoded)
    refined, reports = g.refine_proposal_graphs(
        decoded, batch, graph_conditioning=cond, max_evaluations=20, allow_node_reassignment=True
    )
    assert all(len(h) == 8 and h.number_of_edges() == 8 for h in refined)
    assert all(r.final_loss <= r.initial_loss and r.evaluated <= 20 for r in reports)
    categorical, b2 = g.decode_with_mixture_proposals(
        cond,
        proposal,
        reconstruction_head=head,
        degree_probability_weight=1.0,
        generator=torch.Generator().manual_seed(11),
        return_generated_nodes=True,
    )
    assert len(categorical) == 2 and all(h.number_of_edges() == 8 for h in categorical)
    assert b2.node_degree_probabilities.shape[:2] == (2, 8)
    # Keep the identical learned topology head for zero versus joint steps.
    joint_graphs, joint_batch = g.decode_with_mixture_proposals(
        cond, proposal, reconstruction_head=head, refinement_steps=2,
        preserve_proposal_mask=True, refinement_step_size=.01,
        generator=torch.Generator().manual_seed(11), return_generated_nodes=True,
    )
    assert len(joint_graphs) == 2
    np.testing.assert_array_equal(joint_batch.node_presence_mask,batch.node_presence_mask)
    assert joint_batch.node_degree_probabilities.shape == b2.node_degree_probabilities.shape
    assert all(h.number_of_nodes()==8 and h.number_of_edges()==8 for h in joint_graphs)
    from conditional_node_field_graph_generator.experiments.molecular_proposal_refinement import fit_proposal_aware_joint_field
    refiner,history=fit_proposal_aware_joint_field(g,proposal,graphs,steps=3,batch_size=3,seed=21)
    assert len(history)==3 and np.isfinite(history).all()
    refined_batch=field.predict_with_mixture_proposals(
        cond,proposal,reconstruction_head=head,refinement_steps=2,
        preserve_proposal_mask=True,joint_score_model=refiner,
        generator=torch.Generator().manual_seed(11))
    np.testing.assert_array_equal(refined_batch.node_presence_mask,batch.node_presence_mask)
    assert all(np.isfinite(z).all() for z in refined_batch.node_embeddings_list)
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import prepare_training,fit_typed_decoder
    cases=[SimpleNamespace(atoms=np.zeros(len(h),int),adjacency=nx.to_numpy_array(h,dtype=int)) for h in graphs]
    raw_features=SimpleNamespace(graph_rows=lambda cases:csr_matrix(np.array([[1.,len(h.atoms),h.adjacency.sum()] for h in cases])))
    training,_=prepare_training(g,proposal,raw_features,cases,graphs,seed=39,joint_score_model=refiner,
                                refined_steps=(2,))
    assert len(training[0])==2*len(graphs)
    typed,typed_history=fit_typed_decoder(training,device=next(field.model.parameters()).device,
                        steps=2,batch_size=3,seed=41,proposal_fraction=.75,hidden_dim=16,layers=1)
    assert np.isfinite(typed_history).all()
    # The optional consistency objective also honors graph-level features,
    # not just node/edge counts. Deliberately conflicting node and graph
    # targets make the effect of the conditional term observable.
    initial = nx.Graph()
    initial.add_nodes_from(range(8), label="node")
    initial.add_edges_from(nx.cycle_graph(7).edges(), label="edge")
    initial.add_edge(0, 7, label="edge")
    triangle_graph = next(h for h in graphs if sum(nx.triangles(h).values()) > 0)
    target_condition = g.graph_encode([triangle_graph])
    fixture = GeneratedNodeBatch(
        node_embeddings_list=g.node_encode([initial]),
        node_presence_mask=np.ones((1, 8), dtype=bool),
        edge_probability_matrices=[np.full((8, 8), 0.5)],
    )
    unchanged, _ = g.refine_proposal_graphs(
        [initial],
        fixture,
        graph_conditioning=target_condition,
        condition_weight=0.0,
        edge_weight=0.0,
        max_evaluations=200,
    )
    conditioned, _ = g.refine_proposal_graphs(
        [initial],
        fixture,
        graph_conditioning=target_condition,
        condition_weight=20.0,
        edge_weight=0.0,
        max_evaluations=200,
    )
    assert sum(nx.triangles(unchanged[0]).values()) == 0
    assert sum(nx.triangles(conditioned[0]).values()) == 3
    with pytest.raises(ValueError, match="direct, unperturbed"):
        g.decode_with_mixture_proposals(
            cond, proposal, reconstruction_head=head, refinement_steps=1
        )


def test_categorical_degrees_are_optimized_jointly_with_edges():
    from conditional_node_field_graph_generator.conditional_node_field_generator import (
        GeneratedNodeBatch,
    )
    from conditional_node_field_graph_generator.conditional_node_field_graph_decoder import (
        ConditionalNodeFieldGraphDecoder,
    )
    from conditional_node_field_graph_generator.structural_decoder import solve_adjacency

    p = np.full((5, 5), 0.5)
    np.fill_diagonal(p, 0.0)
    mask = np.array([1, 1, 1, 1, 0], dtype=bool)
    point = np.array([3, 1, 1, 1, 0])
    dist = np.full((5, 4), 0.01)
    dist[4] = 0.0
    wanted = np.array([1, 2, 2, 1])
    dist[np.arange(4), wanted] = 0.97
    old, _ = solve_adjacency(
        p, point, target_edge_count=3, active_node_mask=mask, edge_count_slack_penalty=None
    )
    new, report = solve_adjacency(
        p,
        point,
        target_edge_count=3,
        active_node_mask=mask,
        edge_count_slack_penalty=None,
        degree_probabilities=dist,
    )
    assert np.array_equal(old.sum(1), point)
    assert np.array_equal(new.sum(1), np.r_[wanted, 0])
    assert report.optimal and nx.is_connected(nx.from_numpy_array(new[:4, :4]))
    decoder = ConditionalNodeFieldGraphDecoder(
        verbose=False, n_jobs=1, edge_count_slack_penalty=None
    )
    batch = GeneratedNodeBatch(
        node_presence_mask=mask[None],
        node_degree_predictions=point[None],
        node_degree_probabilities=dist[None],
        degree_probability_weight=1.0,
        edge_probability_matrices=[p],
    )
    got = decoder.decode_adjacency_matrix(
        batch,
        predicted_edge_probability_matrices=[p],
        desired_node_counts=[4],
        desired_edge_counts=[3],
    )[0]
    assert np.array_equal(got.sum(1), np.r_[wanted, 0])
    with pytest.raises(ValueError, match="nonempty"):
        solve_adjacency(
            p,
            point,
            target_edge_count=3,
            active_node_mask=mask,
            degree_probabilities=np.zeros_like(dist),
        )


def test_experiment_job_level_decode_agrees_with_batch():
    from conditional_node_field_graph_generator import ConditionalNodeFieldGraphDecoder
    from conditional_node_field_graph_generator.extensions.demo.proposal_decoder_experiment import (
        base_batch,
        decode_arrays,
    )

    p = np.array([[[0, 0.8, 0.3, 0.5], [0.8, 0, 0.8, 0.2], [0.3, 0.8, 0, 0.7], [0.5, 0.2, 0.7, 0]]])
    d = np.array([[1, 2, 2, 1]])
    x = np.zeros((1, 4, 2))
    a = decode_arrays(x, p, d, [3], hard_edge_count=True)
    decoder = ConditionalNodeFieldGraphDecoder(
        verbose=False, n_jobs=1, edge_count_slack_penalty=None
    )
    b = np.stack(
        decoder.decode_adjacency_matrix(
            base_batch(x, p, d),
            predicted_edge_probability_matrices=list(p),
            desired_node_counts=[4],
            desired_edge_counts=[3],
        )
    )
    assert np.array_equal(a, b)
