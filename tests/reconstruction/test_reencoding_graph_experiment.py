"""Scientific protocol checks for the synthetic graph re-encoding benchmark."""
import networkx as nx
import numpy as np

from conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment import (
    FAMILIES,
    UNSEEN_FAMILY,
    Request,
    StructuralCondition,
    LocalStructureEmbedding,
    batched_node_features,
    batched_statistics,
    condition_batch,
    matrix_for_graph,
    sample_graph,
    target_family,
    valid_matrix,
)


def test_requested_descriptors_match_random_graphs_and_batch_encoder():
    rng = np.random.default_rng(43)
    for n in (10, 12, 14, 32, 96):
        requests = [Request(family, n) for family in (*FAMILIES, UNSEEN_FAMILY) for _ in range(3)]
        graphs = [sample_graph(r, rng) for r in requests]
        matrices = np.stack([matrix_for_graph(g) for g in graphs])
        np.testing.assert_allclose(batched_node_features(matrices),
                                   LocalStructureEmbedding().transform(graphs))
        # Float32 matrix implementation, normalization of fractions.
        np.testing.assert_allclose(batched_statistics(matrices),
                                   StructuralCondition().transform(graphs), atol=1e-7)
        np.testing.assert_allclose(condition_batch(requests).graph_embeddings,
                                   StructuralCondition().transform(graphs))
        for g, a, r in zip(graphs, matrices, requests):
            assert valid_matrix(a, r.n, r.edge_count)
            assert target_family(g, r)


def test_family_metric_is_stronger_than_condition_for_open_chord():
    # Both chord distances have the same scalar conditions. Only distance
    # four is the learned reference family. A condition-perfect graph need
    # not belong to the requested graph family.
    n = 12
    graph = nx.cycle_graph(n)
    graph.add_edge(0, 5)
    wanted = Request("chord_open", n)
    np.testing.assert_allclose(StructuralCondition().transform([graph])[0], wanted.statistics)
    assert not target_family(graph, wanted)


def test_conditioning_is_explicit_counts_and_three_stats():
    requests = [Request("short_cycle", 12), Request("long_cycle", 12), Request("middle_cycle", 12)]
    cond = condition_batch(requests)
    assert cond.graph_embeddings.shape == (3, 3)
    assert cond.condition_node_embeddings is None
    np.testing.assert_array_equal(cond.node_counts, [12, 12, 12])
    np.testing.assert_array_equal(cond.edge_counts, [12, 12, 12])
    np.testing.assert_allclose(cond.graph_embeddings[:, 1], [3/12, 10/12, 6/12])


def test_fallback_initialization_uses_exact_count_probability_only():
    from conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment import (
        _connected_probability_fallback,
    )
    n, m = 12, 13
    rng = np.random.default_rng(42)
    p = rng.random((n, n))
    p = (p + p.T) / 2
    a = _connected_probability_fallback(p, m)
    b = _connected_probability_fallback(p, m)
    assert valid_matrix(a, n, m)
    np.testing.assert_array_equal(a, b)


def test_failed_ilp_is_flagged_and_replaced_by_a_feasible_initial_graph():
    from conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment import _decode_one

    class NoFeasibleILP:
        def get_degree_targets(self, degrees, mask, desired_edge_count):
            return degrees

        def optimize_adjacency_matrix(self, *args, **kwargs):
            raise RuntimeError("Adjacency ILP did not produce a feasible solution (timeout)")

    p = np.full((10, 10), 0.3)
    original = p.copy()
    a, status = _decode_one(NoFeasibleILP(), p, np.ones(10), 11)
    assert status == "mst_fallback_no_feasible_ilp"
    assert valid_matrix(a, 10, 11)
    np.testing.assert_array_equal(p, original)


def test_invalid_sample_remains_in_support_and_condition_denominators():
    from conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment import graph_metrics

    def must_not_encode(x):
        raise AssertionError("Invalid graphs should not be encoded.")

    request = Request("short_cycle", 12)
    row = graph_metrics(np.full((12, 12), -1), request, np.zeros((12, 12)),
                        request.statistics, must_not_encode, must_not_encode)
    assert not row["valid"]
    assert not row["family_match"]
    assert not row["condition_exact"]
    assert row["node_mse"] is None
    assert row["target_core"] == 3


def test_supported_shape_ids_are_exact_and_permutation_invariant():
    from conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment import _shape_id

    a = nx.to_numpy_array(nx.path_graph(10), dtype=np.int8)
    perm = np.random.default_rng(12).permutation(10)
    b = a[np.ix_(perm, perm)]
    c = nx.to_numpy_array(nx.star_graph(9), dtype=np.int8)
    reps = []
    assert _shape_id(a, reps) == _shape_id(b, reps) == 0
    assert _shape_id(c, reps) == 1
    assert len(reps) == 2
