"""Unit, invariant, and public integration tests for discrete re-encoding."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from conditional_node_field_graph_generator import (
    EdgeMove,
    EmbeddingObjective,
    FunctionalObjective,
    GraphConstraints,
    GraphMatrixCodec,
    GraphReencoder,
    ObjectiveEvaluation,
    RewireMoves,
    ScoredState,
    SearchConfig,
    reencode_adjacency,
    reencode_graph,
)


def adjacency(graph):
    return nx.to_numpy_array(graph, dtype=np.int64, weight=None)


def node_features(matrices):
    a = (np.asarray(matrices) != 0).astype(np.int64)
    return np.stack(
        [a.sum(-1), np.diagonal(a @ a @ a, axis1=1, axis2=2) / 2], axis=-1
    )


def triangle_condition(matrices):
    return node_features(matrices)[:, :, 1].sum(axis=1, keepdims=True) / 3


def cycle_to_triangle():
    a = adjacency(nx.cycle_graph(5))
    b = adjacency(nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3), (3, 4)]))
    return a, b


def test_deterministic_unique_batched_search_and_trace():
    a, b = cycle_to_triangle()
    original = a.copy()
    target = node_features(b[None])[0]
    requests = []

    def encode(matrices):
        assert len(matrices) <= 7
        assert not matrices.flags.writeable
        requests.extend(m.tobytes() for m in matrices)
        return node_features(matrices)

    r = reencode_adjacency(
        a, target, encode, max_evaluations=100, batch_size=7, seed=13
    )
    assert r.final_loss == 0 and r.initial_loss > 0
    assert r.stats.stop_reason == "target_reached"
    assert r.evaluated == len(requests) == len(set(requests)) <= 100
    assert r.stats.encoder_batches > 1
    assert r.stats.proposed >= r.evaluated - 1
    # With early target exit, some screened valid proposals may not be encoded.
    assert r.stats.proposed - r.stats.duplicates - r.stats.rejected >= r.evaluated - 1
    assert np.array_equal(a, original)
    assert np.array_equal(r.adjacency, r.adjacency.T)
    assert not np.diag(r.adjacency).any()
    assert r.adjacency.sum() == a.sum()
    assert nx.is_connected(nx.from_numpy_array(r.adjacency))
    assert np.all(np.diff([t.best_loss for t in r.trace]) <= 1e-12)
    assert r.trace[-1].evaluated == r.evaluated
    again = reencode_adjacency(
        a, target, node_features, max_evaluations=100, batch_size=7, seed=13
    )
    assert np.array_equal(r.adjacency, again.adjacency)
    assert r.trace == again.trace
    assert r.initial_components["embedding_mse"] == pytest.approx(r.initial_loss)


def test_soft_condition_steers_with_separate_normalized_objective():
    a, b = cycle_to_triangle()
    target = node_features(a[None])[0]
    common = dict(
        condition_target=triangle_condition(b[None])[0],
        encode_conditions=triangle_condition,
        edge_weight=0,
        max_evaluations=250,
        seed=4,
    )
    zero = reencode_adjacency(a, target, node_features, condition_weight=0, **common)
    steered = reencode_adjacency(a, target, node_features, condition_weight=10, **common)
    assert triangle_condition(zero.adjacency[None])[0, 0] == 0
    assert zero.final_components["condition_mse"] == 1  # measured, although inactive
    assert triangle_condition(steered.adjacency[None])[0, 0] == 1
    assert steered.initial_components["condition_mse"] == 1
    assert steered.final_components["condition_mse"] == 0
    f = steered.final_components
    assert steered.final_loss == pytest.approx(f["embedding_mse"] + 10 * f["condition_mse"])
    # Joint callback is equivalent to independent encoder callbacks.
    kwargs = {k: v for k, v in common.items() if k != "encode_conditions"}
    joint = reencode_adjacency(
        a, target, lambda m: (node_features(m), triangle_condition(m)),
        condition_weight=10, **kwargs,
    )
    assert np.array_equal(joint.adjacency, steered.adjacency)
    assert joint.final_components == steered.final_components


def test_feature_weights_and_priors_have_independent_normalizations():
    a = adjacency(nx.path_graph(3))
    x = node_features(a[None])[0]
    target = x + np.array([2, 3])
    p = np.full((3, 3), 0.8)
    deg = np.array([[0.1, 0.9], [0.2, 0.8], [0.1, 0.9]])  # degree 2 unseen
    r = reencode_adjacency(
        a, target, node_features,
        embedding_feature_weights=[3, 1],
        edge_probabilities=p, edge_weight=2,
        degree_probabilities=deg, degree_weight=0.5,
        max_evaluations=1,
    )
    assert r.initial_loss == r.final_loss
    f = r.final_components
    assert f["embedding_mse"] == pytest.approx((3 * 4 + 9) / 4)
    assert f["edge_nll"] == pytest.approx((-2 * np.log(0.8) - np.log(0.2)) / 3)
    assert f["degree_nll"] == pytest.approx((-2 * np.log(0.9) - np.log(1e-6)) / 3)
    assert r.final_loss == pytest.approx(
        f["embedding_mse"] + 2 * f["edge_nll"] + 0.5 * f["degree_nll"]
    )


def test_grouped_reassignment_and_fixed_pair_rejection():
    a = adjacency(nx.path_graph(4))
    target = node_features(a[None])[0][[1, 0, 2, 3]]
    kwargs = dict(
        allow_node_reassignment=True,
        max_evaluations=1,
        reassignment_groups=[0, 0, 1, 1],
    )
    aligned = reencode_adjacency(a, target, node_features, **kwargs)
    assert aligned.evaluated == 1  # assignment derived from the same encoding
    assert aligned.stats.alignment_alternatives == 1
    assert aligned.final_loss == 0 and aligned.initial_loss > 0
    assert aligned.accepted_moves == 1
    singleton = reencode_adjacency(
        a, target, node_features, allow_node_reassignment=True,
        reassignment_groups=[0, 1, 2, 3], max_evaluations=1,
    )
    assert np.array_equal(singleton.adjacency, a)
    assert singleton.final_loss > 0
    fixed = np.zeros_like(a, dtype=bool)
    fixed[1, 2] = fixed[2, 1] = True
    locked = reencode_adjacency(a, target, node_features, fixed_pairs=fixed, **kwargs)
    assert np.array_equal(locked.adjacency, a)
    assert locked.stats.alignment_rejected == 1
    # Domain validator must also see aligned matrices before acceptance.
    inspected = []
    def validity(m):
        inspected.append(m.copy())
        return bool(m[1, 2])
    blocked = reencode_adjacency(a, target, node_features, validity=validity, **kwargs)
    assert np.array_equal(blocked.adjacency, a)
    assert len(inspected) == 2 and blocked.stats.alignment_rejected == 1


def test_alignment_compares_full_prior_objective_not_only_node_mse():
    a = adjacency(nx.path_graph(4))
    # The reassignment would fix a small node mismatch but break strong priors.
    target = node_features(a[None])[0][[1, 0, 2, 3]]
    p = np.where(a, 0.999, 0.001)
    r = reencode_adjacency(
        a, target, node_features,
        allow_node_reassignment=True, max_evaluations=1,
        edge_probabilities=p, edge_weight=100,
    )
    assert r.stats.alignment_alternatives
    assert np.array_equal(r.adjacency, a)
    assert r.final_loss == r.initial_loss


def typed_features(matrices):
    a = np.asarray(matrices)
    return np.stack([np.count_nonzero(a, axis=-1), a.sum(axis=-1)], axis=-1)


def test_typed_inventory_valence_and_explicit_relabel_modes():
    a = adjacency(nx.path_graph(5))
    a[1, 2] = a[2, 1] = 2
    b = a.copy()
    b[1, 2] = b[2, 1] = 1
    b[2, 3] = b[3, 2] = 2
    target = typed_features(b[None])[0]
    calls = []
    def valid(m):
        assert not m.flags.writeable
        calls.append(m.copy())
        return bool((m.sum(axis=1) <= [1, 3, 3, 3, 1]).all())
    r = reencode_adjacency(
        a, target, typed_features, validity=valid, max_evaluations=150,
        moves=RewireMoves(include_relocations=False, include_swaps=False),
    )
    assert r.final_loss == 0 and r.stats.rejected_by_reason["domain validity"] > 0
    assert np.array_equal(r.adjacency != 0, a != 0)
    assert sorted(r.adjacency[r.adjacency > 0]) == sorted(a[a > 0])
    assert (r.adjacency.sum(axis=1) <= [1, 3, 3, 3, 1]).all()
    # New bond types may only be introduced when label-inventory preservation is off.
    c = a.copy()
    c[0, 1] = c[1, 0] = 3
    with pytest.raises(ValueError, match="Relabeling requires"):
        reencode_adjacency(a, typed_features(c[None])[0], typed_features, edge_label_values=[3])
    relabel = reencode_adjacency(
        a, typed_features(c[None])[0], typed_features,
        preserve_edge_labels=False, edge_label_values=[1, 2, 3],
        max_evaluations=100,
        moves=RewireMoves(
            include_relocations=False, include_swaps=False, include_label_swaps=False,
            relabel_values=[1, 2, 3],
        ),
    )
    assert relabel.final_loss == 0 and relabel.adjacency.max() == 3
    assert np.count_nonzero(relabel.adjacency) == np.count_nonzero(a)
    with pytest.raises(ValueError, match="domain validity"):
        reencode_adjacency(a, target, typed_features, validity=lambda _: False)


def test_custom_moves_and_objective_screen_every_candidate():
    a = adjacency(nx.path_graph(4))
    b = a.copy()
    b[1, 2] = b[2, 1] = 0
    b[0, 2] = b[2, 0] = 1
    wrong_size = a[:3, :3]
    asymmetric = a.copy()
    asymmetric[0, 1] = 0
    count = a.copy()
    count[0, 2] = count[2, 0] = 1
    disconnected = a.copy()
    disconnected[2, 3] = disconnected[3, 2] = 0
    disconnected[0, 2] = disconnected[2, 0] = 1
    mislabeled = a.copy()
    mislabeled[0, 1] = mislabeled[1, 0] = 2
    inspected = []

    def proposals(matrix, context):
        assert not matrix.flags.writeable
        yield wrong_size
        yield asymmetric
        yield count
        yield disconnected
        yield mislabeled
        yield b
        yield b
        yield a

    def loss(m):
        inspected.extend(m.copy())
        return ((m - b) ** 2).sum(axis=(1, 2))

    r = GraphReencoder(
        FunctionalObjective(loss), moves=proposals,
        config=SearchConfig(max_evaluations=20, max_iterations=2, target_loss=0),
    ).search(a)
    assert r.final_loss == 0 and r.evaluated == 2
    assert len(inspected) == 2
    assert r.stats.rejected == 5
    assert r.stats.rejected_by_reason == {
        "simple symmetric integer topology": 2,
        "edge count": 1,
        "connected": 1,
        "edge label inventory": 1,
    }
    assert r.stats.duplicates == 2
    assert r.stats.stop_reason == "target_reached"
    with pytest.raises(ValueError, match="nonfinite|finite"):
        GraphReencoder(FunctionalObjective(lambda m: np.full(len(m), np.nan))).search(a)


def test_constraints_override_and_custom_aligned_candidate():
    a = adjacency(nx.path_graph(4))
    b = a.copy()
    b[1, 2] = b[2, 1] = 0
    b[0, 2] = b[2, 0] = 1

    class AdditionalConstraint(GraphConstraints):
        def rejection_reason(self, matrix):
            reason = super().rejection_reason(matrix)
            return reason if reason else ("custom" if matrix[0, 2] else None)

    constraint = AdditionalConstraint(a)

    class Objective:
        def evaluate(self, matrices):
            return [
                ObjectiveEvaluation(
                    ScoredState(m, 1, np.ones(len(m))),
                    # A custom score cannot silently bypass a subclass constraint.
                    ScoredState(b, 0, np.zeros(len(m))),
                )
                for m in matrices
            ]

    r = GraphReencoder(
        Objective(), moves=lambda m, ctx: [b], config=SearchConfig(max_evaluations=5)
    ).search(a, constraints=constraint)
    assert r.final_loss == 1
    assert r.stats.alignment_rejected == 1
    assert r.stats.rejected_by_reason["custom"] == 1
    with pytest.raises(ValueError, match="bound"):
        GraphReencoder(Objective()).search(b, constraints=constraint)


def test_fixed_pairs_limits_and_singleton_dense_cases():
    a = adjacency(nx.complete_graph(4))
    target = node_features(a[None])[0] + 0.3
    r = reencode_adjacency(a, target, node_features)
    assert r.evaluated == 1
    assert r.stats.stop_reason == "no_new_valid_candidates"
    one = np.zeros((1, 1), int)
    r = reencode_adjacency(one, np.array([[0, 0]]), node_features)
    assert r.evaluated == 1 and r.final_loss == 0
    a, b = cycle_to_triangle()
    r = reencode_adjacency(a, node_features(b[None])[0], node_features, max_iterations=0)
    assert r.evaluated == 1 and r.stats.stop_reason == "iteration_budget"
    with pytest.raises(ValueError, match="connected"):
        reencode_adjacency(np.zeros((5, 5), int), node_features(b[None])[0], node_features)
    disconnected = reencode_adjacency(
        np.zeros((5, 5), int), node_features(b[None])[0], node_features,
        enforce_connectivity=False,
    )
    assert disconnected.evaluated == 1
    all_fixed = np.ones_like(a, dtype=bool)
    locked = reencode_adjacency(a, node_features(b[None])[0], node_features, fixed_pairs=all_fixed)
    assert locked.evaluated == 1 and locked.stats.rejected > 0
    assert np.array_equal(locked.adjacency, a)


def test_more_than_64_nodes_bounded_search():
    a = adjacency(nx.path_graph(72))
    # A single pivot relocation retains connectivity and edge count.
    target = node_features(a[None])[0] + 0.04
    r = reencode_adjacency(
        a, target, node_features, max_evaluations=12, neighbors_per_state=4,
        batch_size=3, target_loss=None,
    )
    assert r.evaluated <= 12 and r.final_loss <= r.initial_loss
    assert nx.is_connected(nx.from_numpy_array(r.adjacency))
    assert np.count_nonzero(r.adjacency) == np.count_nonzero(a)


@pytest.mark.parametrize("kwargs,match", [
    (dict(max_evaluations=True), "max_evaluations"),
    (dict(max_evaluations=0), "max_evaluations"),
    (dict(beam_width=0), "beam_width"),
    (dict(max_iterations=-1), "max_iterations"),
    (dict(edge_weight=-1), "edge_weight"),
    (dict(embedding_feature_weights=[0, 0]), "embedding_feature_weights"),
    (dict(reassignment_groups=["x"]), "reassignment_groups"),
    (dict(exploration_fraction=2.0), "exploration_fraction"),
    (dict(fixed_pairs=np.ones((4, 4), dtype=int)), "fixed_pairs"),
])
def test_invalid_controls(kwargs, match):
    a = adjacency(nx.path_graph(4))
    with pytest.raises(ValueError, match=match):
        reencode_adjacency(a, node_features(a[None])[0], node_features, **kwargs)


def test_invalid_matrix_and_encoder_output():
    a = adjacency(nx.path_graph(4))
    target = node_features(a[None])[0]
    for modification in (a + np.eye(4), a + 0.5 * a, -a):
        with pytest.raises(ValueError, match="symmetric"):
            reencode_adjacency(modification, target, node_features)
    with pytest.raises(ValueError, match="Target embeddings"):
        reencode_adjacency(a, np.ones((3, 2)), node_features)
    with pytest.raises(ValueError, match="Node encoder output"):
        reencode_adjacency(a, target, lambda m: np.full((len(m), 4, 2), np.nan))
    with pytest.raises(ValueError, match="Condition encoder output"):
        reencode_adjacency(a, target, node_features, condition_target=[1])


def test_networkx_typed_codec_and_grouped_reconstruction_with_cache():
    graph = nx.Graph(info={"key": [4]})
    graph.add_nodes_from([
        ("b", {"atom": "C", "features": np.array([1, 2])}),
        ("a", {"atom": "O", "features": np.array([2, 1])}),
        ("d", {"atom": "C", "features": np.array([1, 2])}),
        ("c", {"atom": "C", "features": np.array([1, 2])}),
    ])
    graph.add_edges_from([
        ("a", "b", {"bond": 1}), ("b", "d", {"bond": 2}), ("d", "c", {"bond": 1}),
    ])
    codec = GraphMatrixCodec(graph)
    decoded = codec.decode(codec.adjacency)
    assert list(decoded) == list(graph)
    assert set(codec.reassignment_groups) == {0, 1}
    assert codec.reassignment_groups[0] == codec.reassignment_groups[2]
    assert codec.reassignment_groups[0] != codec.reassignment_groups[1]
    decoded.graph["info"]["key"].append(9)
    decoded.nodes["b"]["features"][0] = -1
    assert graph.graph["info"]["key"] == [4]
    assert graph.nodes["b"]["features"][0] == 1

    def encode_graphs(graphs):
        # The encoding is equivariant inside static atom groups.
        return np.asarray([
            [
                [g.degree[u], sum(g.edges[u, v]["bond"] for v in g[u])]
                for u in g
            ] for g in graphs
        ])

    wanted = graph.copy()
    wanted.edges["b", "d"]["bond"] = 1
    wanted.edges["d", "c"]["bond"] = 2
    target = encode_graphs([wanted])[0]
    checks = []
    def valid(g):
        checks.append(g.number_of_edges())
        return all(sum(g.edges[u, v]["bond"] for v in g[u]) <= 4 for u in g)
    args = dict(
        allow_node_reassignment=True,
        graph_validity=valid,
        max_evaluations=150,
        edge_weight=0,
    )
    refined, report = reencode_graph(graph, target, encode_graphs, **args)
    cached, cache_report = reencode_graph(
        graph, target, encode_graphs, encoder_cache_entries=100, **args
    )
    assert report.final_loss == 0
    assert report.final_loss == cache_report.final_loss
    assert cache_report.encoder_cache_info.requested == cache_report.evaluated
    assert cache_report.encoder_cache_info.encoded <= cache_report.evaluated
    assert list(refined) == list(graph) == list(cached)
    assert sorted(g["bond"] for _, _, g in refined.edges(data=True)) == [1, 1, 2]
    assert checks and set(checks) == {3}
    assert graph.edges["b", "d"]["bond"] == 2


def test_public_fitted_facade_typed_slots_and_constraint():
    from conditional_node_field_graph_generator import ConditionalNodeFieldGraphGenerator
    from conditional_node_field_graph_generator.conditional_node_field_generator import (
        GeneratedNodeBatch, GraphConditioningBatch,
    )

    class Identity:
        def transform(self, x):
            return x

    class FittedField:
        x_scaler = Identity()
        def _require_proposal_compatible(self):
            pass
        def _compose_condition_array(self, c):
            return np.asarray(c.graph_embeddings)
        def _transform_condition_array(self, c):
            return c

    # Stub only the fitted numerical representation. This executes the actual
    # facade, including noncontiguous slot handling and validation, without
    # training another neural network for a topology-only fixture.
    generator = object.__new__(ConditionalNodeFieldGraphGenerator)
    generator.conditional_node_generator_model = FittedField()
    generator._require_fitted_for_generation = lambda: None
    graph = nx.Graph()
    slots = [0, 2, 4, 6]
    graph.add_nodes_from((slot, {"label": "C"}) for slot in slots)
    graph.add_edges_from([
        (0, 2, {"bond": 1}), (2, 4, {"bond": 2}), (4, 6, {"bond": 1}),
    ])
    wanted = graph.copy()
    wanted.edges[2, 4]["bond"] = 1
    wanted.edges[4, 6]["bond"] = 2

    def node_encode(graphs):
        return [
            np.array([[g.degree[u], sum(g.edges[u,v]["bond"] for v in g[u])] for u in g])
            for g in graphs
        ]

    def condition_encode(graphs):
        return GraphConditioningBatch(
            np.array([[g.edges[4, 6]["bond"] if g.has_edge(4, 6) else 0] for g in graphs]),
            np.array([len(g) for g in graphs]),
            np.array([g.number_of_edges() for g in graphs]),
        )

    generator.node_encode = node_encode
    generator.graph_encode = condition_encode
    mask = np.zeros((1, 7), dtype=bool)
    mask[0, slots] = True
    generated = GeneratedNodeBatch(
        node_embeddings_list=node_encode([wanted]), node_presence_mask=mask,
        edge_probability_matrices=[np.full((7, 7), 0.5)],
    )
    cond = condition_encode([wanted])
    # Preserve all topology, allowing only bond labels to move across existing edges.
    fixed = np.zeros((4, 4), dtype=bool)
    fixed[0, 1] = fixed[1, 0] = True
    refined, reports = generator.refine_proposal_graphs(
        [graph], generated, graph_conditioning=cond,
        allow_node_reassignment=False, edge_weight=0, fixed_pairs=fixed,
        graph_validity=lambda g: set(g) == set(slots),
        max_evaluations=150,
    )
    assert list(refined[0]) == slots
    assert reports[0].final_loss == 0
    assert refined[0].edges[4, 6]["bond"] == 2
    assert refined[0].edges[0, 2]["bond"] == 1
    from conditional_node_field_graph_generator.experiments.historical_binary_refinement import historical_binary_refinement
    with pytest.raises(ValueError, match="homogeneous"):
        historical_binary_refinement(generator, [graph], generated)
    with pytest.raises(TypeError, match="algorithm"):
        generator.refine_proposal_graphs([graph], generated, algorithm="legacy")


def test_standalone_objective_does_not_modify_input_or_flags():
    a = adjacency(nx.path_graph(4))[None]
    x = a.copy()
    objective = EmbeddingObjective(node_features(a)[0], node_features)
    item = objective.evaluate(a)[0]
    assert a.flags.writeable and np.array_equal(a, x)
    assert not item.original.adjacency.flags.writeable
    assert item.original.loss == 0


def test_custom_generator_attempt_limit_is_strict():
    a = adjacency(nx.path_graph(4))
    calls = []
    def repeated_duplicates(matrix, context):
        while True:
            calls.append(None)
            yield matrix
    r = GraphReencoder(
        FunctionalObjective(lambda b: np.ones(len(b))),
        moves=repeated_duplicates,
        config=SearchConfig(
            max_evaluations=10, neighbors_per_state=2, proposal_attempt_factor=3,
        ),
    ).search(a)
    assert len(calls) == r.stats.proposed == r.stats.duplicates == 6
    assert r.evaluated == 1 and r.stats.stop_reason == "no_new_valid_candidates"


@pytest.mark.parametrize("seed", range(5))
def test_random_typed_search_reports_exactly_reencodable_valid_best(seed):
    rng = np.random.default_rng(seed)
    n = 5 + seed
    a = adjacency(nx.path_graph(n))
    missing = np.argwhere(np.triu(a == 0, 1))
    for u, v in missing[rng.choice(len(missing), size=2, replace=False)]:
        a[u, v] = a[v, u] = 1
    for u, v in zip(*np.where(np.triu(a, 1))):
        a[u, v] = a[v, u] = rng.integers(1, 4)
    fixed = np.zeros_like(a, dtype=bool)
    fixed[0, 1] = fixed[1, 0] = True
    fixed[0, n - 1] = fixed[n - 1, 0] = True
    caps = a.sum(axis=1) + rng.integers(0, 3, size=n)
    target = typed_features(a[None])[0][rng.permutation(n)] + rng.normal(0, 0.2, (n, 2))
    condition = triangle_condition(a[None])[0] + 1
    edge_p = rng.uniform(0.05, 0.95, (n, n))
    degrees = rng.dirichlet(np.ones(n), size=n)
    groups = np.arange(n) % 2
    checks = []

    def valid(m):
        return bool((m.sum(axis=1) <= caps).all())

    constraints = GraphConstraints(a, validity=valid, fixed_pairs=fixed)

    def encode(matrices):
        checks.extend(m.copy() for m in matrices)
        assert all(constraints.rejection_reason(m) is None for m in matrices)
        return typed_features(matrices), triangle_condition(matrices)

    options = dict(
        edge_probabilities=edge_p, edge_weight=0.07,
        degree_probabilities=degrees, degree_weight=0.05,
        condition_target=condition, condition_weight=0.6,
        allow_node_reassignment=True, reassignment_groups=groups,
    )
    r = reencode_adjacency(
        a, target, encode, validity=valid, fixed_pairs=fixed,
        max_evaluations=80, batch_size=11, seed=seed,
        target_loss=None, **options,
    )
    assert constraints.rejection_reason(r.adjacency) is None
    assert r.final_loss <= r.initial_loss
    assert r.evaluated == len(checks) == len({m.tobytes() for m in checks}) <= 80
    exact_score = EmbeddingObjective(
        target, lambda b: (typed_features(b), triangle_condition(b)), **options,
    ).evaluate(r.adjacency[None])[0].original
    assert exact_score.loss == pytest.approx(r.final_loss, abs=1e-11)
    for component, value in r.final_components.items():
        assert exact_score.components[component] == pytest.approx(value, abs=1e-11)


def test_opt_in_edge_count_changes_can_recover_cycle():
    """Default search cannot add a missing cycle; opt-in can."""
    from conditional_node_field_graph_generator.reencoding import reencode_adjacency,GraphConstraints
    initial=np.zeros((4,4),dtype=int)
    for u,v in ((0,1),(1,2),(2,3)):initial[u,v]=initial[v,u]=1
    desired=initial.copy();desired[0,3]=desired[3,0]=1
    def encode(batch):
        node=np.zeros((len(batch),4,1))
        return node,np.asarray([np.triu(a,1).ravel() for a in batch],float)
    kwargs=dict(condition_target=np.triu(desired,1).ravel(),condition_weight=10.,
                preserve_edge_labels=False,edge_label_values=[1],max_evaluations=128,seed=17)
    fixed=reencode_adjacency(initial,np.zeros((4,1)),encode,**kwargs)
    flexible=reencode_adjacency(initial,np.zeros((4,1)),encode,preserve_edge_count=False,
                               edge_count_bounds=(3,4),**kwargs)
    assert np.count_nonzero(np.triu(fixed.adjacency,1))==3
    assert np.array_equal(flexible.adjacency,desired)
    assert flexible.final_loss < fixed.final_loss
    c=GraphConstraints(initial,preserve_edge_count=False,preserve_edge_labels=False,edge_count_bounds=(3,4))
    assert c.rejection_reason(desired) is None
    full=np.ones((4,4),dtype=int)-np.eye(4,dtype=int)
    assert c.rejection_reason(full)=="edge count"
