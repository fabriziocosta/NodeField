"""Public optimization contract independent of datasets and trained artifacts."""

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from nodefield import NodeField, OptimizationSettings
from nodefield.optimization.spaces import LabelledGraphSpace
from nodefield.optimization.surrogate import OracleSurrogate
from nodefield.optimization.types import GraphDescription
from nodefield.pipeline import PipelineSettings


def graph(n=4, cycle=False):
    g = nx.cycle_graph(n) if cycle else nx.path_graph(n)
    nx.set_node_attributes(g, 0, "label")
    nx.set_edge_attributes(g, 0, "label")
    return g


def model(capacity=8):
    # Exercise the actual entry point, with an inexpensive test graph decoder.
    m = object.__new__(NodeField)
    m.backbone = SimpleNamespace(capacity=capacity)
    m.settings = PipelineSettings()
    m.domain_adapter = None
    return m


class GlobalSpace(LabelledGraphSpace):
    supports_global = True

    def describe(self, graphs):
        return GraphDescription(
            self.structural_features(graphs),
            np.array([[len(g), g.number_of_edges()] for g in graphs]),
        )

    def repair_condition(self, q):
        n = int(np.clip(np.rint(q[0]), self.min_nodes, self.max_nodes))
        return np.array([n, int(np.clip(np.rint(q[1]), n - 1, n * (n - 1) // 2))], float)


def fake_global(m):
    calls = []

    def generate(q, **kwargs):
        assert kwargs["max_attempts_per_condition"] == 1
        assert kwargs["proposal_draws"] == 1
        calls.extend(q)
        return SimpleNamespace(
            attempts=np.ones(len(q), int),
            candidates=tuple(
                SimpleNamespace(graph=graph(int(row[0]), row[1] >= row[0])) for row in q
            ),
        )

    m.generate_population_samples = generate
    return calls


def distinct(graphs):
    for i, g in enumerate(graphs):
        assert not any(
            nx.is_isomorphic(
                g,
                h,
                node_match=lambda a, b: a["label"] == b["label"],
                edge_match=lambda a, b: a["label"] == b["label"],
            )
            for h in graphs[:i]
        )


def test_scalar_oracle_budget_seed_dedup_and_result():
    m = model()
    original = graph()
    duplicate = nx.relabel_nodes(original, lambda x: x + 20)
    other = graph(5, True)
    calls = []

    def oracle(g):
        calls.append(g.copy())
        g.clear()  # mutation cannot corrupt the stored candidate
        return len(calls[-1])

    r = m.optimize(
        [original, duplicate, other],
        oracle,
        budget=19,
        batch_size=5,
        settings=OptimizationSettings(strategy="local"),
        seed=3,
    )
    assert r.oracle_calls == len(calls) == 19
    assert r.statistics["seed_calls"] == 2
    assert r.statistics["seed_rejections"] == 1
    assert r.attempts <= r.max_attempts
    assert len(r.observations) == len(calls)
    assert r.best_score == max(map(len, calls))
    assert r.best_graph.number_of_nodes() == r.best_score
    assert r.best_new is not None
    assert len(original) == 4
    distinct(calls)
    assert [p.query for p in r.observations] == list(range(1, 20))
    assert all(a.best_score <= b.best_score for a, b in zip(r.history, r.history[1:]))


def test_batched_minimization_and_strict_caps_and_filter():
    m = model()
    batches = []

    def oracle(gs):
        batches.append(len(gs))
        assert all(len(g) % 2 == 0 and nx.is_connected(g) for g in gs)
        return [-g.number_of_edges() for g in gs]

    def gate(gs):
        return np.array([len(g) % 2 == 0 for g in gs], bool)

    r = m.optimize(
        [graph(4), graph(6)],
        oracle,
        budget=17,
        batch_size=4,
        batch_oracle=True,
        maximize=False,
        max_attempts=100,
        candidate_filter=gate,
        settings=OptimizationSettings(strategy="local"),
    )
    assert sum(batches) == r.oracle_calls <= 17
    assert all(s <= 4 for s in batches)
    assert r.attempts <= 100 and r.rejected_infeasible > 0
    assert r.best_score == min(p.score for p in r.observations)
    distinct([p.graph for p in r.observations])


def test_precomputed_scores_target_and_zero_budget():
    m = model()

    def forbidden(g):
        raise AssertionError("No oracle calls allowed")

    r = m.optimize(graph(), forbidden, budget=0, seed_scores=[10.0])
    assert r.best_score == 10 and r.oracle_calls == 0 and r.attempts == 0
    assert r.descriptor_encodings == 0
    assert r.best_new_graph is None and r.stop_reason == "budget"
    r = m.optimize(graph(), forbidden, budget=7, seed_scores=[10.0], target_score=9.0)
    assert r.stop_reason == "target_score" and r.oracle_calls == 0


def test_patience_is_new_oracle_calls_and_checked_per_batch():
    m = model()
    r = m.optimize(
        graph(),
        lambda g: -1.0,
        budget=200,
        seed_scores=[-1.0],
        batch_size=4,
        patience=5,
        settings=OptimizationSettings(strategy="local"),
    )
    assert r.stop_reason == "patience"
    assert 5 <= r.oracle_calls <= 8
    assert r.best_score == -1


def test_attempt_cap_even_when_no_candidate_is_feasible():
    m = model()
    r = m.optimize(
        graph(),
        lambda g: 1.0,
        budget=100,
        max_attempts=13,
        candidate_filter=lambda gs: np.array([nx.is_isomorphic(g, graph()) for g in gs], bool),
        settings=OptimizationSettings(strategy="local"),
    )
    assert r.oracle_calls == 1 and r.attempts == 13 and r.stop_reason == "attempt_budget"


def test_exhausted_no_moves():
    m = model(2)
    r = m.optimize(
        graph(2),
        lambda g: 0.0,
        budget=100,
        settings=OptimizationSettings(strategy="local", variable_nodes=False, variable_edges=False),
    )
    assert r.stop_reason == "exhausted" and r.oracle_calls == 1 and r.attempts == 0


def test_public_global_uses_valid_conditions_actual_graphs_and_shared_cache():
    m = model()
    cfg = OptimizationSettings(strategy="global", screen_factor=2)
    seeds = [graph(3), graph(6, True)]
    space = GlobalSpace(m, seeds, cfg)
    proposals = fake_global(m)
    r = m.optimize(seeds, lambda g: len(g), budget=13, batch_size=4, settings=cfg, space=space)
    assert proposals and r.attempts <= r.max_attempts
    assert r.statistics["global_calls"] > 0
    assert r.statistics["local_calls"] == 0
    assert all(p.source in ("seed", "global") for p in r.observations)
    distinct([p.graph for p in r.observations])


def test_adaptive_calls_both_sources():
    m = model()
    cfg = OptimizationSettings(global_interval=1, global_fraction=0.5)
    seeds = [graph(3), graph(6, True)]
    space = GlobalSpace(m, seeds, cfg)
    fake_global(m)
    r = m.optimize(seeds, lambda g: len(g), budget=30, batch_size=6, settings=cfg, space=space)
    assert r.statistics["global_calls"] > 0 and r.statistics["local_calls"] > 0
    assert r.oracle_calls <= 30
    distinct([p.graph for p in r.observations])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"budget": -1},
        {"budget": True},
        {"budget": 0},
        {"budget": 1, "batch_size": 0},
        {"budget": 2, "seed_scores": [1, 2]},
        {"budget": 2, "target_score": float("nan")},
        {"budget": 2, "patience": 0},
        {"budget": 2, "max_attempts": -1},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises((ValueError, TypeError)):
        model().optimize(graph(), lambda g: 0.0, **kwargs)


def test_reject_nonfinite_and_malformed_oracles():
    with pytest.raises(ValueError, match="finite scalar"):
        model().optimize(graph(), lambda g: float("nan"), budget=4)
    with pytest.raises(ValueError, match="finite scalar"):
        model().optimize(graph(), lambda gs: 0.0, budget=4, batch_oracle=True)


def test_conflicting_duplicate_seed_scores_are_errors():
    with pytest.raises(ValueError, match="conflicting"):
        model().optimize([graph(), graph()], lambda g: 1.0, budget=2, seed_scores=[1.0, 2.0])


def test_isomorphism_bucket_collision_is_not_duplicate(monkeypatch):
    from nodefield.optimization.spaces import IsomorphicIndex

    monkeypatch.setattr(nx, "weisfeiler_lehman_graph_hash", lambda *a, **kw: "collision")
    a = graph(4)
    b = nx.star_graph(3)
    nx.set_node_attributes(b, 0, "label")
    nx.set_edge_attributes(b, 0, "label")
    index = IsomorphicIndex()
    assert index.key(a) != index.key(b)
    assert index.key(nx.relabel_nodes(a, lambda v: v + 10)) == index.key(a)


def test_surrogate_generic_scores_and_constant_values():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 4))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = 123 + 5 * x[:, 0] - 3 * x[:, 1] + x[:, 2] ** 2
    ranker = OracleSurrogate(max_rows=100, ridge=1e-5, nonlinear_weight=0.3).fit(x, y)
    np.testing.assert_allclose(ranker.predict(x), y, atol=0.025)
    np.testing.assert_allclose(ranker.fit(x, np.ones(100) * 42).predict(x), 42.0)


def test_filter_only_generated_if_real_seed_scores_are_already_available():
    m = model()
    g = graph(3)
    r = m.optimize(
        g,
        lambda h: len(h),
        budget=10,
        seed_scores=[3],
        settings=OptimizationSettings(strategy="local", filter_seeds=False),
        candidate_filter=lambda gs: np.array([len(h) % 2 == 0 for h in gs], bool),
    )
    assert r.statistics["supplied_scores"] == 1
    assert all(len(o.graph) % 2 == 0 for o in r.observations if o.source != "seed")
    assert r.local_attempts + r.global_attempts == r.attempts


def test_soft_time_limit_is_observed_between_batches():
    import time

    def oracle(g):
        time.sleep(0.01)
        return 1.0

    r = model().optimize(graph(), oracle, budget=20, time_limit=0.001)
    assert r.stop_reason == "time_limit" and r.oracle_calls == 1
    assert r.oracle_seconds >= 0.01


def test_cosine_surrogate_recovers_observed_linear_direction():
    from nodefield.optimization.surrogate import CosineOracleSurrogate

    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    target = rng.normal(size=8)
    target /= np.linalg.norm(target)
    distance = 1 - x @ target
    estimator = CosineOracleSurrogate(x[:5].mean(0), ridge=1e-6).fit(x, distance)
    np.testing.assert_allclose(estimator.predict(x), distance, atol=2e-6)
    similarity = CosineOracleSurrogate(x[:5].mean(0), ridge=1e-6, distance=False).fit(
        x, distance - 1
    )
    np.testing.assert_allclose(similarity.predict(x), distance - 1, atol=2e-6)


def test_screening_controller_backs_off_when_predictions_are_bad():
    from nodefield.optimization.screening import ScreeningController

    cfg = OptimizationSettings(screen_factor=3)
    controller = ScreeningController(cfg)
    pred = np.arange(6.0)
    actual = -pred
    assert controller.factor(1, []) == 3
    assert controller.observe(1, pred, actual) < 0
    assert controller.observe(2, pred, actual) < 0
    assert controller.factor(3, []) == 1
    assert controller.factor(5, []) == 1
    assert controller.factor(6, []) == 3


def test_cosine_requires_correct_objective_direction():
    with pytest.raises(ValueError, match="cosine_distance"):
        model().optimize(
            graph(),
            lambda g: 0.0,
            budget=3,
            settings=OptimizationSettings(surrogate="cosine_distance"),
        )


def test_unscreened_local_does_not_encode_graphs():
    m = model()
    cfg = OptimizationSettings(strategy="local", screen_factor=1)
    seeds = [graph()]
    space = LabelledGraphSpace(m, seeds, cfg)

    def forbidden(gs):
        raise AssertionError("Local search need not encode graphs when screening is disabled")

    space.describe = forbidden
    r = m.optimize(seeds, lambda g: len(g), budget=12, settings=cfg, space=space)
    assert r.descriptor_encodings == 0
    assert r.oracle_calls == 12


def test_large_neighborhood_index_stream_unique_and_small_order_unchanged():
    from itertools import combinations
    from nodefield.reconstruction.neighborhood import _random_indices, _pair_at

    a = np.random.default_rng(7)
    b = np.random.default_rng(7)
    assert list(_random_indices(32, a)) == b.permutation(32).tolist()
    stream = list(_random_indices(1001, np.random.default_rng(2), dense_limit=10))
    assert len(set(stream)) == 1001 and min(stream) == 0 and max(stream) == 1000
    expected = list(combinations(range(23), 2))
    assert [_pair_at(i, 23) for i in range(len(expected))] == expected


def test_optimize_accepts_existing_generation_candidates():
    from nodefield.pipeline import GraphCandidate

    candidate = GraphCandidate(graph(), None)
    r = model().optimize(
        candidate, lambda g: len(g), budget=5, settings=OptimizationSettings(strategy="local")
    )
    assert r.oracle_calls == 5 and r.best_score >= 4
