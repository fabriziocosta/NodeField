import numpy as np
from nodefield import LearnedRequestPlanner


def test_learned_request_planner_has_no_assumed_condition_coordinates():
    q=np.asarray([[i*j,i+2*j,i-j] for i in range(1,5) for j in range(1,5)],np.float32)
    n=(q[:,1]+q[:,2]+6).astype(int)
    # E=N for a connected unicyclic graph class.
    planner=LearnedRequestPlanner(32).fit(q,n,n)
    plan=planner(q)
    np.testing.assert_array_equal(plan.node_counts,n)
    np.testing.assert_array_equal(plan.edge_counts,n)
    assert plan.inventory is None and plan.additive_goal is None
    np.testing.assert_array_equal(plan.reverse_target,q)
    actual=planner.training_plan(q[:2],n[:2]+1,n[:2])
    np.testing.assert_array_equal(actual.node_counts,n[:2]+1)


def test_opaque_artificial_optimization_preserves_continuous_condition_shape():
    from types import SimpleNamespace
    import networkx as nx
    from nodefield import OptimizationSettings
    from nodefield.domains.artificial.optimization import ArtificialOptimizationSpace
    q=np.array([[.1,.2,.3],[.5,.4,.6],[.7,.8,.9]],np.float32)
    planner=LearnedRequestPlanner(10).fit(q,[4,4,4],[3,3,3])
    adapter=SimpleNamespace(condition_getter=lambda g:g.graph["q"],
        condition_dim=3,q_scale=np.ones(3),condition_lower=q.min(0),condition_upper=q.max(0),
        n_labels=9,n_edge_types=3)
    model=SimpleNamespace(domain_adapter=adapter,context=SimpleNamespace(mode="linear"),
                          backbone=SimpleNamespace(capacity=10),planner=planner)
    g=nx.path_graph(4)
    space=ArtificialOptimizationSpace(model,[g],OptimizationSettings())
    request=np.array([.35,.45,.55])
    np.testing.assert_allclose(space.repair_condition(request),request)
    assert space.lower.shape==space.upper.shape==(3,)
