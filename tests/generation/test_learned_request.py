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
