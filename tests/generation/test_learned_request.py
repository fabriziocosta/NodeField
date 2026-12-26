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




def test_optional_node_and_edge_category_counts_are_learned_and_projected():
    q=np.asarray([[i,j] for i in range(2,6) for j in range(1,5)],np.float32)
    n=(q[:,0]+q[:,1]+2).astype(int)
    e=n+1
    node_types=np.column_stack((q[:,0],n-q[:,0])).astype(int)
    edge_types=np.column_stack((np.ones(len(q)),q[:,1],e-1-q[:,1])).astype(int)
    planner=LearnedRequestPlanner(20).fit(q,n,e,node_types,edge_types)
    plan=planner(q)
    np.testing.assert_array_equal(plan.node_counts,n)
    np.testing.assert_array_equal(plan.edge_counts,e)
    np.testing.assert_array_equal(plan.inventory,node_types)
    np.testing.assert_array_equal(plan.edge_inventory,edge_types)
    # Training uses actual graph sizes with projected predicted inventories.
    p=planner.training_plan(q[:2],n[:2]+1,e[:2]+1)
    np.testing.assert_array_equal(p.inventory.sum(1),n[:2]+1)
    np.testing.assert_array_equal(p.edge_inventory.sum(1),e[:2]+1)


def test_inventory_stability_is_inferred_without_category_semantics():
    q=np.repeat(np.array([[.5,1.2],[1.1,-3.]],np.float32),3,axis=0)
    n=np.array([4]*3+[6]*3)
    e=n.copy()
    nodes=np.array([[1,3],[2,2],[3,1],[1,5],[2,4],[3,3]])
    edges=np.column_stack((e-1,np.ones(len(e),int)))
    planner=LearnedRequestPlanner(10).fit(q,n,e,nodes,edges)
    assert not planner.stable_node_inventory
    assert planner.stable_edge_inventory
