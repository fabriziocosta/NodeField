import numpy as np
from types import SimpleNamespace

from nodefield.contracts import RequestPlan
from nodefield.training.prepare import EncodedGraph
from nodefield_notebooks.error_sources import match_nodes, true_plan, f1_edges


def test_embedding_alignment_is_permutation_invariant():
    true = np.array([[1., 2.], [3., 4.], [5., 6.]])
    perm = np.array([2, 0, 1])
    assigned, error = match_nodes(true, true[perm])
    np.testing.assert_array_equal(true[perm][assigned], true)
    assert error == 0
    assert match_nodes(true, true[:2])[0] is None


def test_inventory_intervention_replaces_only_available_histograms():
    adjacency = np.array([[0,1,0],[1,0,2],[0,2,0]])
    rec = EncodedGraph(np.array([1.]), np.zeros((3,2)), np.array([0,1,1]), adjacency)
    planned = RequestPlan(np.array([3]),np.array([2]),np.array([[3,0]]),reverse_target=np.array([[1.]]))
    planner = SimpleNamespace(training_plan=lambda q,n,e: RequestPlan(n,e,reverse_target=q))
    model = SimpleNamespace(planner=planner, head=SimpleNamespace(n_labels=2,n_edge_types=2))
    result = true_plan(model, [rec], planned)
    np.testing.assert_array_equal(result.inventory, [[1,2]])
    assert result.edge_inventory is None
    assert f1_edges(adjacency, adjacency) == 1.
