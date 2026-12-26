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


def test_supervision_replay_uses_original_artificial_split():
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield_notebooks.reconstruction_supervision import saved_split
    import networkx as nx
    corpus = artificial_corpus("grid", train_per_class=2, validation_per_class=1,
                               heldout_per_class=1, seed=211)
    for name, actual in (("train", list(corpus.train())[:5]),
                         ("validation", list(corpus.validation())[:5])):
        replay = saved_split({"dataset":corpus.provenance}, split=name, limit=5)
        assert len(replay) == len(actual)
        assert all(nx.utils.graphs_equal(a,b) for a,b in zip(replay,actual))
