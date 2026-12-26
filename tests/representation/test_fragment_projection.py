"""Exact sparse reference comparisons for the fused violation projection."""
import networkx as nx
import numpy as np
import pytest

from nodefield.representation.structural_feasibility import _project_fragment_violations


@pytest.mark.parametrize("attribute_width", [1, 3])
@pytest.mark.parametrize("signed", [False, True])
def test_fused_projection_matches_every_sparse_feature_row(attribute_width, signed):
    from abstractgraph.graphs import AbstractGraph
    from abstractgraph.operators import add, neighborhood, cycle, edge
    from abstractgraph.vectorize import graph_hash_label_function_factory, vectorize

    g = nx.Graph()
    g.add_nodes_from((u, {"label": str(u % 2)}) for u in (8, 1, 4, 2, 9))
    g.add_edges_from((u,v,{"label":"b"}) for u,v in ((8,1),(1,4),(4,8),(4,2),(2,9)))
    nbits = 4  # intentionally collide hashed buckets, including bias and degree.
    label = graph_hash_label_function_factory(nbits=nbits)
    ag = AbstractGraph(graph=g, label_function=label)
    ag.create_default_interpretation_node()
    ag = add(neighborhood(radius=1), neighborhood(radius=2), cycle(), edge(), dedup=False)(ag)
    ag.attribute_function = lambda sub: np.arange(1, attribute_width+1, dtype=float) * (len(sub)-3 if signed else len(sub))
    features = vectorize(ag, nbits=nbits, return_dense=False, label_function=label)
    rng = np.random.default_rng(11)
    for mask in [np.ones(features.shape[1], bool), np.zeros(features.shape[1], bool),
                 *(rng.random(features.shape[1]) < .4 for _ in range(10))]:
        actual, row_mapping = _project_fragment_violations(ag, mask, label)
        np.testing.assert_array_equal(actual, features @ mask)
        assert row_mapping == {u:i for i,u in enumerate(g)}
        assert _project_fragment_violations(ag, mask, label, graph_presence=True) == bool(
            np.any(np.asarray(features.sum(axis=0)).ravel()[mask] != 0))
