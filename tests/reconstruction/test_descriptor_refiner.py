import networkx as nx
import numpy as np
from nodefield.pipeline import GraphCandidate
from nodefield.reconstruction.pipeline_feedback import DescriptorRefiner


def test_descriptor_refiner_improves_actual_graph_without_target_graph():
    def describe(graphs):
        return np.array([[len(g),sum(d==1 for _,d in g.degree()),
                          sum(d==3 for _,d in g.degree())] for g in graphs],dtype=float)
    start=nx.path_graph(4)
    # The desired numeric vector describes a star but no target graph is supplied.
    q=np.array([4.,3.,1.])
    r=DescriptorRefiner(describe,validity=nx.is_connected,max_evaluations=32,seed=4)(
        q,GraphCandidate(start,None))
    assert len(r.graph)==4 and r.graph.number_of_edges()==3 and nx.is_connected(r.graph)
    assert r.diagnostics["descriptor_refinement_final"]<=r.diagnostics["descriptor_refinement_initial"]
    assert r.diagnostics["descriptor_refinement_evaluations"]<=32
    np.testing.assert_allclose(describe([r.graph])[0],q)
