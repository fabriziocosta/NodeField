"""Direct scalar forbidden-count reduction is the same as full sparse vectors."""
import numpy as np
import pytest
from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import forbidden_count_direct, molecular_violations
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case

@pytest.mark.parametrize("nbits", [4, 10])
def test_direct_forbidden_counts_match_matrix_including_reserved_columns(nbits):
    feasibility = pytest.importorskip("abstractgraph_ml.feasibility")
    graph_ops = pytest.importorskip("abstractgraph")
    from abstractgraph import neighborhood, cycle
    from conditional_node_field_graph_generator.extensions.demo.pipeline import FeasibilityEstimator

    graphs = [typed_graph(c.atoms, c.adjacency) for c in map(parse_case, [
        "CC1CCCCC1", "CCOC(=O)C", "CC(C)C(=O)N", "CCc1ccccc1", "CCCCCC",
    ])]
    ests = []
    for decomposition in [neighborhood(radius=1), cycle()]:
        est = feasibility.FeasibilityEstimatorFeatureCannotExist(
            decomposition_function=decomposition, nbits=nbits, parallel=False, n_jobs=1)
        # Deliberately forbid reserved columns zero/one as well as arbitrary
        # interpretation buckets to test exact overwrite semantics.
        est.cannot_exist_features_vec = np.random.default_rng(521).random(2**nbits) < .6
        est.cannot_exist_features_vec[:2] = True
        wanted = est.number_of_violations(graphs)
        np.testing.assert_array_equal([forbidden_count_direct(g, est) for g in graphs], wanted)
        ests.append(est)
    stack = FeasibilityEstimator(ests, parallel=False)
    np.testing.assert_array_equal(molecular_violations(stack, graphs), stack.number_of_violations(graphs))
    stack.active_mask[:] = [True, False]
    np.testing.assert_array_equal(molecular_violations(stack, graphs), stack.number_of_violations(graphs))


def test_specialized_demo_operators_match_full_sparse_counts_on_nontrivial_graphs():
    import networkx as nx
    from abstractgraph import operators as op
    from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist
    from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import forbidden_count_specialized, _induced_fast_label
    from abstractgraph.hashing import hash_graph
    graphs=[typed_graph(c.atoms,c.adjacency) for c in map(parse_case,[
        "CCOC(=O)C","CCCCCC","c1ccc2ccccc2c1","C1CCC2CCCCC2C1","C1CCC2(CC1)CCCC2","C1CC2CCC1C2"
    ])]
    # Non-chemical graph topologies exercise intersecting cycle triangles,
    # duplicate neighborhoods, disconnected components and dedup ordering.
    for k in range(9):
        g=nx.gnp_random_graph(8+k,.25,seed=914+k)
        nx.set_node_attributes(g,{u:["C","N","O"][u%3] for u in g},"label")
        nx.set_edge_attributes(g,{e:["single","double"][(e[0]+e[1])%2] for e in g.edges()},"label")
        graphs.append(g)
    for g in graphs:
        nodes=set(list(g)[::2])
        assert _induced_fast_label(g,nodes,12)==hash_graph(g.subgraph(nodes).copy(),nbits=12)
    operators=[
        op.neighborhood(radius=1),
        op.cycle(),
        op.compose(op.neighborhood(radius=2),op.unlabel()),
        op.compose(op.combination(number_of_elements=(2,3),distance=0),op.cycle(),op.unlabel()),
        op.compose(op.connected_component(),op.unlabel(),op.merge(use_edges=True),
                   op.filter_by_edge_label(must_have_one_of=["aromatic"]),op.edge()),
    ]
    for operator in operators:
        est=FeasibilityEstimatorFeatureCannotExist(decomposition_function=operator,nbits=12,parallel=False,n_jobs=1)
        est.cannot_exist_features_vec=np.random.default_rng(29).random(2**12)<.8
        est.cannot_exist_features_vec[:2]=True
        expected=est.number_of_violations(graphs)
        direct=[forbidden_count_direct(g,est) for g in graphs]
        specialized=[forbidden_count_specialized(g,est) for g in graphs]
        np.testing.assert_array_equal(direct,expected)
        np.testing.assert_array_equal(specialized,expected)


def test_specialized_feasibility_refuses_non_unit_attributes_and_aromatic_shortcut():
    from abstractgraph import operators as op
    from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist
    from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import forbidden_count_specialized
    c=parse_case("Cc1ccccc1");g=typed_graph(c.atoms,c.adjacency)
    est=FeasibilityEstimatorFeatureCannotExist(decomposition_function=op.neighborhood(radius=1),nbits=8)
    est.cannot_exist_features_vec=np.ones(2**8,bool)
    g.nodes[0]["attribute"]=.7
    assert forbidden_count_specialized(g,est) is None
    del g.nodes[0]["attribute"]
    est.decomposition_function=op.compose(op.connected_component(),op.unlabel(),op.merge(use_edges=True),
        op.filter_by_edge_label(must_have_one_of=["aromatic"]),op.edge())
    g.edges[list(g.edges())[0]]["label"]="aromatic"
    assert forbidden_count_specialized(g,est) is None
