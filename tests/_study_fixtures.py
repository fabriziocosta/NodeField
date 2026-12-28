"""Shared constructors for tests of the active, domain-neutral study."""
from nodefield import GraphAdapter, MetadataCondition, NSPPKCondition, FeasibilityDecomposition
from nodefield.domains.artificial.study import artificial_condition, artificial_measurements
from nodefield.domains.molecular.study import molecular_graph, molecular_measurements
from nodefield.representation.graph_support import fit_graph_support, labeled_three_edge_paths, unlabeled_graph
from nodefield.representation.abstract_structure_nodes import structural_operator


def artificial_study(node_transformer=None, condition_getter=artificial_condition, **kwargs):
    options=dict(condition_provider=MetadataCondition(condition_getter),
                 node_labels=range(9), edge_labels=range(3),
                 node_representation="abstract" if node_transformer is not None else "nsppk",
                 node_transformer=node_transformer, evaluator=artificial_measurements,
                 feasibility_unlabeled=True, feasibility_cache_unlabeled=True,
                 feasibility_decompositions=[FeasibilityDecomposition("structural",structural_operator(),min_support=1)])
    return GraphAdapter(**(options|kwargs))


def molecular_decompositions(only_path=False):
    from abstractgraph.operators import neighborhood,cycle,compose,connected_component,unlabel,merge,filter_by_edge_label,edge,combination
    entries=[FeasibilityDecomposition("valence",neighborhood(radius=1),min_support=1),
             FeasibilityDecomposition("cycle",cycle(),min_support=1),
             FeasibilityDecomposition("aromatic",compose(connected_component(),unlabel(),merge(use_edges=True),filter_by_edge_label(must_have_one_of=["aromatic"]),edge()),min_support=1),
             FeasibilityDecomposition("structure",compose(neighborhood(radius=2),unlabel()),min_support=1),
             FeasibilityDecomposition("cycle_composition",compose(combination(number_of_elements=(2,3),distance=0),cycle(),unlabel()),min_support=1),
             FeasibilityDecomposition("path3",labeled_three_edge_paths,min_support=1)]
    return entries[-1:] if only_path else entries


def molecular_study(node_transformer=None, **kwargs):
    from nodefield.domains.molecular.features import ELEMENTS, BONDS
    from nodefield.domains.molecular.representation import exact_graph_counts
    options=dict(to_graph=molecular_graph,condition_provider=NSPPKCondition(),
                 node_labels=ELEMENTS,edge_labels=tuple(BONDS.values()),
                 node_representation="abstract" if node_transformer is not None else "nsppk",
                 node_transformer=node_transformer, evaluator=molecular_measurements,
                 supplied_counts=exact_graph_counts,node_inventory="enforce",
                 edge_inventory="learn",feasibility_decompositions=molecular_decompositions())
    return GraphAdapter(**(options|kwargs))


def fit_artificial_support(graphs, **kwargs):
    return fit_graph_support(graphs,[FeasibilityDecomposition("structural",structural_operator(),min_support=1)],
        graph_transform=unlabeled_graph,deduplicate_unlabeled=True,**kwargs)


def fit_molecular_support(cases, only_path=False, **kwargs):
    return fit_graph_support((molecular_graph(case) for case in cases),molecular_decompositions(only_path),**kwargs)
