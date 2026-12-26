"""Configurable, domain-independent positive structural support estimation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from operator import length_hint

import networkx as nx
import numpy as np

from nodefield.representation.structural_feasibility import StructuralFeasibilityEstimator
from nodefield.utils.graph_hashing import topology_hash


@dataclass(frozen=True)
class FeasibilityDecomposition:
    name: str
    operator: object
    nbits: int = 19


def unlabeled_graph(graph):
    """Keep original node identifiers and insertion order, but ignore labels."""
    result = nx.Graph()
    result.add_nodes_from((u, {"label": "-"}) for u in graph)
    result.add_edges_from((u, v, {"label": "-"}) for u, v in graph.edges())
    return result


def fit_graph_support(graphs, decompositions, *, graph_transform=None,
                      workers=1, batch_size=2048, verbose=0,
                      deduplicate_unlabeled=False, total=None):
    """Merge positive support over bounded batches using caller-supplied operators.

    The decomposition does not see conditions or any independent validity oracle.
    Optional isomorphism caching is limited to unlabeled acyclic/unicyclic
    graphs, as some cycle-basis decompositions depend on node order otherwise.
    """
    from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist
    from joblib import parallel_config
    from tqdm.auto import tqdm

    specs = tuple(decompositions)
    if not specs or len({s.name for s in specs}) != len(specs):
        raise ValueError("Supply nonempty uniquely named feasibility decompositions")
    if workers < 1 or batch_size < 1:
        raise ValueError("Feasibility workers and batch size must be positive")
    if deduplicate_unlabeled and graph_transform is not unlabeled_graph:
        raise ValueError("Unlabeled support caching requires the unlabeled graph transform")
    children = [
        FeasibilityEstimatorFeatureCannotExist(
            decomposition_function=spec.operator, nbits=spec.nbits,
            parallel=workers > 1, backend="loky", n_jobs=workers)
        for spec in specs
    ]
    # Fit on already transformed graphs, then install the identical transform
    # for prediction. This prevents double transformation during accumulation.
    estimator = StructuralFeasibilityEstimator(children, parallel=workers > 1,
                                               estimator_names=[spec.name for spec in specs])
    index = defaultdict(list)
    stream = iter(graphs)
    forbidden = None
    count = fitted_count = 0
    with parallel_config(backend="loky", inner_max_num_threads=1), tqdm(
            total=total if total is not None else length_hint(stream) or None,
            desc="Fit structural feasibility", unit="graph", disable=not verbose) as progress:
        while batch := list(islice(stream, batch_size)):
            selected = []
            for graph in batch:
                graph = graph if graph_transform is None else graph_transform(graph)
                if deduplicate_unlabeled and graph.number_of_edges()-len(graph)+nx.number_connected_components(graph) <= 1:
                    key = (len(graph), graph.number_of_edges(), topology_hash(graph))
                    bucket = index[key]
                    if any(nx.is_isomorphic(graph, old) for old in bucket):
                        continue
                    bucket.append(graph)
                selected.append(graph)
            if selected:
                estimator.fit(selected)
                current = [c.cannot_exist_features_vec.copy() for c in estimator.feasibility_estimators]
                forbidden = current if forbidden is None else [a & b for a, b in zip(forbidden, current)]
                fitted_count += len(selected)
            count += len(batch)
            progress.update(len(batch))
            if verbose:
                progress.set_postfix(structures=fitted_count)
    if forbidden is None:
        raise ValueError("No training graphs for feasibility")
    for child, support in zip(estimator.feasibility_estimators, forbidden):
        child.cannot_exist_features_vec = support
        child.seen_feature_labels = set(np.flatnonzero(~support))
        child.n_jobs = 1
        child.backend = "threading"
    estimator.graph_transform = graph_transform
    estimator.set_parallel(False)
    estimator.training_count = count
    estimator.fitted_structure_count = fitted_count
    return estimator


def three_edge_paths(graph):
    """Enumerate every unoriented simple three-edge path by its middle edge."""
    return [[(a, b), (b, c), (c, d)]
            for b, c in graph.edges()
            for a in graph.neighbors(b) if a != c
            for d in graph.neighbors(c) if d != b and d != a]


def labeled_three_edge_paths(abstract_graph):
    """Materialize edge-induced paths, preserving node and edge labels."""
    from abstractgraph.operators import apply_local_edge_decomposition
    return apply_local_edge_decomposition(
        abstract_graph, three_edge_paths, source_operator=labeled_three_edge_paths,
        params={"number_of_edges": 3}, skip_empty=True)


