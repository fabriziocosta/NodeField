"""Learn structural support from positive graphs, without a condition or grammar."""

from collections import defaultdict
from itertools import islice
from operator import length_hint

import networkx as nx
import numpy as np

from nodefield.representation.structural_feasibility import StructuralFeasibilityEstimator
from nodefield.representation.abstract_structure_nodes import structural_operator
from nodefield.utils.graph_hashing import topology_hash


def unlabeled_graph(graph):
    """Preserve actual base-node identifiers and their insertion order."""
    result = nx.Graph()
    result.add_nodes_from((u, {"label": "-"}) for u in graph)
    result.add_edges_from((u, v, {"label": "-"}) for u, v in graph.edges())
    return result


def build_artificial_feasibility_estimator(*, decomposition=None, nbits=19, workers=1):
    """Apply the domain expert's unlabeled structural decomposition as support.

    The default is the same local, cyclic, and geodesic decomposition used
    by the structural node representation. Neither the four conditioning
    parameters nor the grammar checker is used to fit or score support.
    """
    from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist

    child = FeasibilityEstimatorFeatureCannotExist(
        decomposition_function=structural_operator() if decomposition is None else decomposition,
        nbits=nbits, parallel=workers > 1, backend="loky", n_jobs=workers)
    return StructuralFeasibilityEstimator(
        [child], estimator_names=["structural_fragments"],
        parallel=workers > 1, graph_transform=unlabeled_graph)


def fit_artificial_feasibility(examples, *, decomposition=None, workers=1,
                               batch_size=2048, verbose=0):
    """Fit exact observed hashed support, skipping redundant unlabeled shapes.

    For the default isomorphism-invariant decomposition on graphs of cycle
    rank at most one, repeated random labelings and permutations add no
    new support. Verify isomorphism after the hash shortlist; a hash
    collision never drops a distinct topology. Custom decompositions and
    multicyclic graphs are processed without that optimization.
    """
    from joblib import parallel_config
    from tqdm.auto import tqdm

    if workers < 1 or batch_size < 1:
        raise ValueError("Feasibility workers and batch size must be positive")
    estimator = build_artificial_feasibility_estimator(decomposition=decomposition, workers=workers)
    child = estimator.feasibility_estimators[0]
    representatives = defaultdict(list)
    forbidden = None
    count = fitted_count = 0
    stream = iter(examples)

    def unique(graphs):
        for graph in graphs:
            if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
                raise ValueError("Structural support requires simple undirected graphs")
            h = unlabeled_graph(graph)
            if decomposition is None and h.number_of_edges()-len(h)+nx.number_connected_components(h) <= 1:
                key = (len(h), h.number_of_edges(), topology_hash(h))
                bucket = representatives[key]
                if any(nx.is_isomorphic(h, old) for old in bucket):
                    continue
                bucket.append(h)
            yield h

    with parallel_config(backend="loky", inner_max_num_threads=1), tqdm(
            total=length_hint(stream) or None, desc="Fit structural feasibility",
            unit="graph", disable=not verbose) as progress:
        while batch := list(islice(stream, batch_size)):
            selected = list(unique(batch))
            if selected:
                estimator.fit(selected)
                current = child.cannot_exist_features_vec.copy()
                forbidden = current if forbidden is None else forbidden & current
                fitted_count += len(selected)
            count += len(batch)
            progress.update(len(batch))
            if verbose:
                progress.set_postfix(structures=fitted_count)
    if forbidden is None:
        raise ValueError("No training graphs for feasibility")
    child.cannot_exist_features_vec = forbidden
    child.seen_feature_labels = set(np.flatnonzero(~forbidden))
    child.n_jobs = 1
    child.backend = "threading"
    estimator.set_parallel(False)
    estimator.training_count = count
    estimator.fitted_structure_count = fitted_count
    if verbose:
        print(f"Fitted structural feasibility on {count:,} graphs ({fitted_count:,} distinct/processed structures)")
    return estimator
