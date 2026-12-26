"""Fit the existing Boolean molecule feasibility stack on positive examples."""

from itertools import islice
from operator import length_hint
from pathlib import Path
import json
import os
import uuid

import numpy as np


from nodefield.representation.structural_feasibility import StructuralFeasibilityEstimator


PATH_LEVEL = "path3"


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


class MolecularFeasibilityEstimator(StructuralFeasibilityEstimator):
    """Molecular specialization; preserved class identity for saved estimators."""


def build_molecular_feasibility_estimator(
    *, unlabeled_radius=2, valence_radius=1, unlabeled_nbits=19,
    valence_nbits=19, cycle_nbits=19, path_nbits=19, parallel=True, backend="loky", n_jobs=None,
    include_path=True,
):
    """Build molecular structural support, including labeled three-edge paths."""

    from abstractgraph.operators import (
        neighborhood, cycle, compose, connected_component, unlabel, merge,
        filter_by_edge_label, edge, combination,
    )
    from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist

    def estimator(operator, nbits):
        return FeasibilityEstimatorFeatureCannotExist(
            decomposition_function=operator, nbits=nbits,
            parallel=parallel, backend=backend, n_jobs=n_jobs,
        )

    children = [
            estimator(neighborhood(radius=valence_radius), valence_nbits),
            estimator(cycle(), cycle_nbits),
            estimator(compose(connected_component(), unlabel(), merge(use_edges=True),
                              filter_by_edge_label(must_have_one_of=['aromatic']), edge()), cycle_nbits),
            estimator(compose(neighborhood(radius=unlabeled_radius), unlabel()), unlabeled_nbits),
            estimator(compose(combination(number_of_elements=(2,3), distance=0), cycle(), unlabel()),
                      cycle_nbits),
        ]
    names = ["valence", "cycle", "aromatic", "structure", "cycle_composition"]
    if include_path:
        children.append(estimator(labeled_three_edge_paths, path_nbits))
        names.append(PATH_LEVEL)
    return MolecularFeasibilityEstimator(children, estimator_names=names, parallel=parallel)


def fit_molecular_feasibility(examples, *, workers=1, batch_size=2048, verbose=0,
                              only_path=False):
    """Learn the union of all observed fragment features, in bounded batches.

    Each child estimator forbids buckets absent from training. Intersecting
    its forbidden masks from disjoint batches is exactly a full-data fit.
    Only training cases are supplied; no generated negatives are needed.
    """
    from joblib import parallel_config
    from tqdm.auto import tqdm
    from .features import typed_graph

    if workers < 1 or batch_size < 1:
        raise ValueError("Feasibility workers and batch size must be positive")
    estimator = build_molecular_feasibility_estimator(
        parallel=workers > 1, n_jobs=workers, backend="loky",
    )
    if only_path:
        estimator = MolecularFeasibilityEstimator([estimator.feasibility_estimators[-1]],
                                                  estimator_names=[PATH_LEVEL], parallel=workers > 1)
    stream = iter(examples)
    forbidden = None
    count = 0
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with tqdm(total=length_hint(stream) or None,
                  desc="Fit labeled three-edge paths" if only_path else "Fit feasibility",
                  unit="graph", disable=not verbose) as progress:
            while batch := list(islice(stream, batch_size)):
                graphs = [typed_graph(c.atoms, c.adjacency) for c in batch]
                estimator.fit(graphs)
                current = [child.cannot_exist_features_vec.copy()
                           for child in estimator.feasibility_estimators]
                forbidden = current if forbidden is None else [
                    old & new for old, new in zip(forbidden, current)
                ]
                count += len(graphs)
                progress.update(len(graphs))
    if forbidden is None:
        raise ValueError("No training molecules for feasibility")
    for child, mask in zip(estimator.feasibility_estimators, forbidden):
        child.cannot_exist_features_vec = mask
        child.seen_feature_labels = set(np.flatnonzero(~mask))
        # Small inference batches avoid spawning processes; prediction
        # short-circuits through the active levels.
        child.n_jobs = 1
        child.backend = "threading"
    estimator.set_parallel(False)
    estimator.training_count = count
    if verbose:
        print(f"Fitted Boolean feasibility on {count:,} training molecules")
    return estimator


def load_or_fit_feasibility(study, run, provenance, *, workers=1, verbose=0):
    """Recover the estimator for an older model without changing its archive."""
    from nodefield.utils.artifact_io import load_trusted_artifact
    import cloudpickle
    from .study import _cases

    fitted = getattr(study, "feasibility_estimator", None)
    if fitted is not None and PATH_LEVEL in fitted.estimator_names:
        return fitted
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    token = manifest["model_sha256"]
    cache = run / f"feasibility-path3-{token}.pkl"
    if cache.exists():
        with cache.open("rb") as stream:
            study.feasibility_estimator = load_trusted_artifact(stream)
        return study.feasibility_estimator
    legacy_cache = run / f"feasibility-{token}.pkl"
    if fitted is None and legacy_cache.exists():
        with legacy_cache.open("rb") as stream:
            fitted = load_trusted_artifact(stream)
        if PATH_LEVEL in fitted.estimator_names:
            study.feasibility_estimator = fitted
            return fitted
    examples = _cases(provenance["path"], provenance["train_count"], False,
                      provenance["seed"], provenance["min_size"], provenance["max_size"],
                      validation_fraction=provenance.get("validation_fraction", 0.))
    updated = fit_molecular_feasibility(examples, workers=workers, verbose=verbose,
                                        only_path=fitted is not None)
    if updated.training_count != provenance["train_count"]:
        # For a streaming manifest, train_count was only a requested cap.
        if not provenance.get("streaming"):
            raise RuntimeError("Original molecular training split is no longer available")
    if fitted is not None:
        if updated.training_count != fitted.training_count:
            raise RuntimeError("Path support must use the original fitted training split")
        fitted.feasibility_estimators.extend(updated.feasibility_estimators)
        fitted.estimator_names.append(PATH_LEVEL)
        fitted.active_mask = np.r_[fitted.active_mask, True]
    else:
        fitted = updated
    temporary = cache.with_name(f".{cache.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            cloudpickle.dump(fitted, stream)
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    study.feasibility_estimator = fitted
    return fitted


def make_molecular_deduplicator():
    """Exact typed-graph isomorphism, without chemical validity or SMILES."""
    from nodefield.optimization.spaces import IsomorphicGraphDeduplicator
    return IsomorphicGraphDeduplicator()
