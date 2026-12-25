"""Fit the existing Boolean molecule feasibility stack on positive examples."""

import contextlib
from itertools import islice
from operator import length_hint
from pathlib import Path
import json
import os
import uuid

import numpy as np


class MolecularFeasibilityEstimator:
    """Short-circuit composite of Boolean structural feasibility estimators."""

    def __init__(self, feasibility_estimators, *, parallel=True, estimator_names=None):
        self.feasibility_estimators = list(feasibility_estimators)
        self.estimator_names = self._resolve_estimator_names(estimator_names)
        self.active_mask = self._normalize_mask(None)
        self.set_parallel(parallel)

    def _resolve_estimator_names(self, estimator_names):
        if estimator_names is None:
            return [f"estimator_{idx}" for idx in range(len(self.feasibility_estimators))]
        estimator_names = list(estimator_names)
        if len(estimator_names) != len(self.feasibility_estimators):
            raise ValueError("estimator_names must match feasibility_estimators length.")
        return estimator_names

    def _normalize_mask(self, mask):
        if mask is None:
            return np.ones(len(self.feasibility_estimators), dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.feasibility_estimators),):
            raise ValueError("Estimator mask must match feasibility_estimators length.")
        return mask.copy()

    def _selected_estimators(self, estimator_mask=None):
        mask = self._normalize_mask(self.active_mask if estimator_mask is None else estimator_mask)
        return [
            (idx, self.estimator_names[idx], self.feasibility_estimators[idx])
            for idx, is_active in enumerate(mask.tolist())
            if is_active
        ]

    @staticmethod
    def _predict_estimator_on_indices(feasibility_estimator, graphs, indices):
        if hasattr(feasibility_estimator, "predict_masked"):
            return np.asarray(feasibility_estimator.predict_masked(graphs, indices))
        selected_graphs = [graphs[idx] for idx in indices]
        return np.asarray(feasibility_estimator.predict(selected_graphs))

    def set_parallel(self, parallel):
        for feasibility_estimator in self.feasibility_estimators:
            feasibility_estimator.parallel = parallel
        return self

    @contextlib.contextmanager
    def _temporary_child_serial_execution(self):
        original_values = []
        for feasibility_estimator in self.feasibility_estimators:
            for attr, value in (
                ("n_jobs", 1),
                ("parallel", False),
                ("backend", "threading"),
            ):
                if not hasattr(feasibility_estimator, attr):
                    continue
                original_values.append((feasibility_estimator, attr, getattr(feasibility_estimator, attr)))
                setattr(feasibility_estimator, attr, value)
        try:
            yield
        finally:
            for feasibility_estimator, attr, original_value in original_values:
                setattr(feasibility_estimator, attr, original_value)

    def set_active_mask(self, mask):
        self.active_mask = self._normalize_mask(mask)
        return self

    def fit(self, graphs):
        from abstractgraph_ml.feasibility import filter_graphs_without_node_and_edge_label_attribute
        graphs = filter_graphs_without_node_and_edge_label_attribute(graphs)
        self.feasibility_estimators = [
            feasibility_estimator.fit(graphs) for feasibility_estimator in self.feasibility_estimators
        ]
        return self

    def predict_masked(self, graphs, indices=None, estimator_mask=None):
        if indices is None:
            indices = np.arange(len(graphs))
        else:
            indices = np.asarray(indices, dtype=int)

        preds = np.zeros(len(graphs), dtype=bool)
        if len(indices) == 0:
            return preds

        surviving_indices = indices.copy()
        preds[surviving_indices] = True
        for _, _, feasibility_estimator in self._selected_estimators(estimator_mask=estimator_mask):
            if len(surviving_indices) == 0:
                break
            estimator_preds = self._predict_estimator_on_indices(
                feasibility_estimator,
                graphs,
                surviving_indices,
            ).astype(bool, copy=False)
            failed_indices = surviving_indices[np.logical_not(estimator_preds)]
            preds[failed_indices] = False
            surviving_indices = surviving_indices[estimator_preds]
        return preds

    def predict(self, graphs, estimator_mask=None):
        return self.predict_masked(graphs, estimator_mask=estimator_mask)

    def violations(self, graphs, estimator_mask=None):
        selected_estimators = self._selected_estimators(estimator_mask=estimator_mask)
        if not selected_estimators:
            return np.zeros((len(graphs), 0), dtype=int)
        with self._temporary_child_serial_execution():
            preds = [
                np.asarray(feasibility_estimator.number_of_violations(graphs)).reshape(-1, 1)
                for _, _, feasibility_estimator in selected_estimators
            ]
        return np.hstack(preds)

    def number_of_violations(self, graphs, estimator_mask=None):
        preds = self.violations(graphs, estimator_mask=estimator_mask)
        return np.sum(preds, axis=1)

    def node_violations(self, graphs, estimator_mask=None):
        """Exact decomposition of violation counts by base node and estimator.

        The same sparse node feature rows used by the fitted graph-level
        estimator are masked by its forbidden feature buckets. Summing over
        nodes reproduces `violations`; overlapping fragments contribute to
        each participating node (not just one arbitrary representative).
        Rows follow the original NetworkX graph node order.
        """
        from abstractgraph.graphs import AbstractGraph
        from abstractgraph.vectorize import vectorize, graph_hash_label_function_factory

        graphs = list(graphs)
        selected = self._selected_estimators(estimator_mask)
        result = [np.zeros((len(g), len(selected)), dtype=float) for g in graphs]
        for col, (_, _, child) in enumerate(selected):
            forbidden = child.cannot_exist_features_vec
            if forbidden is None:
                raise ValueError("Fit feasibility before requesting diagnostics")
            label_function = graph_hash_label_function_factory(nbits=child.nbits)
            for graph, matrix in zip(graphs, result):
                abstract = AbstractGraph(graph=graph, label_function=label_function)
                abstract.create_default_interpretation_node()
                decomposition = child.decomposition_function or (lambda graph: graph)
                abstract = decomposition(abstract)
                x = vectorize(abstract, nbits=child.nbits, return_dense=False,
                              label_function=label_function)
                # Operate on nonzero entries; avoid dense 2**nbits vectors.
                values = x.data * forbidden[x.indices]
                counts = np.bincount(np.repeat(np.arange(x.shape[0]), np.diff(x.indptr)),
                                     weights=values, minlength=x.shape[0])
                index = {u: row for row, u in enumerate(abstract.base_graph)}
                matrix[:, col] = [counts[index[u]] for u in graph]
        return result

    def filter(self, graphs, targets=None, estimator_mask=None):
        from abstractgraph_ml.feasibility import filter_graphs_without_node_and_edge_label_attribute
        graphs = filter_graphs_without_node_and_edge_label_attribute(graphs)
        is_feasible = self.predict(graphs, estimator_mask=estimator_mask)
        selected_graphs = [graphs[idx] for idx in range(len(graphs)) if is_feasible[idx]]
        if targets is None:
            return selected_graphs
        selected_targets = [targets[idx] for idx in range(len(targets)) if is_feasible[idx]]
        return selected_graphs, selected_targets

def build_molecular_feasibility_estimator(
    *, unlabeled_radius=2, valence_radius=1, unlabeled_nbits=19,
    valence_nbits=19, cycle_nbits=19, parallel=True, backend="loky", n_jobs=None,
):
    """Build the existing five-level Boolean molecular structural filter."""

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

    return MolecularFeasibilityEstimator(
        [
            estimator(neighborhood(radius=valence_radius), valence_nbits),
            estimator(cycle(), cycle_nbits),
            estimator(compose(connected_component(), unlabel(), merge(use_edges=True),
                              filter_by_edge_label(must_have_one_of=['aromatic']), edge()), cycle_nbits),
            estimator(compose(neighborhood(radius=unlabeled_radius), unlabel()), unlabeled_nbits),
            estimator(compose(combination(number_of_elements=(2,3), distance=0), cycle(), unlabel()),
                      cycle_nbits),
        ],
        estimator_names=["valence", "cycle", "aromatic", "structure", "cycle_composition"],
        parallel=parallel,
    )

def fit_molecular_feasibility(examples, *, workers=1, batch_size=2048, verbose=0):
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
    stream = iter(examples)
    forbidden = None
    count = 0
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with tqdm(total=length_hint(stream) or None,
                  desc="Fit feasibility", unit="graph", disable=not verbose) as progress:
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
    if fitted is not None:
        return fitted
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    token = manifest["model_sha256"]
    cache = run / f"feasibility-{token}.pkl"
    if cache.exists():
        with cache.open("rb") as stream:
            study.feasibility_estimator = load_trusted_artifact(stream)
        return study.feasibility_estimator
    examples = _cases(provenance["path"], provenance["train_count"], False,
                      provenance["seed"], provenance["min_size"], provenance["max_size"],
                      validation_fraction=provenance.get("validation_fraction", 0.))
    fitted = fit_molecular_feasibility(examples, workers=workers, verbose=verbose)
    if fitted.training_count != provenance["train_count"]:
        # For a streaming manifest, train_count was only a requested cap.
        # Avoid fitting silently from a shortened in-memory training split.
        if not provenance.get("streaming"):
            raise RuntimeError("Original molecular training split is no longer available")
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
    """Reuse AbstractGraph's duplicate index with exact molecular keys.

    Canonical non-isomeric SMILES avoids bounded hash collisions and identifies
    equivalent aromatic bond representations. The index is request-local.
    """
    from abstractgraph.hashing import GraphHashDeduper
    from .adapter import canonical_molecular_identity
    return GraphHashDeduper(hash_func=canonical_molecular_identity, parallel=False)
