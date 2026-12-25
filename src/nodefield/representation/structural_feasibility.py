"""Domain-independent Boolean fragment support and exact per-node violations."""

import contextlib
import numpy as np


class StructuralFeasibilityEstimator:
    """Short-circuit composite of Boolean structural feasibility estimators."""

    def __init__(self, feasibility_estimators, *, parallel=True, estimator_names=None,
                 graph_transform=None):
        self.graph_transform = graph_transform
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

    def _prepare(self, graphs):
        transform = getattr(self, "graph_transform", None)
        return list(graphs) if transform is None else [transform(g) for g in graphs]

    def fit(self, graphs):
        from abstractgraph_ml.feasibility import filter_graphs_without_node_and_edge_label_attribute
        graphs = filter_graphs_without_node_and_edge_label_attribute(self._prepare(graphs))
        self.feasibility_estimators = [
            feasibility_estimator.fit(graphs) for feasibility_estimator in self.feasibility_estimators
        ]
        return self

    def predict_masked(self, graphs, indices=None, estimator_mask=None):
        graphs = self._prepare(graphs)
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
        graphs = self._prepare(graphs)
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

        graphs = self._prepare(graphs)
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
