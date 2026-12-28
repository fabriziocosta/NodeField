"""Domain-independent Boolean fragment support and exact per-node violations."""

import contextlib
import numpy as np


def _project_fragment_violations(abstract, forbidden, label_function, *, graph_presence=False):
    """Compute vectorize(abstract) @ forbidden without allocating its sparse matrix.

    Each interpretation contributes its attribute to every mapped base node.
    Columns zero and one are overwritten by the vectorizer's bias and degree.
    Scalar fragments are the common case; vector attributes remain supported.
    For Boolean support, sum each forbidden feature separately across nodes;
    signed attributes must not cancel distinct forbidden buckets.
    """
    from abstractgraph.graphs import get_mapped_subgraph

    abstract.label_function = label_function
    abstract.apply_label_function()
    abstract.apply_attribute_function()
    base = abstract.base_graph
    index = {u: row for row, u in enumerate(base)}
    forbidden = np.asarray(forbidden)
    result = {} if graph_presence else np.zeros(len(base), dtype=float)
    bins = 1 << label_function.nbits
    width = None
    for _, attrs in abstract.interpretation_graph.nodes(data=True):
        value = np.asarray(1.0 if attrs.get("attribute") is None else attrs["attribute"], dtype=float)
        if value.ndim == 0:
            value = value.reshape(1)
        if value.ndim != 1:
            raise TypeError("Interpretation attributes must be scalar or one-dimensional")
        if graph_presence and (not np.isfinite(value).all() or np.any(value < 0)):
            # Signed/nonfinite custom attributes can exhibit cancellation or
            # rounding-order effects at the Boolean threshold. Preserve the
            # upstream accumulation order in that uncommon case.
            from abstractgraph.vectorize import vectorize
            x = vectorize(abstract, nbits=label_function.nbits, return_dense=False,
                          label_function=label_function)
            return bool(np.any(np.asarray(x.sum(axis=0)).ravel()[forbidden.astype(bool)] != 0))
        if width is None:
            width = len(value)
            if forbidden.shape != (bins * width,):
                raise ValueError("Feasibility mask does not match fragment attribute width")
        elif len(value) != width:
            raise ValueError("Inconsistent interpretation attribute width")
        mapped = get_mapped_subgraph(attrs)
        label = int(attrs["label"])
        if mapped is None or not 0 <= label < bins:
            continue
        start = label * width
        skip = max(0, 2 - start)
        if skip >= width:
            continue
        if graph_presence:
            # The upstream Boolean gate thresholds the graph-level feature
            # sum, not the sum of all forbidden features. Preserve that even
            # for signed custom fragment attributes.
            active = np.flatnonzero(forbidden[start+skip:start+width])
            if len(active):
                members = sum(u in index for u in mapped)
                if members:
                    for offset in active:
                        col = start + skip + int(offset)
                        result[col] = result.get(col, 0.) + members * value[skip+offset]
            continue
        if width == 1:
            amount = value[0] if forbidden[start] else 0.
        else:
            amount = float(value[skip:] @ forbidden[start+skip:start+width])
        if amount:
            for u in mapped:
                if u in index:
                    result[index[u]] += amount
    if width is None and forbidden.shape != (bins,):
        raise ValueError("Feasibility mask does not match fragment attribute width")
    if graph_presence:
        if len(base) and (forbidden[0] or (forbidden[1] and base.number_of_edges())):
            return True
        return any(value != 0 for value in result.values())
    if len(base):
        if forbidden[0]:
            result += 1.
        if forbidden[1]:
            result += np.fromiter((base.degree(u) for u in base), dtype=float, count=len(base))
    return result, index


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
        from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist
        # Preserve the behavior of externally supplied estimators and custom
        # subclasses. Only accelerate the known positive-support estimator.
        if type(feasibility_estimator) is FeasibilityEstimatorFeatureCannotExist:
            from abstractgraph.graphs import AbstractGraph
            from abstractgraph.vectorize import graph_hash_label_function_factory
            child = feasibility_estimator
            if child.cannot_exist_features_vec is None:
                raise ValueError("Fit feasibility before predicting")
            label = graph_hash_label_function_factory(nbits=child.nbits,hash_mode=getattr(child,"hash_mode","fast"))
            result = []
            for graph in selected_graphs:
                abstract = AbstractGraph(graph=graph, label_function=label)
                abstract.create_default_interpretation_node()
                if child.decomposition_function is not None:
                    abstract = child.decomposition_function(abstract)
                result.append(not _project_fragment_violations(
                    abstract, child.cannot_exist_features_vec, label, graph_presence=True))
            return np.asarray(result,dtype=bool)
        return np.asarray(feasibility_estimator.predict(selected_graphs))

    def set_min_support(self, thresholds):
        """Change minimum support globally or by decomposition name, without fitting."""
        from collections.abc import Mapping
        from numbers import Integral
        if isinstance(thresholds, Mapping):
            unknown = set(thresholds) - set(self.estimator_names)
            if unknown:
                raise ValueError(f"Unknown feasibility decompositions: {sorted(unknown)}")
            updates = [(c,thresholds[name]) for name,c in zip(self.estimator_names,self.feasibility_estimators)
                       if name in thresholds]
        else:
            updates = [(c,thresholds) for c in self.feasibility_estimators]
        # Validate the complete update before modifying any estimator.
        for child, threshold in updates:
            if (isinstance(threshold,(bool,np.bool_)) or not isinstance(threshold,Integral)
                    or not 1 <= threshold <= np.iinfo(np.int64).max):
                raise ValueError("min_support must be a positive integer")
            if not callable(getattr(child,"set_min_support",None)):
                raise TypeError("Estimator does not support minimum graph support")
            if (threshold != 1 and child.cannot_exist_features_vec is not None
                    and getattr(child,"feature_support_counts_",None) is None):
                raise ValueError("Refit legacy feasibility estimators before raising support thresholds")
        for child,threshold in updates:
            child.set_min_support(threshold)
        return self

    def support_deficits(self, graphs, estimator_mask=None, *, normalize=False):
        """One graph-level support-deficit column per active decomposition."""
        graphs = self._prepare(graphs)
        selected = self._selected_estimators(estimator_mask)
        if not selected:
            return np.zeros((len(graphs),0),float)
        with self._temporary_child_serial_execution():
            return np.column_stack([child.support_deficit(graphs,normalize=normalize)
                                    for _,_,child in selected])

    def support_deficit(self, graphs, estimator_mask=None, *, normalize=False):
        return self.support_deficits(graphs,estimator_mask,normalize=normalize).sum(axis=1)

    def node_support_deficits(self, graphs, estimator_mask=None, *, normalize=False):
        """Allocate exact deficits to nodes for repair guidance."""
        graphs = self._prepare(graphs)
        selected = self._selected_estimators(estimator_mask)
        result = [np.zeros((len(g),len(selected)),float) for g in graphs]
        for col,(_,_,child) in enumerate(selected):
            for matrix,values in zip(result,child.node_support_deficits(graphs,normalize=normalize),strict=True):
                matrix[:,col] = values
        return result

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
        from abstractgraph.vectorize import graph_hash_label_function_factory

        graphs = self._prepare(graphs)
        selected = self._selected_estimators(estimator_mask)
        result = [np.zeros((len(g), len(selected)), dtype=float) for g in graphs]
        for col, (_, _, child) in enumerate(selected):
            forbidden = child.cannot_exist_features_vec
            if forbidden is None:
                raise ValueError("Fit feasibility before requesting diagnostics")
            label_function = graph_hash_label_function_factory(nbits=child.nbits,hash_mode=getattr(child,"hash_mode","fast"))
            for graph, matrix in zip(graphs, result):
                abstract = AbstractGraph(graph=graph, label_function=label_function)
                abstract.create_default_interpretation_node()
                decomposition = child.decomposition_function or (lambda graph: graph)
                abstract = decomposition(abstract)
                counts, index = _project_fragment_violations(abstract, forbidden, label_function)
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
