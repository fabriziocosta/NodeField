"""Independent, non-differentiable graph-to-condition observer."""
from __future__ import annotations

from numbers import Integral
import numpy as np


class GraphConditionRegressor:
    """Fit AbstractGraph ML's GraphEstimator on actual graph/condition pairs.

    This is a learned observer, not an oracle. Its supervision must be the
    measured condition of each graph, not the requested condition of an
    unsuccessful generation. It never consumes the generator's node states.
    """

    def __init__(self, decomposition_function, *, nbits=10, unlabeled=False,
                 workers=1, n_estimators=128, min_samples_leaf=2, seed=914,
                 estimator=None, hash_mode="fast", pooling="counts"):
        if not callable(decomposition_function):
            raise TypeError("Specify a callable AbstractGraph decomposition")
        for name, value in (("nbits", nbits), ("workers", workers),
                            ("n_estimators", n_estimators), ("min_samples_leaf", min_samples_leaf)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(unlabeled, bool):
            raise ValueError("unlabeled must be boolean")
        if hash_mode not in ("fast","canonical"):
            raise ValueError("Invalid graph observer hash mode")
        if pooling not in ("counts","moments"):
            raise ValueError("Graph observer pooling must be counts or moments")
        if pooling=="moments" and hash_mode!="fast":
            raise ValueError("Node moment pooling currently uses the node transformer's fast hashing")
        self.pooling=pooling
        self.hash_mode = hash_mode
        self.decomposition_function = decomposition_function
        self.nbits, self.unlabeled, self.workers = nbits, unlabeled, workers
        self.n_estimators, self.min_samples_leaf, self.seed = n_estimators, min_samples_leaf, seed
        self.estimator = estimator
        self.model = None

    @classmethod
    def from_node_transformer(cls, transformer, **kwargs):
        """Share the exact decomposition and hashing of an AbstractGraph node encoder."""
        from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder
        unlabeled = isinstance(transformer, AbstractStructureNodeEncoder)
        source = transformer.transformer if unlabeled else transformer
        decomposition = getattr(source, "decomposition_function", None)
        if decomposition is None:
            raise ValueError("Node transformer has no single decomposition; specify graph observer explicitly")
        return cls(decomposition, nbits=source.nbits, unlabeled=unlabeled, **kwargs)

    def _graphs(self, graphs):
        from nodefield.representation.graph_support import unlabeled_graph
        # Targets may be stored on training graphs. Never present metadata
        # to the observer (even for labeled graph decompositions).
        if self.unlabeled:
            return [unlabeled_graph(g) for g in graphs]
        result = []
        for g in graphs:
            h = g.copy()
            h.graph.clear()
            result.append(h)
        return result

    def fit(self, graphs, conditions, *, verbose=0):
        from abstractgraph.vectorize import AbstractGraphTransformer
        from abstractgraph_ml.estimators import GraphEstimator
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import FunctionTransformer

        graphs = self._graphs(graphs)
        q = np.asarray(conditions, dtype=np.float32)
        if (q.ndim != 2 or not q.shape[1] or len(q) != len(graphs)
                or len(q) < 2 or not np.isfinite(q).all()):
            raise ValueError("Graph observer needs at least two aligned finite condition vectors")
        if getattr(self,"pooling","counts")=="moments":
            from nodefield.representation.graph_condition_features import GraphMomentTransformer
            transformer=GraphMomentTransformer(decomposition_function=self.decomposition_function,
                nbits=self.nbits,unlabeled=self.unlabeled,n_jobs=self.workers,verbose=verbose)
        else:
            if verbose:
                from nodefield.representation.graph_condition_features import ProgressGraphTransformer
                transformer_class = ProgressGraphTransformer
            else:
                transformer_class = AbstractGraphTransformer
            transformer = transformer_class(
                nbits=self.nbits, decomposition_function=self.decomposition_function,
                return_dense=False, n_jobs=self.workers, hash_mode=getattr(self,"hash_mode","fast"),
            )
        regressor = self.estimator
        if regressor is None:
            regressor = RandomForestRegressor(
                n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                n_jobs=self.workers, random_state=self.seed,
            )
        # The GraphEstimator's default postprocessor is visualization SVD.
        # Identity keeps the fitted RF on the original sparse count features.
        model = GraphEstimator(transformer=transformer, estimator=regressor,
                               postprocessor=FunctionTransformer())
        model.fit(graphs, q[:, 0] if q.shape[1] == 1 else q)
        self.model = model
        self.condition_dim = q.shape[1]
        std = q.std(axis=0)
        self.scale = np.where(std > 1e-6, std, np.maximum(np.abs(q.mean(axis=0)), 1.))
        self.training_count = len(q)
        return self

    def set_workers(self, workers):
        """Bound parallelism when copied into a process-local repair worker."""
        self.workers = workers
        if self.model is not None:
            self.model.transformer_.n_jobs = workers
            if hasattr(self.model.estimator_, "n_jobs"):
                self.model.estimator_.n_jobs = workers

    def predict(self, graphs):
        if self.model is None:
            raise ValueError("Fit the graph-to-condition observer first")
        graphs = self._graphs(graphs)
        if not graphs:
            return np.empty((0, self.condition_dim), dtype=np.float32)
        pred = np.asarray(self.model.predict(graphs), dtype=np.float32).reshape(len(graphs), -1)
        if pred.shape != (len(graphs), self.condition_dim) or not np.isfinite(pred).all():
            raise ValueError("Graph observer returned invalid condition vectors")
        return pred

    def error(self, conditions, graphs):
        """Learned standardized squared discrepancy; not an independent oracle."""
        q = np.asarray(conditions)
        pred = self.predict(graphs)
        if q.shape != pred.shape:
            raise ValueError("Conditions must align with graphs")
        return np.mean(((pred-q)/self.scale)**2, axis=1)
