"""Positive support with an explicitly selected AbstractGraph hash mode."""
from abstractgraph_ml.feasibility import (
    FeasibilityEstimatorFeatureCannotExist, graph_to_abstract_graph)
from abstractgraph.vectorize import AbstractGraphTransformer, graph_hash_label_function_factory


class HashModeSupportEstimator(FeasibilityEstimatorFeatureCannotExist):
    """Keep fit, Boolean prediction, counts and structural explanations consistent."""
    def __init__(self, *, hash_mode="canonical", **kwargs):
        super().__init__(**kwargs)
        self.hash_mode=hash_mode

    def transform(self, graphs):
        return AbstractGraphTransformer(nbits=self.nbits,
            decomposition_function=self._decomposition(),return_dense=False,
            n_jobs=self.n_jobs if self.n_jobs is not None else (-1 if self.parallel else 1),
            backend=self.backend,hash_mode=self.hash_mode).transform(graphs)

    def _abstract_graphs(self, graphs):
        label=graph_hash_label_function_factory(nbits=self.nbits,hash_mode=self.hash_mode)
        return [graph_to_abstract_graph(graph=g,decomposition_function=self._decomposition(),
                                       nbits=self.nbits,label_function=label) for g in graphs]
