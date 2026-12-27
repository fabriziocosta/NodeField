"""Fit-time progress for the upstream graph transformer."""
from abstractgraph.vectorize import AbstractGraphTransformer
from scipy.sparse import vstack
import numpy as np


class ProgressGraphTransformer(AbstractGraphTransformer):
    """Identical AbstractGraph features, with bounded fit-time progress."""

    def fit_transform(self, graphs, y=None):
        from tqdm.auto import tqdm
        self.fit(graphs, y)
        parts = []
        with tqdm(total=len(graphs), desc="Decompose graphs for condition observer", unit="graph") as progress:
            for start in range(0, len(graphs), 128):
                block = graphs[start:start+128]
                parts.append(super().transform(block))
                progress.update(len(block))
        return np.concatenate(parts) if self.return_dense else vstack(parts).tocsr()


class GraphMomentTransformer:
    """Whole-graph moments of the same unprojected AbstractGraph node features."""
    def __init__(self, *, decomposition_function, nbits, unlabeled, n_jobs, verbose=0):
        from nodefield.representation.abstract_structure_nodes import (
            AbstractStructureNodeEncoder,labeled_abstract_node_transformer)
        self.node_transformer=(AbstractStructureNodeEncoder(nbits=nbits,
            decomposition_function=decomposition_function,workers=n_jobs,cache_size=512)
            if unlabeled else labeled_abstract_node_transformer(nbits=nbits,
                decomposition_function=decomposition_function,workers=n_jobs))
        self.verbose=verbose

    @property
    def n_jobs(self):
        return getattr(self.node_transformer,"workers",getattr(self.node_transformer,"n_jobs",1))

    @n_jobs.setter
    def n_jobs(self,value):
        if hasattr(self.node_transformer,"workers"):
            self.node_transformer.workers=value
        else:
            self.node_transformer.n_jobs=value

    def fit(self,graphs,y=None):
        self.node_transformer.fit(graphs,y)
        return self

    def fit_transform(self,graphs,y=None):
        from tqdm.auto import tqdm
        self.fit(graphs,y)
        parts=[]
        with tqdm(total=len(graphs),desc="Pool graph node-feature moments",unit="graph",
                  disable=not self.verbose) as progress:
            for start in range(0,len(graphs),128):
                batch=graphs[start:start+128]
                parts.append(self.transform(batch));progress.update(len(batch))
        return vstack(parts).tocsr()

    def transform(self,graphs):
        from scipy.sparse import csr_matrix,hstack
        values=[]
        for rows in self.node_transformer.transform(graphs):
            x=csr_matrix(rows);n=max(1,x.shape[0])
            sums=csr_matrix(x.sum(0));mean=sums/n
            std=csr_matrix(np.sqrt(np.maximum(np.asarray(x.power(2).sum(0))/n-mean.toarray()**2,0)))
            maximum=csr_matrix(x.max(axis=0));active=csr_matrix((x!=0).sum(0))
            values.append(hstack([sums,mean,std,maximum,active/n]).tocsr())
        return vstack(values).tocsr()
