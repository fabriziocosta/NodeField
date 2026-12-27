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
