"""Domain-neutral rooted NSPPK features and shared linear projections."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, vstack
from nsppk import get_structural_node_vectors
from nodefield.representation.nsppk_features import (
    fast_local_and_root_rows, fast_root_rows, supports_local_kernel,
)

GRAPH_KERNEL = dict(radius=2, distance=4, connector=1, nbits=11, dense=False, parallel=False)


class StructuralRootKernel:
    """Exact unweighted structural rows used by NSPPK's graph encoder.

    Call the structural primitive with keyword arguments. The installed
    NodeNSPPK.transform wrapper passes arguments positionally through a
    signature with an extra edge-attribute argument; that can shift sigma.
    The additive identity is independently checked against NSPPK.transform.
    """

    def fit(self, graphs, targets=None):
        return self

    def transform(self, graphs):
        return fast_root_rows(graphs)

    def reference_transform(self, graphs):
        return [
            get_structural_node_vectors(
                g,
                radius=GRAPH_KERNEL["radius"],
                distance=GRAPH_KERNEL["distance"],
                connector=GRAPH_KERNEL["connector"],
                nbits=GRAPH_KERNEL["nbits"],
                degree_threshold=None,
                sigma=None,
                use_edges_as_features=True,
            )
            for g in graphs
        ]


class CombinedRootNodeKernel:
    """Fitted root projection and optional local projection; returns node rows."""

    def __init__(self, local_kernel, root_kernel, local_svd, root_svd):
        self.local_kernel = local_kernel
        self.root_kernel = root_kernel
        self.local_svd = local_svd
        self.root_svd = root_svd

    def fit(self, graphs, targets=None):
        return self

    def project(self, local, roots):
        projected = self.root_svd.transform(roots)
        if self.local_svd is not None:
            projected = np.c_[self.local_svd.transform(local), projected]
        return csr_matrix(projected.astype(np.float32))

    def raw_local_and_root_rows(self, graphs):
        graphs = list(graphs)
        if self.local_kernel is None:
            return [None] * len(graphs), self.root_kernel.transform(graphs)
        if self.local_kernel is self.root_kernel:
            rows = self.root_kernel.transform(graphs)
            return rows, rows
        if type(self.root_kernel) is StructuralRootKernel and supports_local_kernel(
            self.local_kernel
        ):
            return fast_local_and_root_rows(graphs)
        return self.local_kernel.transform(graphs), self.root_kernel.transform(graphs)

    def reference_transform(self, graphs):
        """Explicit pre-optimization path for strict regression benchmarks."""
        graphs = list(graphs)
        a = ([None] * len(graphs) if self.local_kernel is None
             else self.local_kernel.transform(graphs))
        b = (
            self.root_kernel.reference_transform(graphs)
            if type(self.root_kernel) is StructuralRootKernel
            else self.root_kernel.transform(graphs)
        )
        return [self.project(x, y) for x, y in zip(a, b)]

    def transform(self, graphs):
        a, b = self.raw_local_and_root_rows(graphs)
        return [self.project(x, y) for x, y in zip(a, b)]

    def transform_with_graph(self, graphs):
        """Projected node rows and exact raw graph rows from the same roots."""
        a, b = self.raw_local_and_root_rows(graphs)
        return [self.project(x, y) for x, y in zip(a, b)], vstack(
            [csr_matrix(r.sum(axis=0)) for r in b]
        ).tocsr()

    def graph_projection(self, q):
        return self.root_svd.transform(q).astype(np.float32)


