"""A shared NSPPK root-contribution representation with exact additive structure.

For the graph kernel used in these experiments, the unweighted raw graph
NSPPK descriptor is the sum of NodeNSPPK root rows with identical radius,
distance, connector and hashing parameters. A shared linear projection
therefore preserves this identity. Concatenate the projected contribution
with a node-fitted projection of the same raw rooted rows for reconstructing
edges. Set local_dim=0 to use only the additive projection; historical
experiments can explicitly request a separate local kernel.
"""

from __future__ import annotations
import time
import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.decomposition import TruncatedSVD
from joblib import Parallel, delayed, parallel_config
from nsppk import NSPPK, NodeNSPPK, get_structural_node_vectors
from nodefield.domains.molecular.features import GRAPH_KERNEL, NODE_KERNEL, typed_graph
from nodefield.representation.joint_projection import LinearProjection, fit_joint_projection
from nodefield.representation.nsppk_features import (
    fast_local_and_root_rows,
    fast_root_rows,
    fast_graph_transform,
    supports_local_kernel,
)


def _encode_roots(cases, local_kernel, root_kernel):
    graphs = [typed_graph(a, b) for a, b in cases]
    if local_kernel is None:
        return [None] * len(graphs), root_kernel.transform(graphs)
    if local_kernel is root_kernel:
        rows = root_kernel.transform(graphs)
        return rows, rows
    if type(root_kernel) is StructuralRootKernel and supports_local_kernel(local_kernel):
        return fast_local_and_root_rows(graphs)
    return local_kernel.transform(graphs), root_kernel.transform(graphs)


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


class AdditiveRawFeatures:
    def __init__(self, train, workers, local_dim=32, root_dim=64, seed=914, keep_roots=False,
                 local_from_root=True, root_graph_weight=1., verbose=0):
        self.workers = workers
        self.cache = {}
        self.local_dim = local_dim
        self.root_dim = root_dim
        first = typed_graph(train[0].atoms, train[0].adjacency)
        self.graph_kernel = NSPPK(**GRAPH_KERNEL).fit([first])
        root = StructuralRootKernel().fit([first])
        local = (root if local_from_root else NodeNSPPK(**NODE_KERNEL).fit([first])) if local_dim else None
        chunks = [train[i : i + 64] for i in range(0, len(train), 64)]
        t = time.perf_counter()
        from tqdm.auto import tqdm
        locals_, roots = [], []
        with parallel_config(backend="loky", inner_max_num_threads=1), tqdm(
                total=len(train), desc="Embed molecular nodes (rooted NSPPK)",
                unit="graph", disable=not verbose) as progress:
            results = Parallel(n_jobs=min(workers, len(chunks)), batch_size=1, return_as="generator")(
                delayed(_encode_roots)([(c.atoms, c.adjacency) for c in chunk], local, root)
                for chunk in chunks
            )
            for a, b in results:
                locals_.extend(a)
                roots.extend(b)
                progress.update(len(b))
        if verbose:
            tqdm.write("Fit NSPPK node and graph projections")
        graph_rows = vstack([csr_matrix(r.sum(axis=0)) for r in roots]).tocsr()
        # Independent check against the actual graph encoder; do not assume a
        # particular kernel implementation without testing the identity.
        sample_idx = np.random.default_rng(seed).choice(
            len(train), min(64, len(train)), replace=False
        )
        direct = self.graph_kernel.transform(
            [typed_graph(train[i].atoms, train[i].adjacency) for i in sample_idx]
        )
        err = np.max(np.abs((graph_rows[sample_idx] - direct).toarray()))
        if err > 1e-7:
            raise RuntimeError(f"Graph NSPPK is not identical to root sum (max error {err}).")
        self.identity_error = float(err)
        local_svd = (TruncatedSVD(n_components=local_dim, random_state=seed).fit(vstack(locals_))
                     if local_dim else None)
        root_svd = (TruncatedSVD(n_components=root_dim, random_state=seed).fit(graph_rows)
                    if root_graph_weight == 1 else fit_joint_projection(
                        vstack(roots), graph_rows, root_dim, graph_weight=root_graph_weight, seed=seed))
        self.node_kernel = CombinedRootNodeKernel(local, root, local_svd, root_svd)
        for i, c in enumerate(train):
            self.cache[c.smiles] = (graph_rows[i], self.node_kernel.project(locals_[i], roots[i]))
        self.root_bank = vstack(roots).tocsr() if keep_roots else None
        projected_sum = np.stack(
            [
                np.asarray(self.cache[c.smiles][1][:, local_dim:].sum(axis=0)).ravel()
                for c in train[:64]
            ]
        )
        target = root_svd.transform(graph_rows[: len(projected_sum)])
        self.projected_identity_error = float(np.max(np.abs(projected_sum - target)))
        mode = ("shared kernel, two projections" if local is root else
                "single projection" if local is None else "separate kernels, two projections")
        print(
            f"Additive representation fit {len(train):,} graphs in {time.perf_counter() - t:.1f}s; {mode}; raw identity error {err:.3g}; projected {self.projected_identity_error:.3g}",
            flush=True,
        )

    def reproject_root_only(self, cases, basis):
        """Install a task-refined linear basis and refresh cached training embeddings."""
        if self.local_dim or self.root_bank is None:
            raise ValueError('Require retained root rows and a root-only representation')
        svd = self.node_kernel.root_svd
        if basis.shape != svd.components_.shape:
            raise ValueError('Basis shape must match fitted projection')
        projection = LinearProjection(np.asarray(basis))
        self.node_kernel.root_svd = projection
        offset = 0
        error = 0.
        for case in cases:
            roots = self.root_bank[offset:offset+len(case.atoms)]
            offset += len(case.atoms)
            q = self.cache[case.smiles][0]
            projected = self.node_kernel.project(None, roots)
            self.cache[case.smiles] = (q, projected)
            error = max(error, float(np.max(np.abs(
                np.asarray(projected.sum(axis=0)) - projection.transform(q)))))
        self.projected_identity_error = error
        self.root_bank = None

    def condition_only(self, cases):
        pending = [c for c in cases if c.smiles not in self.cache]
        if pending:
            q = fast_graph_transform(
                [typed_graph(c.atoms, c.adjacency) for c in pending], self.graph_kernel
            )
            for i, c in enumerate(pending):
                self.cache[c.smiles] = (q[i], None)

    def graph_rows(self, cases):
        return vstack([self.cache[c.smiles][0] for c in cases]).tocsr()

    def node_rows(self, cases):
        return [self.cache[c.smiles][1] for c in cases]

    def root_projection(self, q):
        return self.node_kernel.graph_projection(q)


def exact_graph_counts(raw_q):
    """Read N, E and connected cycle rank from unweighted raw NSPPK.

    Coordinate 0 is the count of nodes; coordinate 1 sums their degrees.
    This function is only valid for the unweighted structural NSPPK schema
    used in GRAPH_KERNEL, not normalized or arbitrary embeddings.
    """
    q = raw_q.toarray() if hasattr(raw_q, "toarray") else np.asarray(raw_q)
    if q.ndim == 1:
        q = q[None]
    if q.ndim != 2 or q.shape[1] < 2 or not np.isfinite(q[:, :2]).all():
        raise ValueError("Expected finite raw NSPPK descriptors with count coordinates.")
    n = q[:, 0]
    e = q[:, 1] / 2
    if (
        not np.allclose(n, np.rint(n), atol=1e-6, rtol=0)
        or not np.allclose(e, np.rint(e), atol=1e-6, rtol=0)
        or np.any(n < 1)
        or np.any(e < n - 1)
        or np.any(e > n * (n - 1) / 2)
    ):
        raise ValueError("Invalid unweighted connected NSPPK count coordinates.")
    n = np.rint(n).astype(int)
    e = np.rint(e).astype(int)
    return n, e, e - n + 1
