"""Exact count coordinates of the raw NSPPK descriptor."""
import numpy as np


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
