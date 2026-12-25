"""Exact permutation matching of node sets and the associated graph targets."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def align_node_sets(
    pred, x, labels, adj, slots, n, type_cost=0.10, *, target_groups=None, batched_cost=True, return_order=False
):
    """Align unordered true rows to predicted slots (no adjacency signal in matching)."""
    p = pred.detach().cpu().numpy()
    truth = x.detach().cpu().numpy()
    labs = (labels if target_groups is None else target_groups).detach().cpu().numpy()
    s = slots.detach().cpu().numpy()
    sizes = n.detach().cpu().numpy()
    orders = np.tile(np.arange(p.shape[1]), (len(p), 1))
    # Equal-sized buckets use one batched distance calculation before the
    # same exact SciPy assignment; for large/mixed batches keep per-graph
    # matrices, avoiding materializing B*N^2 just to optimize Python overhead.
    if batched_cost and len(p) >= 4 and sizes[0] <= 64 and np.all(sizes == sizes[0]):
        k = int(sizes[0])
        a, b = p[:, :k], truth[:, :k]
        distance = (
            np.sum(a * a, 2)[:, :, None]
            + np.sum(b * b, 2)[:, None, :]
            - 2 * a @ b.transpose(0, 2, 1)
        ) / a.shape[2]
        distance = np.maximum(distance, 0.0) + type_cost * (s[:, :k, None] != labs[:, None, :k])
        for i, d in enumerate(distance):
            row, col = linear_sum_assignment(d)
            orders[i, row] = col
    else:
        for i, k in enumerate(sizes):
            a, b = p[i, :k], truth[i, :k]
            distance = (
                np.sum(a * a, 1)[:, None] + np.sum(b * b, 1)[None, :] - 2 * a @ b.T
            ) / a.shape[1]
            distance = np.maximum(distance, 0.0) + type_cost * (s[i, :k, None] != labs[i, None, :k])
            row, col = linear_sum_assignment(distance)
            orders[i, row] = col
    order = torch.as_tensor(orders, device=x.device, dtype=torch.long)
    xx = x.gather(1, order[..., None].expand(-1, -1, x.shape[-1]))
    yy = labels.gather(1, order)
    aa = adj.gather(1, order[..., None].expand(-1, -1, adj.shape[-1]))
    aa = aa.gather(2, order[:, None, :].expand(-1, adj.shape[1], -1))
    return (xx, yy, aa, order) if return_order else (xx, yy, aa)
