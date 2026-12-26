"""Optional train-only low-rank projection inside the conditional field."""
from __future__ import annotations

from numbers import Integral
import numpy as np
import torch


def condition_projection_rank(q_dim,rank):
    if rank is None:return q_dim
    if isinstance(rank,bool) or not isinstance(rank,Integral) or not 1<=rank<=q_dim:
        raise ValueError("Condition projection dimension must lie within raw condition dimensions")
    return int(rank)


def initialize_condition_projection(module,q_dim,rank):
    output=condition_projection_rank(q_dim,rank)
    # None keeps the historical direct conditioning path and zero overhead.
    matrix=None
    if rank is not None:
        matrix=torch.zeros((output,q_dim))
        diagonal=torch.arange(output)
        matrix[diagonal,diagonal]=1.
    module.register_buffer("condition_projection",matrix)
    return output


@torch.no_grad()
def fit_condition_projection(module,q,*,seed=914):
    """Fit on normalized real conditioning vectors, not generated requests."""
    matrix=getattr(module,"condition_projection",None)
    if matrix is None:return module
    q=q.detach().cpu().numpy()
    if q.ndim!=2 or q.shape[1]!=matrix.shape[1] or len(q)<matrix.shape[0] or not np.isfinite(q).all():
        raise ValueError("Invalid conditioning examples for the fixed projection")
    from sklearn.decomposition import TruncatedSVD
    if matrix.shape[0]==matrix.shape[1]:
        matrix.copy_(torch.eye(matrix.shape[0],device=matrix.device,dtype=matrix.dtype))
    else:
        basis=TruncatedSVD(n_components=matrix.shape[0],random_state=seed).fit(q).components_
        matrix.copy_(torch.as_tensor(basis,device=matrix.device,dtype=matrix.dtype))
    return module


def project_condition(module,q):
    matrix=getattr(module,"condition_projection",None)
    return q if matrix is None else torch.nn.functional.linear(q,matrix.to(q))
