"""Generalized minimum-change projection through a differentiable set map.

The additive sum constraint is the linear special case. For arbitrary learned
maps this is a local, trust-region correction, not a guarantee that an exact
or realizable preimage exists. Training should use the map's ordinary
differentiable residual; inference can use this iterative projection.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import torch

@dataclass(frozen=True)
class ConditionProjectionResult:
    nodes: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    displacement_rmse: torch.Tensor
    steps: int

def project_set_condition(
    condition_map: Callable[[torch.Tensor,torch.Tensor],torch.Tensor],
    nodes: torch.Tensor, mask: torch.Tensor, target: torch.Tensor,
    *, scale: torch.Tensor|None=None, steps: int=5, damping: float=1e-4,
    max_rmse: float|None=.05, backtracking_steps: int=6,
    tolerance: float=1e-6
) -> ConditionProjectionResult:
    """Damped Gauss-Newton projection of each independently mapped node set.

    Solve the linearized constraint using the least-norm node displacement
    Jᵀ(JJᵀ + damping I)⁻¹ (q - f(X)). For a sum map, full row rank and zero
    damping, a single iteration adds (q - sum(X))/N to each active row.
    Each iteration is accepted only on lower normalized residual; any
    accumulated change is limited by max_rmse relative to the original set.
    """
    if nodes.ndim!=3 or mask.shape!=nodes.shape[:2] or target.ndim!=2 or len(target)!=len(nodes):
        raise ValueError('Expected set batch, boolean mask, and aligned condition vectors')
    if mask.dtype!=torch.bool or not torch.all(mask.any(1)) or steps<0 or damping<0 or (max_rmse is not None and max_rmse<0):
        raise ValueError('Invalid mask or projection parameters')
    if scale is None:scale=torch.ones_like(target[0])
    scale=torch.as_tensor(scale,device=nodes.device,dtype=nodes.dtype)
    if torch.any(scale<=0) or not torch.isfinite(scale).all():raise ValueError('Condition scales must be finite positive')
    x0=nodes.detach();x=x0.clone();valid=mask[...,None]
    count=(mask.sum(1)*nodes.shape[-1]).to(nodes.dtype).clamp_min(1)
    def evaluate(x):
        y=condition_map(x,mask)
        if y.shape!=target.shape:raise ValueError('Condition map output must match target')
        return (y-target)/scale
    def clipped(candidate):
        shift=(candidate-x0)*valid
        if max_rmse is not None:
            rmse=(shift.square().sum((1,2))/count).sqrt()
            shift=shift*(max_rmse/rmse.clamp_min(1e-12)).clamp_max(1)[:,None,None]
        return x0+shift
    with torch.no_grad():before=evaluate(x).square().mean(1).sqrt()
    completed=0
    for _ in range(steps):
        with torch.enable_grad():
            z=x.detach().requires_grad_(True);r=evaluate(z)
            if r.detach().square().mean(1).max().sqrt()<=tolerance:break
            j=torch.stack([torch.autograd.grad(r[:,k].sum(),z,retain_graph=k+1<r.shape[1])[0]
                           for k in range(r.shape[1])],dim=1)
        j=(j*valid[:,None]).flatten(2);residual=r.detach()
        gram=j@j.transpose(1,2)
        if damping:
            eye=torch.eye(gram.shape[-1],device=gram.device,dtype=gram.dtype)
            dual=torch.linalg.solve(gram+damping*eye,-residual[...,None])
        else:
            dual=torch.linalg.pinv(gram)@(-residual[...,None])
        delta=(j.transpose(1,2)@dual).reshape_as(x)
        with torch.no_grad():
            current=residual.square().mean(1)
            chosen=x.clone();chosen_error=current.clone()
            for attempt in range(backtracking_steps+1):
                cand=clipped(x+delta*(.5**attempt))
                new=evaluate(cand).square().mean(1)
                improved=new<chosen_error
                chosen=torch.where(improved[:,None,None],cand,chosen)
                chosen_error=torch.where(improved,new,chosen_error)
            if not torch.any(chosen_error<current):break
            x=chosen;completed+=1
    with torch.no_grad():
        after=evaluate(x).square().mean(1).sqrt()
        displacement=((x-x0).square().sum((1,2))/count).sqrt()
    return ConditionProjectionResult(x.detach(),before.detach(),after.detach(),displacement.detach(),completed)
