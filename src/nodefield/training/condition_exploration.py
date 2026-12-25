"""Training-side hypotheses from interpolation between nearby conditions."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Hashable, Sequence
import math

import numpy as np


@dataclass(frozen=True)
class ConditionHypothesis:
    """A new requested state, with no reference graph asserted."""
    left: int
    right: int
    alpha: float
    condition: np.ndarray


def sample_nearby_interpolations(
    conditions, count: int, *, neighbors: int = 8, seed: int = 914,
    groups: Sequence[Hashable] | None = None, min_cosine: float = .0,
    max_cosine: float = .995, alphas: Sequence[float] = (.25, .5, .75),
) -> list[ConditionHypothesis]:
    """Sample unique neighboring endpoint pairs and interpolate their raw vectors.

    Endpoint selection is uniform over the eligible pool (weighted by group
    size), then uniform among the nearest eligible neighbors. Optional group
    keys keep discrete metadata consistent without teaching the generator a
    domain-specific meaning of any coordinate. For large groups the procedure
    uses one cosine scan per sampled endpoint, not a full n-by-n matrix.
    Exhaustion can return fewer hypotheses; it never duplicates pairs.
    Only supply training-side source conditions.
    """
    for name, val in (("count", count), ("neighbors", neighbors)):
        if isinstance(val, bool) or not isinstance(val, Integral) or val <= 0:
            raise ValueError(f"{name} must be a positive integer")
    q = np.asarray(conditions, dtype=np.float32)
    if q.ndim != 2 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Expected a finite matrix of at least two condition vectors")
    if not (-1 <= min_cosine <= max_cosine <= 1):
        raise ValueError("Invalid cosine similarity bounds")
    alphas = tuple(float(a) for a in alphas)
    if not alphas or any(not math.isfinite(a) or not 0 < a < 1 for a in alphas):
        raise ValueError("Interpolation coefficients must be strictly interior")
    if groups is None:
        groups = (None,) * len(q)
    if len(groups) != len(q):
        raise ValueError("Group keys must align to condition vectors")
    by_group = {}
    for i, key in enumerate(groups):
        by_group.setdefault(key, []).append(i)
    permitted = [np.asarray(group) for group in by_group.values() if len(group) > 1]
    if not permitted:
        raise ValueError("No group has two interpolation endpoints")
    weights = np.array([len(group) for group in permitted], float)
    weights /= weights.sum()
    norm = q / np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))
    rng = np.random.default_rng(seed)
    result, seen = [], set()
    for _ in range(max(1000, 100 * count)):
        group = permitted[rng.choice(len(permitted), p=weights)]
        i = int(rng.choice(group))
        sim = norm[group] @ norm[i]
        good = (group != i) & (sim >= min_cosine) & (sim <= max_cosine)
        if not good.any():
            continue
        eligible = group[good]
        close = eligible[np.argsort(sim[good])[-min(neighbors, len(eligible)):]]
        j = int(rng.choice(close))
        key = tuple(sorted((i, j)))
        if key in seen or np.array_equal(q[i], q[j]):
            continue
        seen.add(key)
        alpha = float(rng.choice(alphas))
        requested = (1-alpha) * q[i] + alpha * q[j]
        result.append(ConditionHypothesis(i, j, alpha, requested))
        if len(result) == count:
            break
    if not result:
        raise ValueError("No interpolation pairs met similarity bounds")
    return result


@dataclass(frozen=True)
class ConditionDisplacement:
    """A local observed transformation transferred to a new anchor."""
    anchor: int
    source: int
    destination: int
    scale: float
    condition: np.ndarray
    projection_error: float


def sample_neighbor_displacements(
    conditions, count: int, *, neighbors: int = 8, seed: int = 914,
    groups: Sequence[Hashable] | None = None, min_cosine: float = 0.,
    max_cosine: float = .995, scales: Sequence[float] = (.5, 1., 1.5),
    mutual: bool = True, projector=None,
) -> list[ConditionDisplacement]:
    """Transfer a local difference: q_A + scale * (q_C - q_B).

    A and B are nearby; B and C are nearby (mutual by default).
    The optional domain projector can enforce coordinate support or return
    None to reject a hypothesis. Its distortion is recorded relative to the
    requested displacement. Compatible group keys can preserve fixed size
    or inventory metadata without giving NodeField any coordinate semantics.
    """
    for name, val in (("count", count), ("neighbors", neighbors)):
        if isinstance(val, bool) or not isinstance(val, Integral) or val <= 0:
            raise ValueError(f"{name} must be a positive integer")
    q=np.asarray(conditions,np.float32)
    if q.ndim!=2 or len(q)<3 or not np.isfinite(q).all():
        raise ValueError("Expected at least three finite condition vectors")
    if not -1 <= min_cosine <= max_cosine <= 1:
        raise ValueError("Invalid cosine similarity bounds")
    scales=tuple(float(s) for s in scales)
    if not scales or any(not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("Displacement scales must be finite and positive")
    if projector is not None and not callable(projector):
        raise TypeError("projector must be callable")
    keys=(None,)*len(q) if groups is None else groups
    if len(keys)!=len(q):
        raise ValueError("Group keys must align to conditions")
    grouped={}
    for i,key in enumerate(keys):
        grouped.setdefault(key,[]).append(i)
    norm=q/np.maximum(1e-12,np.linalg.norm(q,axis=1,keepdims=True))
    links={}
    for members in grouped.values():
        ix=np.asarray(members,dtype=int)
        if len(ix)<3:continue
        # Block exact search: no dense all-training similarity matrix.
        for start in range(0,len(ix),128):
            block=ix[start:start+128]
            sims=norm[block] @ norm[ix].T
            for i,row in zip(block,sims):
                good=(ix!=i)&(row>=min_cosine)&(row<=max_cosine)
                ids=ix[good]
                if len(ids):
                    links[int(i)]=ids[np.argsort(row[good])[-min(neighbors,len(ids)):]]
    linksets={i:set(map(int,ids)) for i,ids in links.items()}
    choices={}
    for i,bs in links.items():
        valid=[]
        for b in bs:
            b=int(b);cs=[int(c) for c in links.get(b,()) if c!=i and (not mutual or b in linksets.get(int(c),set()))]
            if cs:valid.append((b,cs))
        if valid:choices[i]=valid
    if not choices:raise ValueError("No compatible neighbor-displacement triples")
    anchors=list(choices);rng=np.random.default_rng(seed);seen=set();result=[]
    for _ in range(max(1000,100*count)):
        a=int(rng.choice(anchors))
        pairs=choices[a];b,cs=pairs[int(rng.integers(len(pairs)))]
        c=int(rng.choice(cs));scale=float(rng.choice(scales))
        key=(a,b,c,scale)
        if key in seen:continue
        seen.add(key)
        delta=scale*(q[c]-q[b]);raw=q[a]+delta
        size=float(np.linalg.norm(delta))
        if size<=1e-12:continue
        value=raw if projector is None else projector(raw.copy())
        if value is None:continue
        value=np.asarray(value,dtype=np.float32)
        if value.shape!=q[a].shape or not np.isfinite(value).all():
            raise ValueError("Condition projector must produce one finite condition vector")
        distortion=float(np.linalg.norm(value-raw)/size)
        if np.array_equal(value,q[a]):continue
        result.append(ConditionDisplacement(a,b,c,scale,value,distortion))
        if len(result)==count:break
    if not result:raise ValueError("No displacement met the projection constraints")
    return result
