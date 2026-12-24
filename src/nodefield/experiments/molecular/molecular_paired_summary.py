"""Paired uncertainty by held-out conditioning vector (or entire arc)."""
from __future__ import annotations
import numpy as np
import pandas as pd

def paired_difference(a,b,*,keys,group,metrics,seed=914,resamples=3000):
    """B minus A, averaging within query before bootstrapping independent groups.

    Keep all valid/invalid cosine (bad requests are zero). For error metrics
    undefined on invalid outputs, use only paired valid observations and
    explicitly show the number retained. For arc trajectories, group by arc,
    not by correlated time points, so repeated draws are not pseudo-replicates.
    """
    if a.duplicated(keys).any() or b.duplicated(keys).any():raise ValueError("Nonunique paired keys")
    rows=[]
    for metric in metrics:
        x=a[keys+[metric]].merge(b[keys+[metric]],on=keys,suffixes=("_a","_b"),validate="one_to_one")
        if metric in ("graph_cosine","cosine"):
            x[[metric+"_a",metric+"_b"]]=x[[metric+"_a",metric+"_b"]].fillna(0)
        elif metric in ("valid","novel","count_exact"):
            x[[metric+"_a",metric+"_b"]]=x[[metric+"_a",metric+"_b"]].astype(float)
        x=x.dropna(subset=[metric+"_a",metric+"_b"])
        x["delta"]=x[metric+"_b"].astype(float)-x[metric+"_a"].astype(float)
        g=x.groupby(group).delta.mean().to_numpy()
        if not len(g):continue
        rng=np.random.default_rng(seed);boot=g[rng.integers(len(g),size=(resamples,len(g)))].mean(1)
        lo,hi=np.percentile(boot,[2.5,97.5])
        rows.append(dict(metric=metric,paired_rows=len(x),independent_groups=len(g),mean_change=float(g.mean()),lo95=float(lo),hi95=float(hi)))
    return pd.DataFrame(rows)
