"""Pick candidate molecules using only the supplied NSPPK descriptor.

This measures single-draw performance versus bounded candidate selection.
Selection never uses actual held-out identity, fingerprint similarity, or
any property not available during generation. Invalid and non-novel
candidates can be excluded; failed requests remain in the denominator.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def select(rows,variants,draws,*,method="graph_raw_only_feasibility",novel_only=False):
    """Use the same specified number of draws for a predefined model portfolio."""
    r=rows[(rows.variant.isin(variants))&(rows.draw<draws)&(rows.method==method)].copy()
    if r.empty:raise ValueError("No candidates match the requested portfolio.")
    # Exactly the explicit raw NSPPK + feasibility objective used for
    # graph-only local re-encoding (lower is better).
    r["selection_score"]=2*r.raw_relative_l2**2+.25*r.violations/r.realized_n
    chosen=[]
    for (_,target),g in r.groupby(["train_size","target_id"]):
        usable=g[g.valid]
        if novel_only:usable=usable[usable.novel.eq(True)]
        if len(usable):chosen.append(usable.sort_values(["selection_score","variant","draw"]).iloc[0])
        else:
            # A placeholder represents the whole failed request, not a
            # fabricated molecule or a dropped denominator.
            fail=g.iloc[0].copy();fail["valid"]=False
            fail["graph_cosine"]=np.nan;fail["raw_relative_l2"]=np.nan;fail["novel"]=False
            chosen.append(fail)
    return pd.DataFrame(chosen)

def summary(rows,portfolios,draws_values=(1,2),method="graph_raw_only_feasibility"):
    out=[]
    for name,variants in portfolios.items():
        for draws in draws_values:
            for novel_only in (False,True):
                g=select(rows,variants,draws,method=method,novel_only=novel_only);v=g[g.valid]
                out.append(dict(portfolio=name,candidates=len(variants)*draws,novel_only=novel_only,
                    requests=len(g),valid_count=len(v),all_cosine=g.graph_cosine.fillna(0).mean(),
                    raw_l2_valid=v.raw_relative_l2.mean(),novel_all=g.novel.eq(True).mean(),
                    violations_valid=v.violations.mean(),choice_counts=v.variant.value_counts().to_dict()))
    return pd.DataFrame(out)
