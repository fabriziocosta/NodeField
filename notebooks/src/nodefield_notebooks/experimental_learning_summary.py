"""Summarize completed matched arms without treating draws as independent queries."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def query_metrics(folder, domain):
    rows = pd.read_csv(folder / "draws.csv")
    q = rows.groupby("query", sort=True)
    error = "relative_l2" if domain == "molecular" else "structural_error"
    valid = "valid" if domain == "molecular" else "exact"
    out = pd.DataFrame(dict(
        mean_error=q[error].mean(), best_error=q[error].min(),
        decoded=q.decoded.mean(), feasible=q.feasible.mean(),
        violations=q.violations.mean(), valid=q[valid].mean(),
        any_valid=q[valid].max(), exact=q.exact_typed.max(),
    ))
    if "quality_error" in rows:
        out["quality_error"] = q.quality_error.mean()
    div = pd.read_csv(folder / "diversity.csv").set_index("query")
    return out.join(div[["unique_typed", "unique_feasible_typed"]]).astype(float)


def paired(values, *, groups=None, seed=28734, n_boot=5000):
    """Bootstrap held-out conditions, not draws or repeated condition instances.

    For repeated artificial conditions, average their paired differences first.
    """
    if groups is not None:
        values = values.groupby(groups.reindex(values.index)).mean()
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, delta=np.nan, lo=np.nan, hi=np.nan)
    rng = np.random.default_rng(seed)
    sampled = x[rng.integers(0, len(x), size=(n_boot,len(x)))].mean(axis=1)
    lo,hi = np.quantile(sampled,[.025,.975])
    return dict(n=len(x), delta=float(x.mean()), lo=float(lo),hi=float(hi))


def summarize(root):
    root=Path(root)
    summaries=[]; contrasts=[]
    for domain in ("molecular","artificial"):
        for seedpath in sorted((root/domain).glob("seed_*")):
            seed=int(seedpath.name.split("_")[1]); arms={}
            group_path = seedpath/"query_groups.csv"
            groups = pd.read_csv(group_path).set_index("query")["group"] if group_path.exists() else None
            for f in (0,1):
                for stage in ("anchor","no_preference","preference","matched_imitation"):
                    path=seedpath/f"feasibility_{f}"/stage
                    if not (path/"complete.json").exists(): continue
                    meta=json.loads((path/"complete.json").read_text())
                    m=query_metrics(path,domain)
                    arms[f,stage]=m
                    summaries.append(dict(domain=domain,seed=seed,feasibility_learning=f,
                        arm=stage,queries=len(m),draws=meta["draws"],**m.mean().to_dict(),
                        training_seconds=sum(meta["training_times"].values()),
                        evaluation_seconds=meta["evaluation_seconds"]))
            pairs=[]
            for stage in ("anchor","no_preference","preference","matched_imitation"):
                pairs.append((f"feasibility_on_minus_off/{stage}",(1,stage),(0,stage)))
            for f in (0,1):
                for control in ("no_preference","matched_imitation"):
                    pairs.append((f"preference_minus_{control}/f={f}",(f,"preference"),(f,control)))
            for name,a,b in pairs:
                if a not in arms or b not in arms:continue
                d=arms[a]-arms[b]
                for metric in d:
                    contrasts.append(dict(domain=domain,seed=seed,contrast=name,metric=metric,**paired(d[metric],groups=groups)))
            for control in ("no_preference","matched_imitation"):
                if all((f,s) in arms for f in (0,1) for s in ("preference",control)):
                    d=(arms[1,"preference"]-arms[1,control])-(arms[0,"preference"]-arms[0,control])
                    for metric in d:
                        contrasts.append(dict(domain=domain,seed=seed,contrast=f"interaction_vs_{control}",metric=metric,**paired(d[metric],groups=groups)))
    return pd.DataFrame(summaries),pd.DataFrame(contrasts)


def main():
    p=argparse.ArgumentParser();p.add_argument("root");args=p.parse_args()
    root=Path(args.root)
    s,c=summarize(root)
    s.to_csv(root/"summary.csv",index=False)
    c.to_csv(root/"contrasts.csv",index=False)
    if len(s): print(s.round(4).to_string(index=False))
    if len(c): print(c[c.metric.isin(("best_error","valid","feasible","violations"))].round(4).to_string(index=False))

if __name__=="__main__": main()
