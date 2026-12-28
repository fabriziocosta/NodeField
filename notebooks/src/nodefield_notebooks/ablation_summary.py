"""Aggregate completed ablation arms without treating missing returns as successes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def metric_column(domain):
    return "relative_l2" if domain == "molecular" else "structural_error"


def _csv(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _mean(frame, name):
    return float(frame[name].mean()) if name in frame and not frame.empty else np.nan


def _best(frame, metric):
    return frame.groupby("query")[metric].min() if metric in frame else pd.Series(dtype=float)


def paired_best_difference(baseline, arm, *, seed=28405, resamples=2000):
    """Bootstrap whole matched queries; missing queries are reported, never imputed."""
    delta = (arm-baseline).dropna().to_numpy(dtype=float)
    if not len(delta):
        return dict(paired_queries=0, delta_best=np.nan, ci_low=np.nan, ci_high=np.nan)
    rng=np.random.default_rng(seed)
    boot=delta[rng.integers(len(delta),size=(resamples,len(delta)))].mean(1)
    low,high=np.quantile(boot,[.025,.975])
    return dict(paired_queries=len(delta),delta_best=float(delta.mean()),ci_low=float(low),ci_high=float(high))


def summarize(root):
    root=Path(root); rows=[];best={}
    for path in sorted(root.rglob("complete.json")):
        folder=path.parent
        if not (folder/"draws.csv").exists():
            continue
        meta=json.loads(path.read_text())
        phase="inference" if (folder/"queries.csv").exists() else "training"
        domain=meta["domain"]
        metric=metric_column("molecular" if domain=="molecular" else "artificial")
        draws=_csv(folder/"draws.csv")
        qs=_csv(folder/"queries.csv") if phase=="inference" else None
        seed=meta.get("seed",0)
        key=(phase,domain,seed,meta["arm"])
        b=_best(draws,metric);best[key]=b
        row=dict(phase=phase,domain=domain,seed=seed,arm=meta["arm"],queries=meta["queries"],
                 draws=len(draws),covered_queries=len(b),metric=metric,
                 mean_error=_mean(draws,metric),best_error=float(b.mean()),
                 support_rate=_mean(draws,"feasible"),mean_violations=_mean(draws,"violations"),
                 independent_validity=_mean(draws,"valid" if domain=="molecular" else "exact"),
                 exact_typed=_mean(draws,"exact_typed"))
        if phase=="inference":
            row.update(seconds=float(qs.elapsed.sum()),requested=int(qs.requested.sum()),
                       returned=int(qs.returned.sum()),coverage=float((qs.returned>0).mean()),
                       fill_rate=float(qs.returned.sum()/qs.requested.sum()),
                       scored_edits=int(qs.repair_evaluations.sum()+qs.refinement_evaluations.sum()),
                       attempts=int(qs.attempts.sum()),refined=int(qs.refined.sum()),
                       scorer_error=_mean(draws,"error"),distinct_returned=(int(qs.distinct_returned.sum()) if "distinct_returned" in qs else
                                          int(qs.returned.sum()) if meta.get("overrides",{}).get("deduplicate",True) else np.nan))
        else:
            div=_csv(folder/"diversity.csv")
            row.update(seconds=meta["training_seconds"],mean_distinct=_mean(div,"unique_typed"))
        rows.append(row)
    frame=pd.DataFrame(rows)
    if frame.empty:return frame
    for i,r in frame.iterrows():
        key=(r.phase,r.domain,r.seed,r.arm)
        baseline_domain="artificial" if r.domain=="artificial_clean" else r.domain
        baseline=best.get((r.phase,baseline_domain,r.seed,"full"),pd.Series(dtype=float))
        for name,v in paired_best_difference(baseline,best[key]).items():frame.loc[i,name]=v
    # Pareto frontier for inference in error, wall time, fill and actual support.
    frame["pareto"]=False
    inf=frame[frame.phase=="inference"]
    for _,group in inf.groupby(["domain","seed"]):
        values=group[["best_error","seconds","fill_rate","support_rate"]].to_numpy(copy=True)
        values[:,2:]*=-1
        for j,ix in enumerate(group.index):
            if np.isfinite(values[j]).all():
                frame.loc[ix,"pareto"]=not bool(np.any(np.all(values<=values[j],axis=1)&np.any(values<values[j],axis=1)))
    return frame


def pooled_inference(root):
    """Combine only arms with the same disjoint cohorts, preserving query identities."""
    groups={}
    for path in Path(root).rglob("complete.json"):
        folder=path.parent
        if not (folder/"queries.csv").exists() or not (folder/"draws.csv").exists():
            continue
        meta=json.loads(path.read_text())
        key=(meta["domain"],meta["arm"])
        off=int(meta.get("query_offset",0))
        q=_csv(folder/"queries.csv").assign(query=lambda x:x["query"]+off)
        d=_csv(folder/"draws.csv")
        if "query" in d:
            d=d.assign(query=lambda x:x["query"]+off)
        cohorts=groups.setdefault(key,{})
        if off in cohorts:
            raise ValueError(f"Duplicate completed inference cohort: {key}, offset {off}")
        cohorts[off]=(q,d)
    rows=[]
    for (domain,arm),cohorts in sorted(groups.items()):
        full=groups.get((domain,"full"),{})
        if len(cohorts)<2 or set(cohorts)!=set(full):
            continue
        qs=pd.concat([q for q,_ in cohorts.values()],ignore_index=True)
        d=pd.concat([d for _,d in cohorts.values()],ignore_index=True)
        b=pd.concat([d for _,d in full.values()],ignore_index=True)
        if qs["query"].duplicated().any():
            raise ValueError(f"Overlapping query cohorts for {domain}/{arm}")
        metric=metric_column(domain)
        best=_best(d,metric)
        row=dict(domain=domain,arm=arm,queries=len(qs),requested=int(qs.requested.sum()),
                 returned=int(qs.returned.sum()),covered=int((qs.returned>0).sum()),
                 best_error=float(best.mean()),support_rate=_mean(d,"feasible"),
                 independent_validity=_mean(d,"valid" if domain=="molecular" else "exact"),
                 scored_edits=int(qs.repair_evaluations.sum()+qs.refinement_evaluations.sum()),
                 seconds=float(qs.elapsed.sum()),**paired_best_difference(_best(b,metric),best))
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(frame, columns):
    if frame.empty:return "_No completed arms._"
    data=frame[columns]
    def fmt(x):
        if pd.isna(x):return "—"
        if isinstance(x,(float,np.floating)):return f"{x:.4g}"
        return str(x)
    return "| "+" | ".join(columns)+" |\n| "+" | ".join(["---"]*len(columns))+" |\n"+"\n".join(
        "| "+" | ".join(map(fmt,row))+" |" for row in data.itertuples(index=False,name=None))


def report(frame, pooled=None):
    blocks=["# Component ablation: matched exploratory results",
            "Only completed arms are included. This is a bounded pilot, not a multi-seed scaling claim. "
            "The primary metrics are NSPPK relative L2 (molecules) and independent grammar error (artificial). "
            "Training measures raw draws; inference measures selected returns and separately reports coverage/fill. "
            "Mean best error is conditional on returned graphs. Paired differences are arm minus full over common queries; "
            "the bootstrap resamples queries, not training seeds. Pareto is computed over conditional best error, "
            "time, fill and support, and is descriptive only."]
    if frame.empty:return "\n\n".join(blocks)+"\n"
    for (phase,domain),g in frame.groupby(["phase","domain"],sort=False):
        blocks.append(f"## {phase.capitalize()}: {domain}")
        cols=["seed","arm","queries","draws","best_error","mean_error","support_rate","independent_validity","exact_typed","seconds","paired_queries","delta_best","ci_low","ci_high"]
        if phase=="inference":cols=["seed","arm","queries","returned","distinct_returned","fill_rate","coverage","best_error","support_rate","independent_validity","scored_edits","seconds","paired_queries","delta_best","ci_low","ci_high","pareto"]
        elif "mean_distinct" in g:cols.insert(9,"mean_distinct")
        blocks.append(markdown_table(g,cols))
    if pooled is not None and not pooled.empty:
        blocks.append("## Pooled disjoint inference confirmation")
        blocks.append("Only arms present in both disjoint query cohorts are pooled. "
                      "Counts include every query; error differences pair the common successful query IDs. "
                      "Elapsed times are descriptive because the cohorts ran under different CPU loads.")
        blocks.append(markdown_table(pooled,["domain","arm","queries","requested","returned","covered",
            "best_error","support_rate","independent_validity","scored_edits","seconds","paired_queries",
            "delta_best","ci_low","ci_high"]))
    return "\n\n".join(blocks)+"\n"


def main():
    p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("--report");args=p.parse_args()
    frame=summarize(args.root)
    frame.to_csv(Path(args.root)/"summary.csv",index=False)
    pooled=pooled_inference(args.root)
    pooled.to_csv(Path(args.root)/"pooled_inference.csv",index=False)
    text=report(frame,pooled)
    if args.report:Path(args.report).write_text(text)
    print(text)


if __name__=="__main__":main()
