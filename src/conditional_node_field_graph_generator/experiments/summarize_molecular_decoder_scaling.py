"""Paired query-level uncertainty for computational and decoder ablations."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def bootstrap(values, fn=np.mean, seed=914, reps=5000):
    values=np.asarray(values,float)
    if not len(values):return (np.nan,np.nan,np.nan)
    rng=np.random.default_rng(seed);ix=rng.integers(len(values),size=(reps,len(values)))
    estimates=np.apply_along_axis(fn,1,values[ix])
    return (float(fn(values)),*map(float,np.quantile(estimates,[.025,.975])))


def search_summary(df, old, new):
    rows=[]
    for (source,stage),g in df.groupby(["source","stage"]):
        if stage=="typed_milp":continue
        keys=["size_bin","request"]
        m=g[g.method==old].merge(g[g.method==new],on=keys,suffixes=("_old","_new"),validate="one_to_one")
        for size,s in [("all",m),*m.groupby("size_bin",sort=False)]:
            est,lo,hi=bootstrap(s.seconds_old/s.seconds_new,np.median)
            rows.append(dict(source=source,stage=stage,size_bin=size,requests=len(s),n_mean=s.n_old.mean(),
                             ref_median_s=s.seconds_old.median(),opt_median_s=s.seconds_new.median(),
                             median_paired_speedup=est,lo95=lo,hi95=hi,
                             same_adjacency=int(s.reference_same_adjacency_new.sum()),
                             same_trace=int(s.reference_same_trace_new.sum()),
                             evaluated_old=s.evaluated_old.sum(),evaluated_new=s.evaluated_new.sum()))
    return pd.DataFrame(rows)


def initializer_summary(df,alternatives=("screened","constructive","constructive_then_milp")):
    keys=["size_bin","request"]
    ref=df[df.method=="all_pairs"]
    rows=[]
    for alt in alternatives:
        m=ref.merge(df[df.method==alt],on=keys,suffixes=("_ref","_alt"),validate="one_to_one")
        groups=[("all",m),("21+",m[m.n_ref>20]),("33+",m[m.n_ref>=33]),*m.groupby("size_bin",sort=False)]
        for size,g in groups:
            valid=g.final_valid_ref&g.final_valid_alt
            c=g.final_cosine_alt.fillna(0)-g.final_cosine_ref.fillna(0)
            raw=g.loc[valid,"final_raw_l2_alt"]-g.loc[valid,"final_raw_l2_ref"]
            cos,cl,ch=bootstrap(c);l2,ll,lh=bootstrap(raw)
            spe,sl,sh=bootstrap(g.decode_seconds_ref/g.decode_seconds_alt,np.median)
            total,tl,th=bootstrap(g.total_seconds_ref/g.total_seconds_alt,np.median)
            vv,vl,vh=bootstrap(g.final_valid_alt.astype(float)-g.final_valid_ref.astype(float))
            rows.append(dict(method=alt,size_bin=size,requests=len(g),paired_valid=int(valid.sum()),
                             ref_valid=int(g.final_valid_ref.sum()),alt_valid=int(g.final_valid_alt.sum()),
                             ref_cosine_all=g.final_cosine_ref.fillna(0).mean(),alt_cosine_all=g.final_cosine_alt.fillna(0).mean(),
                             cosine_change=cos,cosine_lo95=cl,cosine_hi95=ch,
                             ref_raw_l2=g.loc[valid,"final_raw_l2_ref"].mean(),alt_raw_l2=g.loc[valid,"final_raw_l2_alt"].mean(),
                             raw_change=l2,raw_lo95=ll,raw_hi95=lh,
                             ref_median_decode_s=g.decode_seconds_ref.median(),alt_median_decode_s=g.decode_seconds_alt.median(),
                             median_decode_speedup=spe,decode_lo95=sl,decode_hi95=sh,
                             median_total_speedup=total,total_lo95=tl,total_hi95=th,
                             valid_rate_change=vv,valid_lo95=vl,valid_hi95=vh))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path(".artifacts/molecular_size_scaling/decoder"))
    a=p.parse_args();root=a.root
    search=search_summary(pd.read_csv(root/"measurements.csv"),"reference","optimized")
    search.to_csv(root/"paired_search_speedups.csv",index=False)
    init=initializer_summary(pd.read_csv(root/"constructive/measurements.csv"))
    init.to_csv(root/"constructive/paired_comparison.csv",index=False)
    print(search[search.size_bin=="all"].round(4).to_string(index=False))
    print(init[init.size_bin.isin(["all","21+","33+","37-38"])].round(4).to_string(index=False))
    if (root/"v2/measurements.csv").exists():
        x=pd.read_csv(root/"v2/measurements.csv")
        x["source"]="expanded_real_learned";x["reference_same_adjacency"]=x["adjacency_same"];x["reference_same_trace"]=x["trace_same"]
        v2=search_summary(x,"v1_generic_direct","v2_specialized")
        v2.to_csv(root/"v2/paired_speedups.csv",index=False)
        print(v2[v2.size_bin=="all"].round(4).to_string(index=False))

if __name__=="__main__":main()
