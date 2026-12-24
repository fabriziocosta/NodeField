"""Measure exact NSPPK feature extraction on real, size-stratified molecules.

Reference and optimized calls use the same saved (16k-trained) projections.
The training-style path emits the actual local/root feature rows and projected
node data; the generation-style path emits the exact graph descriptor and
projected node rows. No model is retrained, and no reconstruction quality
claim is inferred from timing. All values are compared to the original NSPPK.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits

from conditional_node_field_graph_generator.nsppk_features import (
    fast_graph_transform, clear_hash_caches, hash_cache_info, local_sigma_mode)
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz, typed_graph


def sparse_max_abs(a,b):
    d=(a-b).tocsr()
    return float(np.max(np.abs(d.data),initial=0.))


def dense_max_abs(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0.))


def pair_reference_feature_data(kernel,graph):
    local=kernel.local_kernel.transform([graph])[0]
    roots=kernel.root_kernel.reference_transform([graph])[0]
    return local,roots


def pair_fast_feature_data(kernel,graph):
    local,roots=kernel.raw_local_and_root_rows([graph])
    return local[0],roots[0]


def training_data(ev,graph,fast):
    k=ev.raw.node_kernel
    local,roots=(pair_fast_feature_data(k,graph) if fast else pair_reference_feature_data(k,graph))
    return local,roots,csr_matrix(roots.sum(axis=0)),ev.node_scaler.transform(k.project(local,roots).toarray()).astype(np.float32)


def reconstruction_features(ev,graph,fast):
    k=ev.raw.node_kernel;gk=ev.raw.graph_kernel
    if fast:
        z,q=k.transform_with_graph([graph])
    else:
        z=k.reference_transform([graph]);q=gk.transform([graph])
    return q,ev.node_scaler.transform(z[0].toarray()).astype(np.float32)


def graph_features(ev,graph,fast):
    gk=ev.raw.graph_kernel
    return (fast_graph_transform([graph],gk,aggregate_graph=False) if fast else gk.transform([graph])),


def graph_features_v2(ev,graph,fast):
    gk=ev.raw.graph_kernel
    return (fast_graph_transform([graph],gk,aggregate_graph=True) if fast else gk.transform([graph])),


def time_one(f,ev,case,fast):
    start=time.perf_counter_ns()
    g=typed_graph(case.atoms,case.adjacency)
    x=f(ev,g,fast)
    return (time.perf_counter_ns()-start)*1e-6,x


def benchmark(cohort,source,out,repeats=2,train_per_bin=64,seed=914,graph_version="v1",graph_only=False):
    out.mkdir(parents=True,exist_ok=True)
    m=read_json_gz(cohort)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    rng=np.random.default_rng(seed)
    target_entries=[(r['smiles'],r['bin']) for r in m['target_metadata']]
    train_entries=[]
    if train_per_bin and not graph_only and 'train' in m:
        groups={k:[] for k in m['bins']}
        for s,info in zip(m['train'],m['train_metadata']):groups[info['bin']].append(s)
        for k,smiles_list in groups.items():
            idx=rng.choice(len(smiles_list),min(train_per_bin,len(smiles_list)),replace=False)
            train_entries.extend((smiles_list[j],k) for j in idx)
    cases={}
    for split,entries in [('heldout',target_entries),('training',train_entries)]:
        cases[split]=[(parse_large(s,max_size=100),size_bin) for s,size_bin in entries]
        assert all(c is not None for c,_ in cases[split])
    print('Local node schema:',local_sigma_mode(),'heldout',len(cases['heldout']),'training',len(cases['training']),flush=True)
    # Warm package import, sparse format machinery and matrix multiplication
    # outside timed calls. Clear deterministic caches before the benchmark.
    gfunc=graph_features if graph_version=='v1' else graph_features_v2
    for f in ((gfunc,) if graph_only else (gfunc,reconstruction_features,training_data)):
        for fast in (False,True):time_one(f,ev,cases['heldout'][0][0],fast)
    records=[];caches={}
    schedules=[('graph_only','heldout',gfunc,repeats,'stream'),
               ('graph_and_nodes','heldout',reconstruction_features,repeats,'stream'),
               ('data_preparation','heldout',training_data,repeats,'stream'),
               ('graph_only','heldout',gfunc,1,'cold'),
               ('graph_and_nodes','heldout',reconstruction_features,1,'cold')]
    if graph_only:schedules=[r for r in schedules if r[0]=='graph_only']
    if cases['training']:
        schedules.append(('data_preparation','training',training_data,1,'stream'))
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        for name,split,f,nrep,cache in schedules:
            entries=cases[split];start_mode=time.perf_counter()
            for rep in range(nrep):
                clear_hash_caches()
                for j in rng.permutation(len(entries)):
                    case,bin_=entries[j]
                    if cache=='cold':clear_hash_caches()
                    timings={};values={}
                    # Alternate order within each pair to control for local
                    # CPU load. Reference calls never touch the fast caches.
                    for fast in ([False,True] if rng.integers(2) else [True,False]):
                        timings[fast],values[fast]=time_one(f,ev,case,fast)
                    errors=[sparse_max_abs(a,b) if hasattr(a,'tocsr') else dense_max_abs(a,b)
                            for a,b in zip(values[False],values[True])]
                    if any(errors):
                        raise AssertionError(f'Feature mismatch on {case.smiles}: {name} {errors}')
                    records.append(dict(task=name,split=split,cache=cache,rep=rep,smiles=case.smiles,
                        size_bin=bin_,atoms=len(case.atoms),edges=int((case.adjacency>0).sum()//2),
                        reference_ms=timings[False],optimized_ms=timings[True],
                        max_abs_difference=max(errors),speedup=timings[False]/max(timings[True],1e-12)))
                caches[f'{name}:{split}:{cache}:{rep}']=hash_cache_info()
            print(f'{name} {split} {cache} {nrep} rep(s) {time.perf_counter()-start_mode:.1f}s',flush=True)
            pd.DataFrame(records).to_csv(out/'feature_timings.csv',index=False)
    df=pd.DataFrame(records)
    # Aggregate the repeated timings per molecule first. Bins contain distinct
    # molecules, not pseudo-replicated measurements.
    per_graph=df.groupby(['task','split','cache','size_bin','atoms','smiles'],as_index=False).agg(
        reference_ms=('reference_ms','median'),optimized_ms=('optimized_ms','median'),
        max_abs_difference=('max_abs_difference','max'))
    groups=per_graph.groupby(['task','split','cache','size_bin'],sort=False)
    summary=groups.agg(molecules=('smiles','size'),mean_atoms=('atoms','mean'),
        reference_mean_ms=('reference_ms','mean'),optimized_mean_ms=('optimized_ms','mean'),
        reference_median_ms=('reference_ms','median'),optimized_median_ms=('optimized_ms','median'),
        reference_p90_ms=('reference_ms',lambda x:float(np.quantile(x,.90))),
        optimized_p90_ms=('optimized_ms',lambda x:float(np.quantile(x,.90))),
        max_abs_difference=('max_abs_difference','max')).reset_index()
    summary['speedup_mean']=summary.reference_mean_ms/summary.optimized_mean_ms
    summary['speedup_median']=summary.reference_median_ms/summary.optimized_median_ms
    summary.to_csv(out/'feature_summary.csv',index=False)
    print(summary[['task','split','cache','size_bin','molecules','mean_atoms','reference_mean_ms','optimized_mean_ms','speedup_mean']].round(3).to_string(index=False),flush=True)
    total=per_graph.groupby(['task','split','cache'],as_index=False).agg(
        molecules=('smiles','size'),reference_total_ms=('reference_ms','sum'),optimized_total_ms=('optimized_ms','sum'))
    total['speedup']=total.reference_total_ms/total.optimized_total_ms
    total.to_csv(out/'feature_total.csv',index=False)
    slopes=[]
    for keys,g in summary.groupby(['task','split','cache']):
        slope=lambda name:float(np.polyfit(np.log(g.mean_atoms),np.log(g[name]),1)[0])
        small=g.loc[g.mean_atoms.idxmin()];large=g.loc[g.mean_atoms.idxmax()]
        slopes.append(dict(task=keys[0],split=keys[1],cache=keys[2],
            reference_size_exponent=slope('reference_mean_ms'),optimized_size_exponent=slope('optimized_mean_ms'),
            largest_over_smallest_reference=large.reference_mean_ms/small.reference_mean_ms,
            largest_over_smallest_optimized=large.optimized_mean_ms/small.optimized_mean_ms,
            largest_over_smallest_atoms=large.mean_atoms/small.mean_atoms))
    pd.DataFrame(slopes).to_csv(out/'feature_size_exponents.csv',index=False)
    meta=dict(cohort=str(cohort),source=str(source),seed=seed,repeats=repeats,train_per_bin=train_per_bin,graph_version=graph_version,graph_only=graph_only,
        device='CPU',threadpool_threads=1,process_cpu_count=os.cpu_count(),machine=platform.machine(),
        platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
        git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        local_schema=local_sigma_mode(),max_abs_difference=float(df.max_abs_difference.max()),
        all_features_equal=True,elapsed_seconds=time.perf_counter()-started,hash_caches=caches,
        rows=len(df),notes='Timing includes same typed NetworkX graph construction and saved node projection; direct baseline uses original NSPPK. Stream cache is bounded hash memoization only, not cached whole graphs. Cold cache resets memoization for each distinct molecule.')
    (out/'feature_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('COMPLETE exact feature scaling',len(df),'timed pairs;',meta['elapsed_seconds'],'seconds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,default=Path('.artifacts/molecular_size_scaling/cohort.json.gz'))
    p.add_argument('--source',type=Path,default=Path('.artifacts/molecular_nsppk_additive_fresh_16k'))
    p.add_argument('--out',type=Path,default=Path('.artifacts/molecular_size_scaling/features'))
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--train-per-bin',type=int,default=64)
    p.add_argument('--seed',type=int,default=914);p.add_argument('--graph-version',choices=('v1','v2'),default='v1')
    p.add_argument('--graph-only',action='store_true')
    a=p.parse_args();benchmark(a.cohort,a.source,a.out,a.repeats,a.train_per_bin,a.seed,a.graph_version,a.graph_only)
