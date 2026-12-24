"""Opt-in exact pair tuple caching and graph-only aggregate-count ablation."""
from __future__ import annotations
import argparse,json,time,tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits
from scipy.sparse import csr_matrix
from conditional_node_field_graph_generator.nsppk_features import (fast_graph_transform,fast_local_and_root_rows,
    clear_hash_caches,hash_cache_info)
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,typed_graph
from conditional_node_field_graph_generator.experiments.benchmark_molecular_incremental_scaling import nci_cases,valid_moves
from conditional_node_field_graph_generator.experiments.benchmark_molecular_feature_scaling import sparse_max_abs,dense_max_abs


def evaluate(ev,case,a,task,method):
    g=typed_graph(case.atoms,a)
    if task=='graph_only':
        return (fast_graph_transform([g],ev.raw.graph_kernel,pair_batch=method=='pair_batch',
                    aggregate_graph=method=='aggregate_only'),)
    k=ev.raw.node_kernel
    if method=='current_fast':z,q=k.transform_with_graph([g]);z=z[0]
    else:
        local,roots=fast_local_and_root_rows([g],pair_batch=True)
        z=k.project(local[0],roots[0]);q=csr_matrix(roots[0].sum(axis=0))
    return q,ev.node_scaler.transform(z.toarray()).astype(np.float32)


def compare_outputs(a,b):
    errors=[sparse_max_abs(x,y) if hasattr(x,'tocsr') else dense_max_abs(x,y) for x,y in zip(a,b)]
    if any(errors):raise AssertionError(errors)
    return max(errors)


def methods(task):return ('current_fast','aggregate_only','pair_batch') if task=='graph_only' else ('current_fast','pair_batch')


def time_one(ev,c,a,task,method):
    t=time.perf_counter_ns();x=evaluate(ev,c,a,task,method);return (time.perf_counter_ns()-t)*1e-6,x


def benchmark(cohort,source,out,seed=914):
    out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed)
    m=read_json_gz(cohort)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    zinc=[(parse_large(row['smiles'],max_size=128),row['bin']) for row in m['target_metadata']]
    nci=nci_cases();datasets={'ZINC heldout':zinc,'NCI first-5K':nci}
    for task in ('graph_only','graph_and_nodes'):
        for method in methods(task):evaluate(ev,zinc[0][0],zinc[0][0].adjacency,task,method)
    rows=[];cache_stats={};started=time.perf_counter()
    with threadpool_limits(limits=1):
        # Independent real graphs, cold and stream memoization; separate cache
        # for every method, randomized method order across tasks/repetitions.
        for dataset,cases in datasets.items():
            for task in ('graph_only','graph_and_nodes'):
                for cache in ('cold','stream'):
                    for rep in range(2):
                        order=rng.permutation(len(cases));timings={};values={}
                        for method in rng.permutation(methods(task)):
                            clear_hash_caches();times=[];outs=[]
                            for j in order:
                                if cache=='cold':clear_hash_caches()
                                c,b=cases[j];ms,value=time_one(ev,c,c.adjacency,task,method)
                                times.append(ms);outs.append(value)
                            timings[method]=times;values[method]=outs
                            cache_stats[f'{dataset}:{task}:{cache}:{rep}:{method}']=hash_cache_info()
                        for i,j in enumerate(order):
                            c,b=cases[j]
                            for method,ts in timings.items():
                                err=compare_outputs(values['current_fast'][i],values[method][i])
                                rows.append(dict(dataset=dataset,size_bin=b,smiles=c.smiles,atoms=len(c.atoms),
                                    task=task,cache=cache,rep=rep,method=method,latency_ms=ts[i],max_abs_difference=err,
                                    anchor_id=-1,candidate=-1))
                    print('independent',dataset,task,cache,flush=True)
        # Search-like warm streams of actual chemistry-valid edited graphs.
        # Anchor feature extraction is included as candidate=-1; subsequently
        # score two batches of edits (direct then a second beam state).
        anchors=[]
        for dataset,cases in datasets.items():
            groups={}
            for c,b in cases:groups.setdefault(b,[]).append(c)
            for b,cs in groups.items():
                for j in rng.choice(len(cs),min(4,len(cs)),replace=False):anchors.append((dataset,b,cs[j]))
        for aid,(dataset,b,c) in enumerate(anchors):
            a=c.adjacency;exclude={a.tobytes()}
            first=valid_moves(c,a,8,seed+aid*100,exclude)
            second=valid_moves(c,first[0],16-len(first),seed+aid*100+1,exclude) if first else []
            batch=[a]+first+second
            for task in ('graph_only','graph_and_nodes'):
                timings={};values={}
                for method in rng.permutation(methods(task)):
                    clear_hash_caches();times=[];outs=[]
                    for g in batch:
                        ms,value=time_one(ev,c,g,task,method);times.append(ms);outs.append(value)
                    timings[method]=times;values[method]=outs
                    cache_stats[f'candidate:{aid}:{task}:{method}']=hash_cache_info()
                for i in range(len(batch)):
                    for method,ts in timings.items():
                        err=compare_outputs(values['current_fast'][i],values[method][i])
                        rows.append(dict(dataset=dataset,size_bin=b,smiles=c.smiles,atoms=len(c.atoms),
                            task=task,cache='search_stream',rep=0,method=method,latency_ms=ts[i],max_abs_difference=err,
                            anchor_id=aid,candidate=i-1))
            if (aid+1)%8==0:print(f'candidate anchors {aid+1}/{len(anchors)}',flush=True)
        # Separate memory check on the largest available real NCI anchor.
        # tracemalloc captures Python-tracked allocations, not RSS or device memory.
        memory=[];c=max([c for c,_ in nci]+[c for c,_ in zinc],key=lambda c:len(c.atoms));a=c.adjacency
        exclude={a.tobytes()};batch=[a]+valid_moves(c,a,16,seed,exclude)
        for task in ('graph_only','graph_and_nodes'):
            for method in methods(task):
                clear_hash_caches();tracemalloc.start()
                for g in batch:evaluate(ev,c,g,task,method)
                current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                memory.append(dict(task=task,method=method,atoms=len(c.atoms),requests=len(batch),
                    python_current_MiB=current/2**20,python_peak_MiB=peak/2**20,
                    pair_cache_size=hash_cache_info()['_root_pair_codes']['currsize'],
                    pair_cache_capacity=hash_cache_info()['_root_pair_codes']['maxsize']))
    df=pd.DataFrame(rows);df.to_csv(out/'pair_batch_timings.csv',index=False)
    pd.DataFrame(memory).to_csv(out/'pair_batch_memory.csv',index=False)
    # Collapse repeated independent-molecule timings per molecule; candidates
    # are separate requests, not independent molecules for inference claims.
    d=df.groupby(['dataset','size_bin','smiles','atoms','task','cache','method','anchor_id','candidate'],as_index=False).agg(
        latency_ms=('latency_ms','median'),max_abs_difference=('max_abs_difference','max'))
    s=d.groupby(['dataset','size_bin','task','cache','method'],as_index=False).agg(
        requests=('latency_ms','size'),mean_atoms=('atoms','mean'),mean_ms=('latency_ms','mean'),
        median_ms=('latency_ms','median'),total_ms=('latency_ms','sum'),max_abs_difference=('max_abs_difference','max'))
    base=s[s.method=='current_fast'].drop(columns=['method','requests','mean_atoms','median_ms','max_abs_difference']).rename(columns={'mean_ms':'current_mean_ms','total_ms':'current_total_ms'})
    s=s.merge(base,on=['dataset','size_bin','task','cache']);s['additional_speedup']=s.current_total_ms/s.total_ms
    s.to_csv(out/'pair_batch_summary.csv',index=False)
    t=s.groupby(['dataset','task','cache','method'],as_index=False).agg(requests=('requests','sum'),total_ms=('total_ms','sum'),current_total_ms=('current_total_ms','sum'))
    t['additional_speedup']=t.current_total_ms/t.total_ms;t.to_csv(out/'pair_batch_total.csv',index=False)
    meta=dict(rows=len(df),seed=seed,real_molecules={k:len(v) for k,v in datasets.items()},anchors=len(anchors),
        max_abs_difference=float(df.max_abs_difference.max()),all_features_equal=True,cache_stats=cache_stats,
        elapsed_seconds=time.perf_counter()-started,memory_note='Separate tracemalloc Python-tracked peak, not native RSS or device memory.')
    (out/'pair_batch_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(t.round(4).to_string(index=False),flush=True);print(pd.DataFrame(memory).round(3).to_string(index=False),flush=True)
    print('COMPLETE pair batching',len(df),'measured outcomes',meta['elapsed_seconds'],'seconds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,default=Path('.artifacts/molecular_size_scaling/cohort.json.gz'))
    p.add_argument('--source',type=Path,default=Path('.artifacts/molecular_nsppk_additive_fresh_16k'))
    p.add_argument('--out',type=Path,default=Path('.artifacts/molecular_size_scaling/features'))
    p.add_argument('--seed',type=int,default=914);a=p.parse_args();benchmark(a.cohort,a.source,a.out,a.seed)
