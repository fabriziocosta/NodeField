"""Exact anchored re-embedding on chemically valid local graph edits.

This component stress test uses actual ZINC held-out structures as starting
anchors (plus a separately labelled NCI extension to 122 heavy atoms). It
measures candidate encoding only, not generative quality. Both methods receive
the same fixed atom inventory and the same sequence of valid graph edits.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from rdkit import Chem, RDConfig, rdBase

from conditional_node_field_graph_generator.reencoding import RewireMoves, MoveContext
from conditional_node_field_graph_generator.experiments.benchmark_molecular_feature_scaling import graph_features,reconstruction_features,time_one,sparse_max_abs,dense_max_abs
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform, clear_hash_caches
from conditional_node_field_graph_generator.experiments.molecular_incremental_nsppk import IncrementalMolecularReembedding, affected_root_indices
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz, typed_graph, molecule


def valid_moves(c,anchor,count,seed,exclude):
    moves=RewireMoves(targeting=False,relabel_values=(1,2,3))
    n=len(c.atoms);ctx=MoveContext(np.zeros(n),np.random.default_rng(seed),max(512,64*count))
    out=[]
    for move in moves(anchor,ctx):
        a=move.apply(anchor)
        key=a.tobytes()
        if key in exclude:continue
        if molecule(c.atoms,a) is None:continue
        exclude.add(key);out.append(a)
        if len(out)>=count:break
    return out


def nci_cases():
    """Actual larger molecules in the RDKit-bundled NCI first-5K corpus."""
    path=Path(RDConfig.RDDataDir)/'NCI/first_5K.smi'
    if not path.is_file():return []
    entries={}
    with rdBase.BlockLogs():
        for line in path.read_text().splitlines():
            s=line.split()[0];m=Chem.MolFromSmiles(s)
            if m is None or m.GetNumAtoms()<39:continue
            c=parse_large(s,max_size=256)
            if c is None:continue
            n=len(c.atoms);bin_='39-48' if n<=48 else '49-64' if n<=64 else '65-95' if n<=95 else '96-128'
            entries[c.smiles]=(c,bin_)
    return list(entries.values())


def supplemental_full(ev,cases,out,seed):
    """Reference versus optimized beyond the historical ZINC max size."""
    if not cases:return
    rng=np.random.default_rng(seed);rows=[]
    for task,fn in [('graph_only',graph_features),('graph_and_nodes',reconstruction_features)]:
        clear_hash_caches()
        for j in rng.permutation(len(cases)):
            c,bin_=cases[j];values={};ms={}
            for fast in ([False,True] if rng.integers(2) else [True,False]):
                ms[fast],values[fast]=time_one(fn,ev,c,fast)
            errors=[sparse_max_abs(a,b) if hasattr(a,'tocsr') else dense_max_abs(a,b)
                    for a,b in zip(values[False],values[True])]
            assert not any(errors),(c.smiles,task,errors)
            rows.append(dict(task=task,dataset='NCI first-5K',size_bin=bin_,smiles=c.smiles,
                atoms=len(c.atoms),reference_ms=ms[False],optimized_ms=ms[True],max_abs_difference=max(errors)))
    df=pd.DataFrame(rows);df.to_csv(out/'large_feature_timings.csv',index=False)
    s=df.groupby(['task','dataset','size_bin'],as_index=False).agg(molecules=('smiles','size'),mean_atoms=('atoms','mean'),
        reference_mean_ms=('reference_ms','mean'),optimized_mean_ms=('optimized_ms','mean'),max_abs_difference=('max_abs_difference','max'))
    s['speedup_mean']=s.reference_mean_ms/s.optimized_mean_ms;s.to_csv(out/'large_feature_summary.csv',index=False)
    print('Larger NCI reference comparison\n',s.round(3).to_string(index=False),flush=True)


def benchmark(cohort,source,out,per_bin=4,nci_per_bin=4,candidate_count=16,seed=914):
    out.mkdir(parents=True,exist_ok=True)
    m=read_json_gz(cohort);rng=np.random.default_rng(seed)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    groups={k:[] for k in m['bins']}
    for row in m['target_metadata']:groups[row['bin']].append(row['smiles'])
    anchors=[]
    for bin_,smiles in groups.items():
        for i in rng.choice(len(smiles),min(per_bin,len(smiles)),replace=False):
            c=parse_large(smiles[i],max_size=100);anchors.append(('ZINC heldout',bin_,c))
    nci=nci_cases();supplemental_full(ev,nci,out,seed)
    groups={}
    for c,bin_ in nci:groups.setdefault(bin_,[]).append(c)
    for bin_,cases in groups.items():
        for i in rng.choice(len(cases),min(nci_per_bin,len(cases)),replace=False):
            anchors.append(('NCI first-5K',bin_,cases[i]))
    print('Candidate anchors:',len(anchors),flush=True)
    rows=[];setup=[];started=time.perf_counter()
    with threadpool_limits(limits=1):
        for aid,(dataset,bin_,c) in enumerate(anchors):
            n=len(c.atoms);a=c.adjacency
            exclude={a.tobytes()}
            first=valid_moves(c,a,candidate_count//2,seed+aid*100,exclude)
            second=valid_moves(c,first[0],candidate_count-len(first),seed+aid*100+1,exclude) if first else []
            candidates=first+second
            if not candidates:continue
            # Explicitly distinguish candidates derived from another beam state
            # from direct one-edit neighbors of the original anchor.
            batch=[(a,0) for a in first]+[(a,1) for a in second]
            for task,node in [('graph_only',None),('graph_and_nodes',ev.raw.node_kernel)]:
                times={};vals={};setups={};stats=[]
                # Same warm-up graph included for each implementation, then
                # independent memoization streams to avoid cross-arm cache reuse.
                for incremental in ([False,True] if rng.integers(2) else [True,False]):
                    clear_hash_caches();t=time.perf_counter_ns()
                    if incremental:
                        enc=IncrementalMolecularReembedding(c.atoms,a,ev.raw.graph_kernel,node)
                        op=enc.encode_one
                    else:
                        def op(b):
                            g=typed_graph(c.atoms,b)
                            if node is None:return None,fast_graph_transform([g],ev.raw.graph_kernel,aggregate_graph=False)
                            z,q=node.transform_with_graph([g]);return z[0],q
                        op(a)
                    setups[incremental]=(time.perf_counter_ns()-t)*1e-6
                    times[incremental]=[];vals[incremental]=[]
                    for cand,round_ in batch:
                        t=time.perf_counter_ns();values=op(cand);ms=(time.perf_counter_ns()-t)*1e-6
                        times[incremental].append(ms);vals[incremental].append(values)
                        if incremental:
                            stats.append(dict(enc.stats))
                for i,((cand,round_),s) in enumerate(zip(batch,stats)):
                    v0=vals[False][i];v1=vals[True][i]
                    errors=[sparse_max_abs(v0[1],v1[1])]
                    if node is not None:errors.append(sparse_max_abs(v0[0],v1[0]))
                    if any(errors):raise AssertionError((c.smiles,task,i,errors))
                    prev=stats[i-1] if i else {k:0 for k in s}
                    d={k:s[k]-prev[k] for k in s}
                    rows.append(dict(dataset=dataset,size_bin=bin_,anchor_id=aid,smiles=c.smiles,
                        atoms=n,task=task,round=round_,candidate=i,full_ms=times[False][i],
                        incremental_ms=times[True][i],max_abs_difference=max(errors),
                        affected_fraction=d['affected_roots']/n,recomputed_fraction=d['recomputed_roots']/n,
                        partial=bool(d['partial_requests']),full_fallback=bool(d['full_requests'])))
                setup.append(dict(dataset=dataset,size_bin=bin_,anchor_id=aid,atoms=n,task=task,
                    candidates=len(batch),full_setup_ms=setups[False],incremental_setup_ms=setups[True],
                    full_total_ms=setups[False]+sum(times[False]),incremental_total_ms=setups[True]+sum(times[True])))
            if (aid+1)%8==0:print(f'Anchors {aid+1}/{len(anchors)} elapsed {time.perf_counter()-started:.1f}s',flush=True)
    df=pd.DataFrame(rows);st=pd.DataFrame(setup)
    df.to_csv(out/'incremental_candidate_timings.csv',index=False);st.to_csv(out/'incremental_anchor_timings.csv',index=False)
    s=df.groupby(['dataset','size_bin','task'],as_index=False).agg(anchors=('anchor_id','nunique'),candidates=('candidate','size'),
        mean_atoms=('atoms','mean'),full_mean_ms=('full_ms','mean'),incremental_mean_ms=('incremental_ms','mean'),
        affected_fraction=('affected_fraction','mean'),partial_fraction=('partial','mean'),
        recomputed_fraction=('recomputed_fraction','mean'),max_abs_difference=('max_abs_difference','max'))
    s['speedup_mean']=s.full_mean_ms/s.incremental_mean_ms
    amortized=st.groupby(['dataset','size_bin','task'],as_index=False).agg(full_total_ms=('full_total_ms','sum'),incremental_total_ms=('incremental_total_ms','sum'))
    amortized['speedup_amortized']=amortized.full_total_ms/amortized.incremental_total_ms
    s=s.merge(amortized,on=['dataset','size_bin','task']);s.to_csv(out/'incremental_summary.csv',index=False)
    meta=dict(cohort=str(cohort),seed=seed,nci_real_molecules=len(nci),anchors=len(anchors),rows=len(df),
        all_features_equal=True,max_abs_difference=float(df.max_abs_difference.max()),
        elapsed_seconds=time.perf_counter()-started,anchor_semantics='known input molecule used only to construct valid local edit stress test, not as hidden target',
        candidate_semantics='actual RewireMoves + RDKit validity; second batch from first candidate of first batch; static anchor; setup included in amortized speedup')
    (out/'incremental_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(s.round(3).to_string(index=False),flush=True)
    print('COMPLETE incremental evaluation',meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,default=Path('.artifacts/molecular_size_scaling/cohort.json.gz'))
    p.add_argument('--source',type=Path,default=Path('.artifacts/molecular_nsppk_additive_fresh_16k'))
    p.add_argument('--out',type=Path,default=Path('.artifacts/molecular_size_scaling/features'))
    p.add_argument('--per-bin',type=int,default=4);p.add_argument('--nci-per-bin',type=int,default=4)
    p.add_argument('--candidate-count',type=int,default=16);p.add_argument('--seed',type=int,default=914)
    a=p.parse_args();benchmark(a.cohort,a.source,a.out,a.per_bin,a.nci_per_bin,a.candidate_count,a.seed)
