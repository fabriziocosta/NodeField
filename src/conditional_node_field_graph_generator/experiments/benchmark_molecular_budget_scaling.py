"""Paired scaling of search budget from actual expanded learned proposals.

Start every arm from the same valid typed-MILP graph, not the reference
molecule. 64-reference vs 64-fast tests exact trajectories. 128/256-fast
measure the quality/time tradeoff; these larger-budget runs need not be nested.
"""
from __future__ import annotations
import argparse,time,collections,json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model

def run_task(packet,request,initial,budgets,baseline):
    from conditional_node_field_graph_generator.experiments import molecular_nsppk_worker as worker
    ev=worker._EVAL_MODEL
    if ev is None:raise RuntimeError('Evaluation worker not initialized')
    a=np.asarray(initial['adjacency'],int);atoms=packet['atoms'];z=packet['z'];q=packet['q'];seed=914+request['target_id'];rows=[];results={}
    variants=[('fast',b,True) for b in budgets]
    if baseline:variants.append(('reference',64,False))
    # Interleave the reference and fast arms across requests while retaining
    # identical per-arm RNG seed and budget. Repeat initial graph never supplied to target generation.
    order=np.random.default_rng(seed+991).permutation(len(variants))
    for k in order:
        name,b,opt=variants[int(k)];st=time.perf_counter()
        result=raw_search_result(ev,atoms,a,z,q,'graph_raw_plus_feasibility',b,seed,optimized=opt,target_loss=None)
        elapsed=time.perf_counter()-st
        actual=fast_graph_transform([typed_graph(atoms,result.adjacency)],ev.raw.graph_kernel).toarray()[0]
        cos=float(np.dot(q,actual)/(np.linalg.norm(q)*np.linalg.norm(actual)));l2=float(np.linalg.norm(q-actual)/np.linalg.norm(q));
        row=dict(target_id=request['target_id'],target_bin=request['target_bin'],n=len(atoms),method=name,budget=b,evaluated=result.evaluated,seconds=elapsed,cosine=cos,raw_l2=l2,loss=result.final_loss,initial_loss=result.initial_loss,accepted=result.accepted_moves,exact_64_adjacency=None,exact_64_loss=None,exact_64_trace=None)
        results[(name,b)]=(result,row);rows.append(row)
    if baseline:
        r,rr=results[('reference',64)];f,fr=results[('fast',64)]
        check=dict(exact_64_adjacency=bool(np.array_equal(r.adjacency,f.adjacency)),exact_64_loss=bool(r.final_loss==f.final_loss),exact_64_trace=bool(r.trace==f.trace))
        rr.update(check);fr.update(check)
        assert all(check.values()),(request['target_id'],check)
    return rows

def benchmark(source,out,per_bin,baseline_per_bin,budgets,workers):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    gen=read_json_gz(source/'generation.json.gz');inits={r['target_id']:r for r in gen['rows'] if r['method']=='initial' and r['valid']}
    with (source/'proposal-packets.pkl').open('rb') as f:pack=load_trusted_artifact(f)
    selected=[];counts=collections.Counter()
    for p,t,r in pack['tasks']:
        k=r['target_bin'];i=r['target_id']
        if counts[k]>=per_bin or i not in inits:continue
        counts[k]+=1;selected.append((p,r,inits[i],counts[k]<=baseline_per_bin))
    results=[];start=time.perf_counter();print('Running',len(selected),'actual learned requests',dict(counts),flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator_unordered',batch_size=1,initializer=initialize_model,initargs=(str((source/'evaluation-model.pkl').resolve()),))(
            delayed(run_task)(p,r,a,budgets,bs) for p,r,a,bs in selected)
        for i,rows in enumerate(stream,1):
            results.extend(rows)
            if i%4==0 or i==len(selected):print(i,'/',len(selected),round(time.perf_counter()-start,1),flush=True)
            pd.DataFrame(results).to_csv(out/'budget_partial.csv',index=False)
    df=pd.DataFrame(results).sort_values(['target_id','method','budget']);df.to_csv(out/'budget_timings.csv',index=False);(out/'budget_partial.csv').unlink(missing_ok=True)
    s=df.groupby(['target_bin','method','budget'],sort=False).agg(n=('n','mean'),requests=('n','size'),median_seconds=('seconds','median'),median_evaluated=('evaluated','median'),mean_cosine=('cosine','mean'),mean_raw_l2=('raw_l2','mean'),mean_loss=('loss','mean')).reset_index();s.to_csv(out/'budget_summary.csv',index=False)
    paired=df[(df.budget==64)&(df.exact_64_adjacency.notna())];p=paired.pivot(index=['target_id','target_bin','n'],columns='method',values='seconds').reset_index();p['speedup']=p.reference/p.fast;p.to_csv(out/'paired_64_speedup.csv',index=False)
    meta=dict(actual_learned_requests=len(selected),reference_requests=int(sum(b for _,_,_,b in selected)),budgets=budgets,workers=workers,elapsed_seconds=time.perf_counter()-start,all_paired_adjacency_exact=bool(paired.exact_64_adjacency.all()),all_paired_loss_exact=bool(paired.exact_64_loss.all()),all_paired_trace_exact=bool(paired.exact_64_trace.all()))
    (out/'budget_metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(s.to_string(index=False),flush=True);print(meta,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('.artifacts/molecular_size_scaling/generation_expanded_frozen'));p.add_argument('--out',type=Path,default=Path('.artifacts/molecular_size_scaling/budget'));p.add_argument('--per-bin',type=int,default=4);p.add_argument('--baseline-per-bin',type=int,default=2);p.add_argument('--budgets',type=int,nargs='+',default=[64,128,256]);p.add_argument('--workers',type=int,default=6);a=p.parse_args();benchmark(a.source,a.out,a.per_bin,a.baseline_per_bin,a.budgets,a.workers)
