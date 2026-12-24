"""Bounded move sampling scaling; synthetic sparse-graph stress, not generation."""
from __future__ import annotations
import argparse,time,tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
from conditional_node_field_graph_generator.reencoding import RewireMoves,MoveContext
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large

def sparse_case(n):
    rng=np.random.default_rng(914+n);a=np.zeros((n,n),np.int8)
    i=np.arange(n);j=(i+1)%n;a[i,j]=a[j,i]=1
    for u,v in rng.integers(n,size=(n//2,2)):
        if u!=v:a[u,v]=a[v,u]=2
    return a

def bench(out,sizes=(128,256,512,1024,2048,4096),repeats=7):
    graphs=[('synthetic sparse',sparse_case(n)) for n in sizes]
    realfile=Path('.artifacts/molecular_size_scaling/features/large_feature_timings.csv')
    if realfile.exists():
        s=pd.read_csv(realfile).sort_values('atoms').iloc[-1];c=parse_large(s.smiles,max_size=int(s.atoms));assert c is not None
        graphs.append(('real NCI molecule',c.adjacency))
    rows=[]
    for label,a in graphs:
        n=len(a);errors=np.random.default_rng(42).random(n)
        def run(optimized,seed,targeted=True):
            moves=RewireMoves(targeting=targeted,relabel_values=(1,2,3),sparse_missing_pairs=optimized)
            return list(moves(a,MoveContext(errors,np.random.default_rng(seed),96)))
        # Uniform sampling, in contrast to the weighted rejection route,
        # gives the identical actual sequence with the same random seed.
        assert run(False,77,False)==run(True,77,False)
        for variant in (False,True):run(variant,seed=91)
        for i in range(repeats):
            for variant in (False,True) if i%2==0 else (True,False):
                st=time.perf_counter();moves=run(variant,914+i);elapsed=1000*(time.perf_counter()-st)
                rows.append(dict(dataset=label,n=n,variant='rank_select' if variant else 'explicit_pairs',repeat=i,ms=elapsed,moves=len(moves),edges=int(np.count_nonzero(a)//2)))
        for variant in (False,True):
            tracemalloc.start();moves=run(variant,921);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            for row in rows:
                if row['dataset']==label and row['n']==n and row['variant']==('rank_select' if variant else 'explicit_pairs'):row['traced_peak_mib']=peak/2**20
    out=Path(out);out.mkdir(parents=True,exist_ok=True);df=pd.DataFrame(rows);df.to_csv(out/'move_sampling.csv',index=False)
    s=df.groupby(['dataset','n','variant']).agg(median_ms=('ms','median'),peak_mib=('traced_peak_mib','max'),moves=('moves','median'),edges=('edges','first')).reset_index();s.to_csv(out/'move_sampling_summary.csv',index=False);print(s.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('.artifacts/molecular_size_scaling/moves'));p.add_argument('--repeats',type=int,default=7);a=p.parse_args();bench(a.out,repeats=a.repeats)
