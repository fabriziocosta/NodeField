"""Deterministic 100k real ZINC packed-training manifest, scaffold-disjoint append."""
import argparse,time,copy,hashlib
from pathlib import Path
from collections import Counter
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import case_group,size_bin
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz

def groups_chunk(smiles):
    return [case_group(s) for s in smiles]

def build(source,base,old,confirmation,output,size=100000,seed=914,workers=6):
    start=time.perf_counter(); expanded=read_json_gz(base); previous=read_json_gz(old); confirm=read_json_gz(confirmation)
    prefix=list(expanded['train']);meta=list(expanded['train_metadata']);assert len(prefix)==len(set(prefix))==len(meta)
    query_smiles=list(dict.fromkeys(previous['heldout']+previous.get('targets',[])+expanded['targets']+confirm['targets']+confirm.get('exclusion_targets',[])))
    full=pd.read_csv(source,usecols=['smiles']).smiles.dropna().astype(str).tolist();rng=np.random.default_rng(seed)
    order=rng.permutation(len(full));seen=set(prefix);train=prefix.copy();forbidden=set(); checked_prefix=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        def stream(seq):return Parallel(n_jobs=workers,batch_size=1,return_as='generator')(delayed(groups_chunk)(seq[i:i+256]) for i in range(0,len(seq),256))
        for block in stream(query_smiles):
            forbidden.update(r[2] for r in block if r is not None)
        for block in stream(prefix):checked_prefix.extend(block)
        assert all(r is not None for r in checked_prefix)
        overlap=[r[0] for r in checked_prefix if r[2] in forbidden];print('forbidden groups',len(forbidden),'prefix conflicts',len(overlap),flush=True)
        # Existing prefix is immutable; report any inherited conflicts honestly.
        assert all(r[0]==s for r,s in zip(checked_prefix,prefix))
        pending=[full[i] for i in order if full[i].strip() not in seen];scanned=0
        for block in stream(pending):
            scanned+=len(block)
            for r in block:
                if r is None:continue
                s,n,g=r
                if s in seen or g in forbidden:continue
                train.append(s);meta.append(dict(n=int(n),bin=size_bin(n)));seen.add(s)
                if len(train)>=size:break
            if scanned%4096==0:print('scanned',scanned,'train',len(train),'elapsed',round(time.perf_counter()-start,1),flush=True)
            if len(train)>=size:break
    if len(train)<size:raise RuntimeError(f'Only {len(train)} eligible unique training molecules')
    assert train[:len(prefix)]==prefix and len(train)==len(set(train))==size
    record=copy.deepcopy(expanded);record.update(train=train,train_metadata=meta,packed_train_size=size,packed_seed=seed,packed_prefix_size=len(prefix),packed_source=str(source),packed_excluded_scaffold_count=len(forbidden),packed_prefix_conflicts=len(overlap),packed_prefix_conflict_examples=overlap[:10],packed_append_scaffold_disjoint=True,packed_all_scaffold_disjoint=not overlap,packed_seconds=time.perf_counter()-start,packed_train_signature=hashlib.sha256('\n'.join(train).encode()).hexdigest())
    for k,v in Counter(m['bin'] for m in meta).items():record['bins'][k]['train']=v
    write_json_gz(output,record);print('COMPLETE',len(train),len(overlap),record['packed_seconds'],flush=True)

def validate_manifest(output,base,old,confirmation,workers=6):
    """Independently reparse all molecules and distinguish inherited conflicts."""
    m=read_json_gz(output);b=read_json_gz(base);previous=read_json_gz(old);c=read_json_gz(confirmation)
    def group_set(ss):return {r[2] for s in ss if (r:=case_group(s)) is not None}
    categories={'old_heldout':group_set(previous['heldout']),
        'current_queries':group_set(b['targets']+c['targets']),
        'confirmation_exclusions':group_set(c.get('exclusion_targets',[]))}
    with parallel_config(backend='loky',inner_max_num_threads=1):
        results=Parallel(n_jobs=workers,batch_size=1)(delayed(groups_chunk)(m['train'][i:i+256]) for i in range(0,len(m['train']),256))
    rows=[r for block in results for r in block];prefix=len(b['train']);size=m['packed_train_size']
    assert len(rows)==size and all(r is not None for r in rows)
    assert len(set(m['train']))==size and m['train'][:prefix]==b['train']
    assert all(r[0]==s for r,s in zip(rows,m['train']))
    assert m['packed_train_signature']==hashlib.sha256('\n'.join(m['train']).encode()).hexdigest()
    report={name:{'prefix_conflicts':sum(r[2] in gs for r in rows[:prefix]),
                  'appended_conflicts':sum(r[2] in gs for r in rows[prefix:])}
            for name,gs in categories.items()}
    assert all(v['appended_conflicts']==0 for v in report.values()) and report['current_queries']['prefix_conflicts']==0
    m['packed_independent_validation']=report;write_json_gz(output,m)
    print('INDEPENDENT VALIDATION',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('notebooks/datasets/zinc/zinc_250k.csv'))
    p.add_argument('--base',type=Path,default=Path('.artifacts/molecular_size_scaling/cohort.json.gz'))
    p.add_argument('--old',type=Path,default=Path('.artifacts/molecular_nsppk_extended/cohort.json.gz'))
    p.add_argument('--confirmation',type=Path,default=Path('.artifacts/molecular_size_scaling/confirmation_cohort.json.gz'))
    p.add_argument('--output',type=Path,default=Path('.artifacts/molecular_size_scaling/packed_100k_cohort.json.gz'))
    p.add_argument('--size',type=int,default=100000);p.add_argument('--seed',type=int,default=914);p.add_argument('--workers',type=int,default=6);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    if not a.validate_only:build(a.source,a.base,a.old,a.confirmation,a.output,a.size,a.seed,a.workers)
    validate_manifest(a.output,a.base,a.old,a.confirmation,a.workers)
