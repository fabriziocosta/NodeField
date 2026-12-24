"""Deterministic scaffold-disjoint size-stratified ZINC cohort for scaling.

Uses the full cached corpus rather than the historical <=20-heavy-atom subset.
Held-out scaffolds are additionally excluded from the previous 30k training
pool. The old fixed feature representation remains unchanged.
"""
from __future__ import annotations
import argparse, collections, re, time
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem,rdBase
from nodefield.experiments.molecular.run_molecular_nsppk_conditioning import (
    case_from_mol,
    scaffold_group,
    read_json_gz,
    write_json_gz,
)

BINS=((6,12),(13,16),(17,20),(21,24),(25,28),(29,32),(33,36),(37,38))
TOKEN=re.compile(r'\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]')

def parse_large(s,max_size=38):
    with rdBase.BlockLogs():
        return case_from_mol(Chem.MolFromSmiles(str(s).strip()),min_size=6,max_size=max_size)

def size_bin(n):
    return next((f'{a}-{b}' for a,b in BINS if a<=n<=b),None)

def case_group(s):
    c=parse_large(s)
    if c is None:return None
    return c.smiles,len(c.atoms),scaffold_group(c)

def build(source,old,output,seed=914,test_per_bin=12,large_train_per_bin=(3000,3000,2400,1600,100)):
    start=time.perf_counter();rng=np.random.default_rng(seed)
    previous=read_json_gz(old);old_train=previous['train'][:30000];old_hold=previous['heldout']
    old_groups=set()
    for i,s in enumerate(old_train):
        r=case_group(s)
        if r:old_groups.add(r[2])
        if (i+1)%10000==0:print('Previous train scaffold groups:',i+1,len(old_groups),flush=True)
    used=set(previous.get('targets',[]))
    root=Path(old).parent.parent
    for file in root.glob('molecular_joint_set_*json.gz'):
        if 'blind' in file.name or 'final' in file.name:
            x=read_json_gz(file);used.update(x.get('targets',[]));used.update(x.get('exclusion_targets',[]))
    full=pd.read_csv(source,usecols=['smiles']).smiles.astype(str).tolist()
    approximate=np.array([len(TOKEN.findall(s)) for s in full]);target_groups=set();targets=[];target_meta=[];target_seen=set();bins={}
    for (lo,hi) in BINS:
        label=f'{lo}-{hi}';n_target=0
        if hi<=20:candidates=list(rng.permutation(old_hold))
        else:candidates=[full[i] for i in rng.permutation(np.flatnonzero((approximate>=lo)&(approximate<=hi)))]
        for s in candidates:
            r=case_group(s)
            if r is None:continue
            c,n,g=r
            if not lo<=n<=hi or c in used or c in target_seen or g in old_groups or g in target_groups:continue
            targets.append(c);target_meta.append(dict(smiles=c,n=int(n),bin=label,scaffold=g));target_seen.add(c);target_groups.add(g);n_target+=1
            if n_target>=test_per_bin:break
        bins[label]={'targets':n_target,'corpus_approx_count':int(((approximate>=lo)&(approximate<=hi)).sum())}
        print('Held-out',label,n_target,flush=True)
    meta=dict(source=str(source),seed=seed,bins=bins,targets=targets,target_metadata=target_meta,
              previous_train_size=len(old_train),previous_train_manifest=str(old),previous_train_scaffolds=len(old_groups),holdout_scaffold_disjoint=True)
    # Save immediately for independent profiling; add disjoint training pool below.
    output=Path(output);write_json_gz(output,meta)
    train=[];train_meta=[];seen=set(target_seen)
    # Keep original smaller raw-vector support, but use a stratified 6k subset.
    smaller=[]
    for s in rng.permutation(old_train):
        r=case_group(s)
        if r is None:continue
        c,n,g=r
        if c in seen or g in target_groups:continue
        k=size_bin(n);smaller.append((c,n,g,k));seen.add(c)
        if len(smaller)>=6000:break
    for c,n,g,k in smaller:train.append(c);train_meta.append(dict(n=int(n),bin=k))
    for (lo,hi),limit in zip(BINS[3:],large_train_per_bin):
        label=f'{lo}-{hi}';added=0
        for i in rng.permutation(np.flatnonzero((approximate>=lo)&(approximate<=hi))):
            r=case_group(full[i]);
            if r is None:continue
            c,n,g=r
            if c in seen or not lo<=n<=hi or g in target_groups:continue
            seen.add(c);train.append(c);train_meta.append(dict(n=int(n),bin=label));added+=1
            if added>=limit:break
        print('Training larger',label,added,flush=True)
    for k,v in collections.Counter(t['bin'] for t in train_meta).items():bins[k]['train']=v
    meta.update(train=train,train_metadata=train_meta,heldout=targets,elapsed_seconds=time.perf_counter()-start)
    write_json_gz(output,meta);print('Completed cohort',len(train),len(targets),bins,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('.artifacts/datasets/zinc/zinc_250k.csv'))
    p.add_argument('--old',type=Path,default=Path('.artifacts/molecular_nsppk_extended/cohort.json.gz'))
    p.add_argument('--output',type=Path,default=Path('.artifacts/molecular_size_scaling/cohort.json.gz'))
    p.add_argument('--seed',type=int,default=914);p.add_argument('--test-per-bin',type=int,default=12)
    a=p.parse_args();build(a.source,a.old,a.output,a.seed,a.test_per_bin)
