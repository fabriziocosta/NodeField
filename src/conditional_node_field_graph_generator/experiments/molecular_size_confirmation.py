"""Fresh confirmation molecular size queries disjoint from all training scaffolds.

The prior 96-query challenge and older query scaffold groups are excluded.
The exact and sampled continuation arms already exist before this split is made.
Training memberships are unchanged, including the 30k pretraining cohort.
"""
from __future__ import annotations
import argparse,collections,time,json
from pathlib import Path
import numpy as np,pandas as pd
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import BINS,TOKEN,case_group
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz

def confirm(source,old,expanded,out,per_bin=6,seed=202693):
    now=time.perf_counter();old=read_json_gz(old);m=read_json_gz(expanded);rng=np.random.default_rng(seed)
    training=set(old['train'][:30000])|set(m['train']);groups=set()
    for s in sorted(training):
        r=case_group(s);assert r is not None
        groups.add(r[2])
    # Independently validate the original size challenge before adding a second.
    first_groups=set();assert len(set(m['targets']))==len(m['targets'])
    for info in m['target_metadata']:
        s,n,g=case_group(info['smiles']);assert s==info['smiles'] and n==info['n'] and g==info['scaffold']
        assert s not in training and g not in groups and g not in first_groups
        first_groups.add(g)
    avoid=set(first_groups);excluded=set(m['targets']);excluded.update(old.get('targets',[]))
    root=Path(expanded).parent.parent
    for f in root.glob('molecular_joint_set_*json.gz'):
        if 'blind' in f.name or 'final' in f.name:
            d=read_json_gz(f);excluded.update(d.get('targets',[]));excluded.update(d.get('exclusion_targets',[]))
    for s in sorted(excluded):
        r=case_group(s)
        if r:avoid.add(r[2])
    full=pd.read_csv(source,usecols=['smiles']).smiles.astype(str).tolist();approx=np.array([len(TOKEN.findall(s)) for s in full]);targets=[];metadata=[];used_groups=set();seen=set();bins={k:dict(v,targets=0) for k,v in m['bins'].items()}
    for lo,hi in BINS:
        k=f'{lo}-{hi}'
        values=rng.permutation(old['heldout']) if hi<=20 else [full[i] for i in rng.permutation(np.flatnonzero((approx>=lo)&(approx<=hi)))]
        for s in values:
            r=case_group(s)
            if r is None:continue
            c,n,g=r
            if not lo<=n<=hi or c in training or c in excluded or c in seen or g in groups or g in avoid or g in used_groups:continue
            targets.append(c);metadata.append(dict(smiles=c,n=int(n),bin=k,scaffold=g));seen.add(c);used_groups.add(g);bins[k]['targets']+=1
            if bins[k]['targets']>=per_bin:break
        print(k,bins[k]['targets'],flush=True)
    summary=dict(training_identities=len(training),training_scaffolds=len(groups),original_queries=len(m['targets']),original_scaffold_disjoint_verified=True,excluded_previous_scaffolds=len(avoid),confirmation_queries=len(targets),confirmation_scaffold_disjoint_verified=True,elapsed_seconds=time.perf_counter()-now)
    out=Path(out)
    write_json_gz(out,{**m,'seed':seed,'targets':targets,'target_metadata':metadata,'heldout':targets,'bins':bins,'exclusion_targets':sorted(excluded),'validation':summary})
    (out.parent/'cohort-validation.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('notebooks/datasets/zinc/zinc_250k.csv'));p.add_argument('--old',type=Path,default=Path('.artifacts/molecular_nsppk_extended/cohort.json.gz'));p.add_argument('--expanded',type=Path,default=Path('.artifacts/molecular_size_scaling/cohort.json.gz'));p.add_argument('--out',type=Path,default=Path('.artifacts/molecular_size_scaling/confirmation_cohort.json.gz'));p.add_argument('--per-bin',type=int,default=6);a=p.parse_args();confirm(a.source,a.old,a.expanded,a.out,a.per_bin)
