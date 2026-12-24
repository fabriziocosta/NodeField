"""Frozen critic diagnosis on generated held-out molecules and valid local edits."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rdkit import DataStructs
from joblib import Parallel,delayed,parallel_config
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import ROOT,load_critic,profile,structure_error,local_edit,raw_sq,fast_graph_transform,typed_graph
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,molecule


def one(row,crit,morgan,neighbors,seed):
    from conditional_node_field_graph_generator.experiments.run_molecular_reencoding import FP
    target=parse_large(row['target_smiles']);l=np.asarray(row['atoms'],int);a=np.asarray(row['adjacency'],np.int8)
    q=fast_graph_transform([typed_graph(target.atoms,target.adjacency)],crit.adapter.kernel).toarray()[0].astype(np.float32)
    tp=profile(target.atoms,target.adjacency);fp=FP.GetFingerprint(molecule(target.atoms,target.adjacency));rng=np.random.default_rng(seed+int(row['target_id']));aa=[a]
    for _ in range(neighbors):
        b=local_edit(l,a,rng)
        if b is not None:aa.append(b)
    rr=fast_graph_transform([typed_graph(l,b) for b in aa],crit.adapter.kernel,pair_batch=True).toarray().astype(np.float32)
    p=crit.predict(l,aa,q,actual_q=rr);pm=morgan.predict(l,aa,q,actual_q=rr) if morgan else [None]*len(aa)
    out=[]
    for i,(b,r,score,mscore) in enumerate(zip(aa,rr,p,pm)):
        mol=molecule(l,b);assert mol is not None
        out.append(dict(target_id=row['target_id'],method=row['method'],size=len(l),source=i==0,perturbation=i,raw_sq=raw_sq(q,r),structural_error=structure_error(tp,profile(l,b)),morgan_error=1-DataStructs.TanimotoSimilarity(fp,FP.GetFingerprint(mol)),critic=float(score),morgan_critic=None if mscore is None else float(mscore),violations=row.get('violations') if i==0 else None))
    return out


def run(source,out,neighbors=3,workers=4,seed=120041,prefix="frozen-heldout"):
    start=time.perf_counter();source=Path(source);out=Path(out);crit=load_critic(out/'critic.pkl');morgan=load_critic(out/'critic_morgan.pkl') if (out/'critic_morgan.pkl').exists() else None
    rows=[r for r in read_json_gz(source)['rows'] if r.get('valid') and r['method']!='initial'];print('heldout archive candidates',len(rows),flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers,batch_size=1)(delayed(one)(r,crit,morgan,neighbors,seed) for r in rows)
    f=pd.DataFrame([r for p in parts for r in p]);f.to_csv(out/f'{prefix}-candidates.csv',index=False)
    report={}
    for name,df in [('actual_only',f[f.source]),('actual_and_valid_local_edits',f)]:
        s={};targets=['structural_error','morgan_error'];scores=['raw_sq','critic']+(['morgan_critic'] if morgan else [])
        for target in targets:
            s[target]={score:float(spearmanr(df[target],df[score]).statistic) for score in scores}
        if name=='actual_and_valid_local_edits':
            for target in targets:
                correct={k:[] for k in scores}
                for _,g in df.groupby(['target_id','method']):
                    r=g.to_dict('records')
                    for i,a in enumerate(r):
                        for b in r[i+1:]:
                            if abs(a['raw_sq']-b['raw_sq'])<=.03 and abs(a[target]-b[target])>.015:
                                for score in scores:correct[score].append(np.sign(a[score]-b[score])==np.sign(a[target]-b[target]))
                s[target+'_comparable_pairs']={k:float(np.mean(v)) for k,v in correct.items()};s[target+'_pair_count']=len(correct['raw_sq'])
        s['rows']=len(df);report[name]=s
    report['source']=str(source);report['neighbors']=neighbors;report['seconds']=time.perf_counter()-start
    (out/f'{prefix}-summary.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT/'throughput_100/generation.json.gz');p.add_argument('--out',type=Path,default=ROOT/'molecular_critic');p.add_argument('--neighbors',type=int,default=3);p.add_argument('--workers',type=int,default=4);p.add_argument('--prefix',default='frozen-heldout');a=p.parse_args();run(a.source,a.out,a.neighbors,a.workers,prefix=a.prefix)
