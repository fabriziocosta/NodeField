"""Controlled factorial extension of the artificial condition benchmark.

The graph construction is exclusively a data adapter. The reverse estimators
and generator receive ordinary graph records, raw q and size; no motif IDs or
oracle count/function is supplied as a feature. Freeze the prior train-only
node representation so comparisons with historical models are meaningful.
"""
from __future__ import annotations
import argparse, itertools, json, hashlib, time
from pathlib import Path
from collections import Counter
import numpy as np
from joblib import Parallel, delayed, parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import conditions,training_graph
from conditional_node_field_graph_generator.experiments.artificial_joint_data import pack

def split_classes(seed=707):
    universe=list(itertools.product(range(3,7),range(1,5),range(2,6),range(1,5)))
    historical,old_hold=conditions('wide')
    historical={c.vector[:4] for c in historical};old_hold={c.vector[:4] for c in old_hold}
    other=[q for q in universe if q not in historical]
    rng=np.random.default_rng(seed);rng.shuffle(other)
    # Keep at least two training classes per requested size wherever possible.
    size=lambda q: ArtificialCondition.from_vector(q).node_count
    remaining=Counter(size(q) for q in universe if q not in old_hold)
    exclusions=[]
    for q in other:
        if remaining[size(q)]>2:
            remaining[size(q)]-=1;exclusions.append(q)
        if len(exclusions)==48:break
    assert len(exclusions)==48
    fresh=set(exclusions[:24]);classdev=set(exclusions[24:])
    tr=[q for q in universe if q not in old_hold|fresh|classdev]
    assert set(tr).isdisjoint(old_hold|fresh|classdev)
    assert len(tr)==192
    assert all(size(q) in {size(x) for x in tr} for q in old_hold|fresh|classdev)
    return {'training':tr,'heldout':sorted(old_hold),'fresh':sorted(fresh),'classdev':sorted(classdev)}

def encode_and_pack(graphs,rep,capacity):
    return pack(graphs,rep['kernel'].transform(graphs),rep,capacity)

def build(old,out,per_class=32,dev_per_class=4,workers=5,seed=707):
    old,out=Path(old),Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    rep=load_trusted_artifact((old/'representation.pkl').open('rb'));rep=dict(rep);classes=split_classes(seed)
    tr=classes['training'];capacity=max(ArtificialCondition.from_vector(q).node_count for qs in classes.values() for q in qs)
    rep['capacity']=capacity
    # Re-use only a transform fit on historical training classes (all included
    # in this training split); no new holdout values influence its parameters.
    rep['signature']=hashlib.sha256(str(tr).encode()).hexdigest()
    cloudpickle.dump(rep,(out/'representation.pkl').open('wb'))
    rng=np.random.default_rng(seed)
    schedule={'training':(tr,per_class),'dev':(tr,dev_per_class),'seen':(tr,dev_per_class),
              'classdev':(classes['classdev'],dev_per_class),'heldout':(classes['heldout'],8),'fresh':(classes['fresh'],8)}
    counts={}
    for name,(qs,n) in schedule.items():
        graphs=[training_graph(ArtificialCondition.from_vector(q),rng) for q in qs for i in range(n)]
        with parallel_config(backend='loky',inner_max_num_threads=1):
            chunks=Parallel(n_jobs=workers,batch_size=1)(delayed(encode_and_pack)(graphs[i:i+64],rep,capacity) for i in range(0,len(graphs),64))
        d={k:np.concatenate([p[k] for p in chunks],axis=0) for k in chunks[0]}
        np.savez(out/f'{name}.npz',**d);counts[name]=len(graphs)
        print(name,len(graphs),'encoded',round(time.perf_counter()-start,2),'s',flush=True)
    md=dict(protocol='factorial_reverse',seed=seed,capacity=capacity,node_dim=32,train_per_class=per_class,train_count=counts['training'],
            train_classes=tr,heldout_classes=classes['heldout'],fresh_classes=classes['fresh'],classdev_classes=classes['classdev'],
            splits=counts,condition='raw four dimensional condition, size supplied, no motif tags in whole model',
            representation='frozen historical train-only NodeNSPPK SVD32, wider capacity',signature=rep['signature'])
    (out/'metadata.json').write_text(json.dumps(md,indent=2)+'\n')
    print('DONE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--out',type=Path,default=Path('.artifacts/artificial_joint_set/factorial_reverse'));p.add_argument('--per-class',type=int,default=32);p.add_argument('--workers',type=int,default=5);a=p.parse_args();build(a.old,a.out,a.per_class,workers=a.workers)
