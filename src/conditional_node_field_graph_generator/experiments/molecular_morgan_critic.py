"""Alternative generic critic target: training-only Morgan Tanimoto mismatch."""
import argparse,json,time
from pathlib import Path
import numpy as np
from rdkit import DataStructs
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import (ROOT,SOURCE,load_critic,packed_case,local_edit,choose_partners,diagnostics)
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule
from conditional_node_field_graph_generator.experiments.learned_condition_critic import fit_critic


def fingerprint(l,a):
    from conditional_node_field_graph_generator.experiments.run_molecular_reencoding import FP
    m=molecule(l,a)
    if m is None:raise ValueError('Expected valid chemistry for supervised fingerprint label')
    return FP.GetFingerprint(m)


def labels_block(path,indices,partners,seed,edits):
    ds=PackedMolecularDataset(path);ys=[];kind=[];ids=[]
    for i,j in zip(indices,partners):
        i=int(i);rng=np.random.default_rng(seed+i);l,a=packed_case(ds,i);fp=fingerprint(l,a)
        def add(ll,b,k):
            ys.append(1.-DataStructs.TanimotoSimilarity(fp,fingerprint(ll,b)));kind.append(k);ids.append(i)
        add(l,a,'true')
        if j>=0:
            ll,b=packed_case(ds,j);add(ll,b,'same_ne_mismatch')
        b=a
        for k in range(edits):
            new=local_edit(l,b,rng)
            if new is None:break
            b=new;add(l,b,'valid_edit')
    return np.asarray(ys,np.float32),np.asarray(kind),np.asarray(ids)


def labels(ds,indices,adapter,seed,workers):
    partners=choose_partners(ds,indices,adapter.components,seed)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers,batch_size=1)(delayed(labels_block)(ds.path,indices[i:i+96],partners[i:i+96],seed,2) for i in range(0,len(indices),96))
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def train(base,workers=4,seed=914):
    start=time.perf_counter();base=Path(base);adapter=load_critic(base/'critic.pkl').adapter;ds=PackedMolecularDataset(ROOT/'packed_100k_data');idx=np.load(base/'source_indices.npz');data={}
    for name,idxkey,s in [('train','train',seed),('dev','dev',seed+100000)]:
        cache=np.load(base/f'{name}_features.npz');y,k,i=labels(ds,idx[idxkey],adapter,s,workers)
        assert np.array_equal(i,cache['ids']) and np.array_equal(k,cache['kind'])
        data[name]=(cache['x'],y,cache['distance'],k,i)
    tr,dv=data['train'],data['dev'];crit=fit_critic(adapter,tr[0],tr[1],workers=workers,seed=seed)
    with (base/'critic_morgan.pkl.tmp').open('wb') as f:cloudpickle.dump(crit,f)
    (base/'critic_morgan.pkl.tmp').replace(base/'critic_morgan.pkl')
    with threadpool_limits(limits=1):report={k:diagnostics(crit.model,v) for k,v in data.items()}
    scale=report['dev']['mean_raw_sq']/max(report['dev']['mean_pred'],1e-8)
    report.update(nll_to_squared_l2_scale=scale,score_to_squared_l2_scale=scale,target='1-Morgan radius2 2048-bit Tanimoto to hidden TRAIN molecule; actual reference fingerprint never inference input',seconds=time.perf_counter()-start)
    # Diagnostic helper field names refer generally to supervised mismatch here.
    (base/'critic-morgan-summary.json').write_text(json.dumps(report,indent=2)+'\n');print('MORGAN READY',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=ROOT/'molecular_critic');p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=914);a=p.parse_args();train(a.base,a.workers,a.seed)
