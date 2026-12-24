"""Adapt structural compatibility critic to actual 100k model proposals, train only."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import ROOT,load_critic,packed_case,profile,structure_error,local_edit,raw_sq,typed_graph,fast_graph_transform,diagnostics
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import load_pipeline,infer_queries
from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import solve_adaptive_typed_graph
from conditional_node_field_graph_generator.experiments.learned_condition_critic import fit_critic
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import case_group
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,molecule


def one(p,i,packed,adapter,neighbors,seed):
    rng=np.random.default_rng(seed+int(i));ds=PackedMolecularDataset(packed);target_l,target_a=packed_case(ds,i);target=profile(target_l,target_a);q=np.asarray(ds.q[i]);l=p['atoms']
    l,a=solve_adaptive_typed_graph(l,p['prob'],p['degree'],p['edge_target'],bond_count_prior=p['bonds'],required_edge_count=p['required_edges'],time_limit=3.,seed=seed+int(i))
    if a is None or molecule(l,a) is None:return None
    aa=[a];b=a
    for j in range(neighbors):
        # Half one-step alternatives around initial; half traverse local walks.
        if j%2==0:b=a
        candidate=local_edit(l,b,rng)
        if candidate is not None:b=candidate;aa.append(b)
    graphs=[typed_graph(l,b) for b in aa];rr=fast_graph_transform(graphs,adapter.kernel,pair_batch=True).toarray().astype(np.float32)
    pp=[profile(l,b) for b in aa];x=np.stack([adapter.sketch(q,r,g) for r,g in zip(rr,pp)])
    y=np.array([structure_error(target,g) for g in pp],np.float32);d=np.array([raw_sq(q,r) for r in rr],np.float32)
    return x,y,d,np.array(['generated']+['generated_local']*(len(y)-1)),np.full(len(y),i)


def collect(pipe,ds,indices,adapter,neighbors,workers,seed):
    packets,_,_=infer_queries(pipe,np.asarray(ds.q[indices]),'active_batch');t=time.perf_counter();parts=[];valid=0
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,batch_size=1,return_as='generator')(delayed(one)(p,int(i),ds.path,adapter,neighbors,seed) for p,i in zip(packets,indices))
        for j,v in enumerate(stream,1):
            if v is not None:parts.append(v);valid+=1
            if j%32==0 or j==len(indices):print('generated',j,'/',len(indices),'valid',valid,'seconds',round(time.perf_counter()-t,1),flush=True)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(5)),valid


def train(base,workers=4,fit_n=192,dev_n=64,neighbors=7,seed=18241,weight=8.):
    t=time.perf_counter();base=Path(base);ds=PackedMolecularDataset(ROOT/'packed_100k_data');idx=np.load(base/'source_indices.npz');original=load_critic(base/'critic.pkl');adapter=original.adapter
    manifest=read_json_gz(ROOT/'packed_100k_cohort.json.gz');smiles=manifest['train'];all_train_groups={case_group(smiles[int(i)])[2] for i in idx['train']}
    eligible=[int(i) for i in idx['dev'] if case_group(smiles[int(i)])[2] not in all_train_groups];assert len(eligible)>=dev_n
    rng=np.random.default_rng(seed);ti=rng.choice(idx['train'],fit_n,replace=False);di=rng.choice(eligible,dev_n,replace=False)
    assert not set(ti)&set(di);np.savez(base/'onpolicy_source_indices.npz',train=ti,dev=di)
    torch.set_num_threads(2);pipe=load_pipeline(ROOT/'packed_100k_model','joint_set_realizable.pt',device='cpu')
    tr,valid=collect(pipe,ds,ti,adapter,neighbors,workers,seed);dv,vdev=collect(pipe,ds,di,adapter,neighbors,workers,seed+100000)
    base_data=np.load(base/'train_features.npz');x=np.concatenate([base_data['x'],tr[0]]);y=np.concatenate([base_data['y'],tr[1]]);w=np.r_[np.ones(len(base_data['y'])),np.full(len(tr[1]),weight)]
    critic=fit_critic(adapter,x,y,workers,seed,weights=w)
    with (base/'critic_onpolicy.pkl.tmp').open('wb') as f:cloudpickle.dump(critic,f)
    (base/'critic_onpolicy.pkl.tmp').replace(base/'critic_onpolicy.pkl')
    with threadpool_limits(limits=1):report={'dev':diagnostics(critic.model,dv),'original_onpolicy_dev':diagnostics(original.model,dv)}
    scale=report['dev']['mean_raw_sq']/max(report['dev']['mean_pred'],1e-8)
    report.update(nll_to_squared_l2_scale=scale,score_to_squared_l2_scale=scale,target='Independent structural profile mismatch; on-policy augmentation using actual generated training queries',fit_source_ids=fit_n,dev_source_ids=dev_n,fit_valid=valid,dev_valid=vdev,fit_rows=len(tr[1]),dev_rows=len(dv[1]),weight=weight,seed=seed,dev_source_scaffold_disjoint_from_all_baseline_training=True,seconds=time.perf_counter()-t)
    (base/'critic-onpolicy-summary.json').write_text(json.dumps(report,indent=2)+'\n');print('ONPOLICY READY',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=ROOT/'molecular_critic');p.add_argument('--workers',type=int,default=4);p.add_argument('--fit-n',type=int,default=192);p.add_argument('--dev-n',type=int,default=64);p.add_argument('--neighbors',type=int,default=7);a=p.parse_args();train(a.base,a.workers,a.fit_n,a.dev_n,a.neighbors)
