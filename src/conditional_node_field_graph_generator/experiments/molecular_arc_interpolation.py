"""Test NSPPK interpolation using the maintained magnitude-aware slerp.

The only generator inputs at each point are its requested raw vector and
integer N/E values produced by the maintained interpolation API from the
endpoint vector count coordinates. Train-only dictionaries and inventory
predictions are recomputed for the interpolated vector itself. No endpoint
molecule structure, matching or node embeddings is passed to the decoder.
"""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import vstack,csr_matrix
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model
from rdkit import Chem
from conditional_node_field_graph_generator.interpolation_utils import scaled_slerp,interpolate_integer_series
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,parse_case,typed_graph,molecule,scaffold_group
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory,ELEMENTS
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import CountHead,project_integer_counts
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import match_root_sum,node_neighbor_inventory
from conditional_node_field_graph_generator.experiments.molecular_interpolated_conditions import cosine,relative

def choose_arcs(q,per_class=4):
    """Select disjoint endpoint pairs using only count and angular strata."""
    candidates=[]
    for i,a in enumerate(q):
        for j in range(i+1,len(q)):
            b=q[j];sim=cosine(a,b);same=bool(np.array_equal(a[:2],b[:2]))
            if sim<.97:candidates.append((i,j,same,sim))
    chosen=[];used=set()
    for same in (True,False):
        for aim in np.linspace(.65,.91,per_class):
            possible=[r for r in candidates if r[2]==same and not {r[0],r[1]}&used]
            if not possible:continue
            best=min(possible,key=lambda r:(abs(r[3]-aim),r[0],r[1]))
            chosen.append(best);used.update(best[:2])
    return chosen

def progress(v,a,b):
    """Unclipped angle progress on the great-circle plane and off-plane score."""
    u=a/np.linalg.norm(a);w=b/np.linalg.norm(b)
    theta=np.arccos(np.clip(u@w,-1,1));orth=w-(u@w)*u
    if theta<1e-7 or np.linalg.norm(v)==0:return 0.,0.
    orth/=np.linalg.norm(orth);z=v/np.linalg.norm(v);x=float(z@u);y=float(z@orth)
    return float(np.arctan2(y,x)/theta),float(np.sqrt(max(0.,1-x*x-y*y)))

def make_conditions(q,pairs,steps):
    ts=np.linspace(0,1,steps)
    conditions=[]
    for arc,(i,j,same,sim) in enumerate(pairs):
        a,b=q[i],q[j]
        ns=interpolate_integer_series(int(a[0]),int(b[0]),ts,6)
        es=interpolate_integer_series(int(a[1]/2),int(b[1]/2),ts,0)
        for mode in ('slerp','lerp'):
            for k,t in enumerate(ts):
                v=scaled_slerp(a,b,t) if mode=='slerp' else (1-t)*a+t*b
                n=int(ns[k]);e=int(np.clip(es[k],n-1,n*(n-1)//2))
                closest=np.rint(v);closest[:2]=[n,2*e]
                conditions.append(dict(arc=arc,step=k,t=float(t),mode=mode,endpoint_a=i,endpoint_b=j,
                    endpoint_cosine=float(sim),same_counts=same,n=n,e=e,q=v.astype(np.float64),
                    target_progress=progress(v,a,b)[0],integer_l2_lower_bound=relative(closest,v)))
    return conditions

def graph_chunk(smiles,kernel):
    c=[parse_case(s) for s in smiles]
    q=kernel.transform([typed_graph(v.atoms,v.adjacency) for v in c])
    return c,q

def root_chunk(ids,cases,kernel,node_scale):
    gs=[typed_graph(c.atoms,c.adjacency) for c in cases]
    roots=kernel.root_kernel.transform(gs);local=kernel.local_kernel.transform(gs)
    return [(int(i),r,node_scale.transform(kernel.project(a,r).toarray()).astype(np.float32),
             c.atoms,node_neighbor_inventory(c)) for i,a,r,c in zip(ids,local,roots,cases)]

_ARC_GEN=None
def initialize(path):
    global _ARC_GEN
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    with open(path,'rb') as f:_ARC_GEN=load_trusted_artifact(f)

def evaluate(condition,bank,draw,seed,budget,endpoint_vectors):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import _EVAL_MODEL
    gen=_EVAL_MODEL;q=condition['q'];n,e=condition['n'],condition['e']
    r={k:v for k,v in condition.items() if k!='q'}
    r.update(draw=draw,valid=False,novel=False,smiles=None)
    try:
        sel,atoms,initial,rsum,_=match_root_sum(q,bank['roots'],bank['labels'],bank['atom_counts'],seed)
        z=bank['emb'][sel];degree=np.asarray(bank['roots'][sel,1].toarray()).ravel()
        atoms,a=gen.decode(atoms,z,q,degree,bank['bond_counts'],e,bank['neighbors'][sel],False)
        r['root_sum_l2']=rsum
        if a is None:return r
        b,ev=gen.refine(atoms,a,z,q,'graph_raw_plus_feasibility',budget,seed)
        mol=molecule(atoms,b)
        if mol is None:return r
        v=gen.raw.graph_kernel.transform([typed_graph(atoms,b)]).toarray()[0]
        a_ref,b_ref=endpoint_vectors
        t_hat,off=progress(v,a_ref,b_ref)
        s=Chem.MolToSmiles(mol,isomericSmiles=False)
        r.update(valid=True,novel=s not in gen.train_smiles,smiles=s,
                 cosine=cosine(v,q),relative_l2=relative(v,q),realized_progress=t_hat,off_plane=off,
                 endpoint_a_l2=relative(v,a_ref),endpoint_b_l2=relative(v,b_ref),
                 realized_n=len(atoms),realized_e=int(np.count_nonzero(np.triu(b,1))),
                 violations=float(gen.violations(atoms,[b])[0]),atoms=np.asarray(atoms).tolist(),
                 adjacency=np.asarray(b).tolist(),actual_q=v.tolist(),evaluated=int(ev))
    except ValueError as exc:r['error']=str(exc)
    return r

def run(source,cohort,output,draws,steps,per_class,budget,workers,seed):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_json_gz(cohort)
    with (source/'evaluation-model.pkl').open('rb') as f:gen=load_trusted_artifact(f)
    data=read_json_gz(source/'challenge.json.gz')
    targets=data['metadata']['targets'];size=data['metadata']['train_size']
    query=[parse_case(s) for s in targets]
    q=gen.raw.graph_kernel.transform([typed_graph(c.atoms,c.adjacency) for c in query]).toarray().astype(float)
    pairs=choose_arcs(q,per_class);conditions=make_conditions(q,pairs,steps)
    print(f"Arc experiment: {len(pairs)} endpoint pairs, {len(conditions)} conditions, {draws} draws",flush=True)
    # Re-embed only training graphs (not endpoint graphs) for the bank and predictor.
    cached=output/'training_q.pkl'
    if cached.exists():
        with cached.open('rb') as f:train,qtrain=load_trusted_artifact(f)
        if len(train)<size or qtrain.shape[0]!=len(train):raise ValueError("Training cohort size mismatch")
        # A previous final block may contain extra training rows. Use exactly
        # the requested prefix, which is independently canonicalized below.
        train=train[:size];qtrain=qtrain[:size]
        # Manifest strings can differ from the RDKit-normalized molecular
        # identity stored in the cached case. Verify the same canonical
        # training identities and order rather than raw SMILES spelling.
        if [c.smiles for c in train]!=[parse_case(s).smiles for s in manifest['train'][:size]]:
            raise ValueError("Training cohort cache mismatch")
        print(f"Verified cached {size:,} training graph descriptors",flush=True)
    else:
        now=time.perf_counter();train=[];chunks=[]
        with parallel_config(backend='loky',inner_max_num_threads=1):
            stream=Parallel(n_jobs=workers,batch_size=1,return_as='generator')(
                delayed(graph_chunk)(manifest['train'][i:min(i+128,size)],gen.raw.graph_kernel) for i in range(0,size,128))
            for j,(cases,qt) in enumerate(stream,1):
                train.extend(cases);chunks.append(qt)
                if j%20==0:print(f"Train NSPPK {min(j*128,size)}/{size} in {time.perf_counter()-now:.1f}s",flush=True)
        qtrain=vstack(chunks).tocsr()
        with cached.open('wb') as f:cloudpickle.dump((train,qtrain),f)
    assert not set(targets)&{c.smiles for c in train}
    inv=np.stack([np.r_[inventory(c),int(np.count_nonzero(np.triu(c.adjacency,1))-len(c.atoms)+1)] for c in train])
    head=CountHead(1.).fit(qtrain,inv)
    train_n=inv[:,0].astype(int);train_e=(train_n-1+inv[:,-1]).astype(int)
    norm=np.asarray(qtrain.multiply(qtrain).sum(1)).ravel()
    pred=head.predict(np.stack([c['q'] for c in conditions]))
    ids_by=[];inventories=[];all_ids=set()
    for c,p in zip(conditions,pred):
        v=c['q'];n,e=c['n'],c['e']
        ac=project_integer_counts(p[1:1+len(ELEMENTS)],n);bc=project_integer_counts(p[1+len(ELEMENTS):-1],e)
        sqd=norm+v@v-2*np.asarray(qtrain@v).ravel();nearest=np.argsort(sqd,kind='stable')
        same=nearest[(train_n[nearest]==n)&(train_e[nearest]==e)]
        ids=np.unique(np.r_[nearest[:128],same[:64]])
        labels=set(np.concatenate([train[i].atoms for i in ids]))
        for a in np.flatnonzero(ac):
            if a not in labels:
                i=next(j for j in nearest if (train[j].atoms==a).any());ids=np.unique(np.r_[ids,i])
        i=int(same[0] if len(same) else nearest[0]);nv=qtrain[i].toarray()[0]
        c.update(nearest_training_l2=relative(nv,v),nearest_training_cosine=cosine(nv,v),nearest_training_count_match=bool(len(same)))
        ids_by.append(ids);inventories.append((ac,bc));all_ids.update(ids.tolist())
    all_ids=sorted(all_ids);root_map={}
    print(f"Encoding {len(all_ids)} distinct train-only root-bank graphs",flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,batch_size=1,return_as='generator_unordered')(
            delayed(root_chunk)(all_ids[i:i+64],[train[j] for j in all_ids[i:i+64]],gen.raw.node_kernel,gen.node_scale) for i in range(0,len(all_ids),64))
        for j,block in enumerate(stream,1):
            root_map.update({i:(r,z,a,nn) for i,r,z,a,nn in block})
            if j%20==0:print(f"Root support {len(root_map)}/{len(all_ids)}",flush=True)
    tasks=[]
    for c,ids,(ac,bc) in zip(conditions,ids_by,inventories):
        roots,emb,labels,neighbors=zip(*(root_map[i] for i in ids))
        bank=dict(roots=vstack(roots),emb=np.concatenate(emb),labels=np.concatenate(labels),neighbors=np.concatenate(neighbors),
                  atom_counts=ac,bond_counts=bc)
        for draw in range(draws):
            sub_seed=seed+c['arc']*1000+c['step']*10+draw # paired across arc/linear
            tasks.append((c,bank,draw,sub_seed,budget,(q[c['endpoint_a']],q[c['endpoint_b']])))
    with (output/"arc-packets.pkl").open("wb") as f:cloudpickle.dump(tasks,f)
    import gc,psutil
    del root_map,train,gen,qtrain
    gc.collect()
    path=source/'evaluation-model.pkl';w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(500*1024**2+2*path.stat().st_size))))
    print(f"Decode {len(tasks)} requests on {w} workers",flush=True)
    rows=[];start=time.perf_counter()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as='generator_unordered')(
            delayed(evaluate)(*task) for task in tasks)
        for i,row in enumerate(stream,1):
            rows.append(row)
            if i%8==0:print(f"Arc reconstruction {i}/{len(tasks)} in {time.perf_counter()-start:.1f}s",flush=True)
            if i%32==0:
                write_json_gz(output/'partial-arc.json.gz',dict(rows=rows))
    rows.sort(key=lambda r:(r['arc'],r['mode'],r['draw'],r['step']))
    m=dict(train_size=size,draws=draws,steps=steps,budget=budget,pairs=[dict(arc=k,a=targets[i],b=targets[j],same_counts=s,endpoint_cosine=c) for k,(i,j,s,c) in enumerate(pairs)],
           conditions=[dict(c,q=c['q'].tolist()) for c in conditions],method='30k train-only root dictionary with local typed compatibility')
    write_json_gz(output/'arc-results.json.gz',dict(metadata=m,rows=rows))
    (output/'partial-arc.json.gz').unlink(missing_ok=True)
    print(f"COMPLETE {len(rows)} arc reconstruction outcomes",flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','cohort','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--draws',type=int,default=2);p.add_argument('--steps',type=int,default=9)
    p.add_argument('--per-class',type=int,default=4);p.add_argument('--budget',type=int,default=64)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--seed',type=int,default=914)
    a=p.parse_args();run(a.source,a.cohort,a.output,a.draws,a.steps,a.per_class,a.budget,a.workers,a.seed)
