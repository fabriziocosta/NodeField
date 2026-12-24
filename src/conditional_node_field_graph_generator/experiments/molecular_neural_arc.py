"""Neural sequential + joint NodeField interpolation on the maintained slerp."""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import vstack
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model
from rdkit import Chem
from conditional_node_field_graph_generator.experiments.molecular_arc_interpolation import choose_arcs,make_conditions,progress,graph_chunk
from conditional_node_field_graph_generator.experiments.molecular_interpolated_conditions import relative,cosine
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory,ELEMENTS
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import CountHead,project_integer_counts
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,parse_case,typed_graph,molecule,solve_typed_graph
from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule
from conditional_node_field_graph_generator.conditional_mixture_proposal import ConditionalMixtureProposal

_EV=None
def init(path):
    global _EV
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    with open(path,'rb') as f:_EV=load_trusted_artifact(f)

def evaluate(c,p,budget,seed,draw,variant,ends):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import _EVAL_MODEL
    ev=_EVAL_MODEL;v=c['q'];r={k:x for k,x in c.items() if k!='q'}
    r.update(draw=draw,generator=variant,valid=False,novel=False,smiles=None)
    atoms,z,prob,degree,bonds=p
    try:
        atoms,a=solve_typed_graph(atoms,prob,degree,c['e'],bond_count_prior=bonds,required_edge_count=c['e'],time_limit=4.)
        if a is None:return r
        b,count=ev.refine(atoms,a,z,v,'graph_raw_plus_feasibility',budget,seed)
        mol=molecule(atoms,b)
        if mol is None:return r
        actual=ev.raw.graph_kernel.transform([typed_graph(atoms,b)]).toarray()[0]
        a0,b0=ends;hat,off=progress(actual,a0,b0)
        s=Chem.MolToSmiles(mol,isomericSmiles=False)
        r.update(valid=True,novel=s not in ev.train_smiles,smiles=s,
                 cosine=cosine(actual,v),relative_l2=relative(actual,v),realized_progress=hat,off_plane=off,
                 endpoint_a_l2=relative(actual,a0),endpoint_b_l2=relative(actual,b0),
                 realized_n=len(atoms),realized_e=int(np.count_nonzero(np.triu(b,1))),
                 actual_q=actual.tolist(),atoms=np.asarray(atoms).tolist(),adjacency=np.asarray(b).tolist(),
                 evaluated=int(count),violations=float(ev.violations(atoms,[b])[0]))
    except ValueError as exc:r['error']=str(exc)
    return r

def run(source,scalers,cohort,query_cohort,output,steps,draws,per_class,budget,workers,seed):
    torch.set_num_threads(2)
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    path=source/'evaluation-model.pkl'
    if not path.exists():path=source/'.field_eval.pkl'
    with path.open('rb') as f:ev=load_trusted_artifact(f)
    with Path(scalers).open('rb') as f:xs,ys,signature=load_trusted_artifact(f)
    sd=torch.load(source/'proposal_aware.pt',map_location='cpu',weights_only=True)
    if bytes(signature)!=bytes(sd.pop('proposal_scaler_signature')):raise ValueError("Scaler mismatch")
    ckpt=torch.load(next((source/'field').glob('**/last.ckpt')),map_location='cpu',weights_only=False)
    config=dict(ckpt['hyper_parameters']);config['normalize_node_inputs']=False
    field=ConditionalNodeFieldModule(**config);field.load_state_dict(sd,strict=True);field.eval()
    stored=torch.load(source/'baseline-proposal.pt',map_location='cpu',weights_only=True)
    proposal=ConditionalMixtureProposal(**stored['config']);proposal.load_state_dict(stored['state'],strict=True);proposal.eval()
    if bytes(proposal.scaler_signature)!=bytes(signature):raise ValueError("Sequential proposal scaler mismatch")
    sd=torch.load(source/'typed_refined.pt',map_location='cpu',weights_only=True)
    typed=TypedGraphHead(sd['node.weight'].shape[1],sd['condition.0.weight'].shape[1])
    typed.load_state_dict(sd,strict=True);typed.eval()
    qmax=np.maximum(abs(ys.data_min_[:-2]),abs(ys.data_max_[:-2]));qmax=np.where(qmax>0,qmax,1.)
    manifest=read_json_gz(cohort);target_smiles=read_json_gz(query_cohort)['targets']
    query=[parse_case(s) for s in target_smiles]
    q=ev.raw.graph_kernel.transform([typed_graph(c.atoms,c.adjacency) for c in query]).toarray().astype(float)
    pairs=choose_arcs(q,per_class);conditions=[c for c in make_conditions(q,pairs,steps) if c['mode']=='slerp']
    print(f"Neural arc: {len(pairs)} pairs, {len(conditions)} arc points; same head, zero and 5 joint steps",flush=True)
    train=manifest['train'][:4000];chunks=[];cases=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers,batch_size=1)(delayed(graph_chunk)(train[i:i+128],ev.raw.graph_kernel) for i in range(0,len(train),128))
    for cc,qr in parts:cases+=cc;chunks.append(qr)
    qtrain=vstack(chunks).tocsr()
    y=np.stack([np.r_[inventory(c),np.count_nonzero(np.triu(c.adjacency,1))-len(c.atoms)+1] for c in cases])
    count=CountHead(.01).fit(qtrain,y)
    inv=count.predict(np.stack([c['q'] for c in conditions]))
    norms=np.asarray(qtrain.multiply(qtrain).sum(1)).ravel();tasks=[];start=time.perf_counter()
    indices=np.arange(32,field.input_feature_dimension);cap=field.number_of_rows_per_example
    for j,(c,pr) in enumerate(zip(conditions,inv)):
        n,e=c['n'],c['e'];v=c['q']
        ac=project_integer_counts(pr[1:1+len(ELEMENTS)],n);bc=project_integer_counts(pr[1+len(ELEMENTS):-1],e)
        same=np.flatnonzero((y[:,0]==n)&(y[:,0]-1+y[:,-1]==e));pool=same if len(same) else np.arange(len(cases))
        dist=norms+v@v-2*np.asarray(qtrain@v).ravel();bi=int(pool[np.argmin(dist[pool])])
        near=qtrain[bi].toarray()[0]
        c.update(nearest_training_l2=relative(near,v),nearest_training_cosine=cosine(near,v),nearest_training_count_match=bool(len(same)))
        cond=torch.as_tensor(ys.transform(np.r_[v,n,e][None]),dtype=torch.float32)
        rproj=ev.raw.node_kernel.graph_projection(v[None])[0]
        goal=torch.as_tensor((rproj*xs.scale_[indices]+n*xs.min_[indices])[None],dtype=torch.float32)
        qr=torch.as_tensor(v[None]/qmax,dtype=torch.float32)
        for draw in range(draws):
            # Shared stochastic seed along each path gives a coupled draw;
            # independent draws still use distinct seeds.
            s=seed+c['arc']*1000+draw
            z=proposal.sample(cond,np.array([n]),capacity=cap,generator=torch.Generator().manual_seed(s))
            for it,variant in ((0,'sequential_projected'),(5,'sequential_joint_5')):
                refined=field.generate(cond,total_steps=it,initial_embeddings=z.embeddings,
                    initial_node_mask=z.presence_mask,refinement_noise_scale=0.,
                    refinement_step_size=.01,additive_feature_indices=indices,additive_sum_target=goal)
                pa,pd,pe=typed.predict(refined,qr,z.presence_mask)
                pa=pa.detach().numpy()[0,:n];pd=pd.detach().numpy()[0,:n];pe=pe.detach().numpy()[0,:n,:n]
                desired=np.repeat(np.arange(len(ac)),ac);i,jj=linear_sum_assignment(-np.log(np.maximum(pa[:,desired],1e-8)))
                atoms=np.empty(n,int);atoms[i]=desired[jj];u,w=np.triu_indices(n,1)
                raw=xs.inverse_transform(refined.detach().numpy()[0,:n])
                zz=ev.node_scaler.transform(raw).astype(np.float32)
                tasks.append((c,(atoms,zz,pe[u,w],pd,bc),budget,s,draw,variant,(q[c['endpoint_a']],q[c['endpoint_b']])))
        if (j+1)%16==0:print(f"Neural proposals {j+1}/{len(conditions)}",flush=True)
    print(f"Neural arc proposals complete: {len(tasks)} in {time.perf_counter()-start:.1f}s",flush=True)
    with (output/"arc-packets.pkl").open("wb") as f:cloudpickle.dump(tasks,f)
    import psutil,gc
    del parts,chunks,cases,qtrain,field,proposal,typed,ev
    gc.collect()
    w=max(1,min(workers,len(tasks),int(max(1,psutil.virtual_memory().available-2*1024**3)//(450*1024**2+2*path.stat().st_size))))
    rows=[];now=time.perf_counter();print(f"Neural arc reconstruction {w} workers",flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=w,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as='generator_unordered')(
            delayed(evaluate)(*task) for task in tasks)
        for j,r in enumerate(stream,1):
            rows.append(r)
            if j%8==0:print(f"Neural arc reconstruction {j}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
            if j%32==0:write_json_gz(output/'partial-arc.json.gz',dict(rows=rows))
    rows.sort(key=lambda r:(r['arc'],r['generator'],r['draw'],r['step']))
    metadata=dict(train_size=4000,draws=draws,steps=steps,budget=budget,
        pairs=[dict(arc=k,a=target_smiles[i],b=target_smiles[j],same_counts=s,endpoint_cosine=c) for k,(i,j,s,c) in enumerate(pairs)],
        conditions=[dict(c,q=c['q'].tolist()) for c in conditions],method='Sequential projected NodeField vs 5 joint steps, same refined typed decoder')
    write_json_gz(output/'arc-results.json.gz',dict(metadata=metadata,rows=rows));(output/'partial-arc.json.gz').unlink(missing_ok=True)
    print(f"COMPLETE {len(rows)} neural arc outcomes",flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','scalers','cohort','query-cohort','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=9);p.add_argument('--draws',type=int,default=2)
    p.add_argument('--per-class',type=int,default=4);p.add_argument('--budget',type=int,default=64)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--seed',type=int,default=914)
    a=p.parse_args();run(a.source,a.scalers,a.cohort,a.query_cohort,a.output,a.steps,a.draws,a.per_class,a.budget,a.workers,a.seed)
