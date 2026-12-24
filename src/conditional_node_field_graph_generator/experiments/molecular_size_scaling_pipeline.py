"""Real size-expanded joint-set pipeline, warm start and generation timing.

All proposal generation and inventory prediction see only the NSPPK vector.
Reference graphs are used for the initial query encoding and evaluation only.
Benchmark inference in three equivalent deterministic execution modes: fully
padded single requests, active-size single requests, and equal-size batches.
The CPU graph realization search remains a separate stage.
"""
from __future__ import annotations
import argparse,json,time,statistics,collections
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.optimize import linear_sum_assignment
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,slot_labels,load_frozen
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS,typed_graph
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import exact_graph_counts
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_full_field

SOURCE=Path('.artifacts/molecular_nsppk_additive_fresh_16k')
SCALERS=Path('.artifacts/molecular_field_energy_16k/scalers.pkl')
OLD=Path('.artifacts/molecular_joint_set_30k')
ROOT=Path('.artifacts/molecular_size_scaling')

def expand_checkpoint(source,dest,capacity=38,seed=914):
    """Grow only the slot table, preserving deterministic old-model outputs.

    Since the previous model normalized N and E by its capacity, rescale the
    two corresponding incoming linear weights to preserve their old function.
    New slots are initialized from existing slot statistics; they need training.
    """
    ck=torch.load(source,map_location='cpu',weights_only=True)
    old=ConditionalJointSet(**ck['config']).eval();old.load_state_dict(ck['state'],strict=True)
    original=old.capacity
    if capacity<original:raise ValueError('Cannot shrink a trained slot table')
    cfg={**ck['config'],'capacity':capacity};state={k:v.clone() for k,v in ck['state'].items()}
    slots=state['slot'];g=torch.Generator().manual_seed(seed)
    extra=slots.mean(0)+torch.randn((capacity-original,slots.shape[1]),generator=g)*slots.std(0,unbiased=False).clamp_min(1e-4)
    state['slot']=torch.cat((slots,extra),0)
    state['condition.0.weight'][:,-2:]*=capacity/original
    new=ConditionalJointSet(**cfg).eval();new.load_state_dict(state,strict=True)
    # Controlled input comparison, not a molecular reconstruction claim.
    q=torch.randn(4,cfg['q_dim'],generator=g)*.1;goal=torch.randn(4,cfg['node_dim']-cfg['local_dim'],generator=g)
    n=torch.tensor([6,12,16,20]);e=n+1;counts=torch.zeros(4,len(ELEMENTS));counts[:,0]=n.float()
    with torch.no_grad():
        a,mask=old(q,goal,n,e,counts,torch.as_tensor(slot_labels(counts.numpy(),original)))
        b,mask2=new(q,goal,n,e,counts,torch.as_tensor(slot_labels(counts.numpy(),original)))
    max_error=float((a-b).abs().max());assert torch.allclose(a,b,atol=2e-5,rtol=2e-5),max_error
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save({**ck,'config':cfg,'state':state,'expanded_from':original,'max_old_output_error':max_error},dest)
    print(f'Expanded {original} -> {capacity}; deterministic old-size output max absolute difference {max_error:.3g}',flush=True)

def synchronize(device):
    if str(device)=='mps':torch.mps.synchronize()
    elif str(device).startswith('cuda'):torch.cuda.synchronize()

def load_pipeline(model_dir,checkpoint,device='cpu',source=SOURCE,scalers=SCALERS,decoder_path=None):
    dev=torch.device(device);model_dir=Path(model_dir);source=Path(source)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    ck=torch.load(model_dir/checkpoint,map_location='cpu',weights_only=True)
    if ck['training_signature']!=sig:raise ValueError('Inventory/model training cohort mismatch')
    net=ConditionalJointSet(**ck['config']).to(dev).eval();net.load_state_dict(ck['state'])
    decoder,xs,ys,scale,bias=load_frozen(source,scalers,ev,dev)
    if decoder_path is not None:decoder.load_state_dict(torch.load(decoder_path,map_location=dev,weights_only=True),strict=True);decoder.eval()
    qscale=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));qscale=np.where(qscale>0,qscale,1.)
    return ev,inv,net,decoder,scale,bias,qscale,dev

def make_inputs(ev,inv,net,q):
    """The generation entry point is the raw descriptor, not a molecule."""
    q=np.asarray(q,np.float32);ns,es,_=exact_graph_counts(q)
    if np.any(ns>net.capacity):raise ValueError('Requested size exceeds learned slot capacity')
    p=inv.predict(q);counts=np.stack([project_integer_counts(v[1:1+len(ELEMENTS)],int(n)) for v,n in zip(p,ns)])
    bonds=np.stack([project_integer_counts(v[1+len(ELEMENTS):-1],int(e)) for v,e in zip(p,es)])
    local=net.local_dim;goal=(ev.raw.node_kernel.graph_projection(q)-ns[:,None]*ev.node_scaler.mean_[local:])/ev.node_scaler.scale_[local:]
    return ns,es,counts,bonds,goal.astype(np.float32)

def infer_batch(net,decoder,scale,bias,qscale,device,q,ns,es,counts,bonds,goal,width,use_upper=True):
    """Return exact real-node vectors and typed pair probabilities; no reference graph."""
    qscaled=torch.as_tensor(q/qscale,dtype=torch.float32,device=device)
    nt=torch.as_tensor(ns,dtype=torch.long,device=device);et=torch.as_tensor(es,dtype=torch.float32,device=device)
    ct=torch.as_tensor(counts,dtype=torch.float32,device=device);gt=torch.as_tensor(goal,dtype=torch.float32,device=device)
    slots=torch.as_tensor(slot_labels(counts,width),device=device)
    from conditional_node_field_graph_generator.joint_generation import infer_joint_batch
    prediction=infer_joint_batch(net,decoder,qscaled,nt,et,ct,slots,gt,
        head_transform=lambda z:z*scale+bias,use_upper=use_upper,
        synchronize=lambda:synchronize(device))
    z,atom,degree,prob=prediction.nodes,prediction.label_probabilities,prediction.degrees,prediction.edge_probabilities
    node_time,typed_time=prediction.node_seconds,prediction.head_seconds
    # Transfer at once for exact CPU inventory assignment and graph solve.
    start=time.perf_counter();z=z.detach().cpu().numpy();atom=atom.detach().cpu().numpy();degree=degree.detach().cpu().numpy();prob=prob.detach().cpu().numpy()
    packets=[]
    for i,n in enumerate(ns):
        n=int(n);e=int(es[i]);p=atom[i,:n];desired=np.repeat(np.arange(len(ELEMENTS)),counts[i]);ri,ci=linear_sum_assignment(-np.log(np.maximum(p[:,desired],1e-9)))
        aa=np.empty(n,int);aa[ri]=desired[ci];u,v=np.triu_indices(n,1)
        packets.append(dict(atoms=aa,z=z[i,:n].astype(np.float32),q=q[i],prob=prob[i,u,v],degree=degree[i,:n],edge_target=e,required_edges=e,bonds=bonds[i],active_n=n,atom_prob=p,atom_inventory=counts[i]))
    return packets,dict(node_ms=1000*node_time,typed_ms=1000*typed_time,packet_ms=1000*(time.perf_counter()-start))

def infer_queries(pipeline,q,mode,inputs=None):
    ev,inv,net,decoder,scale,bias,qscale,dev=pipeline
    start=time.perf_counter();size,edges,count,bond,goal=make_inputs(ev,inv,net,q) if inputs is None else inputs
    inventory_ms=1000*(time.perf_counter()-start)
    if mode in ('legacy_padded_single','padded_single'):groups=[np.array([i]) for i in range(len(q))];widths=[net.capacity]*len(groups)
    elif mode=='active_single':groups=[np.array([i]) for i in range(len(q))];widths=size.tolist()
    elif mode=='active_batch':groups=[np.flatnonzero(size==n) for n in np.unique(size)];widths=[int(size[ix[0]]) for ix in groups]
    else:raise ValueError(mode)
    out=[None]*len(q);timings=[]
    for ix,w in zip(groups,widths):
        start=time.perf_counter();pack,t=infer_batch(net,decoder,scale,bias,qscale,dev,q[ix],size[ix],edges[ix],count[ix],bond[ix],goal[ix],w,use_upper=mode!='legacy_padded_single')
        t.update(total_ms=1000*(time.perf_counter()-start),n=int(size[ix[0]]),batch_size=len(ix),width=int(w),mode=mode)
        for i,p in zip(ix,pack):out[int(i)]=p
        timings.append(t)
    return out,timings,inventory_ms

def compare_packets(baseline,other):
    errors=collections.defaultdict(float);same=0
    for a,b in zip(baseline,other):
        same+=int(np.array_equal(a['atoms'],b['atoms']))
        for k in ('z','prob','degree','atom_prob'):
            errors[k]=max(errors[k],float(np.max(np.abs(a[k]-b[k]))))
    return {**errors,'same_assigned_inventory':same,'requests':len(baseline)}

def query_targets(cohort,limit_per_bin=None,max_n=None):
    m=read_json_gz(cohort);seen=collections.Counter();targets=[];meta=[]
    for t in m['target_metadata']:
        if max_n is not None and t['n']>max_n:continue
        if limit_per_bin and seen[t['bin']]>=limit_per_bin:continue
        c=parse_large(t['smiles']);assert c is not None and len(c.atoms)==t['n']
        targets.append(c);meta.append(t);seen[t['bin']]+=1
    return m,targets,meta

def benchmark(model_dir,checkpoint,cohort,out,device='cpu',repeats=5,threads=2):
    torch.set_num_threads(threads);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pipe=load_pipeline(model_dir,checkpoint,device);ev,_,net,*_=pipe
    m,targets,meta=query_targets(cohort,max_n=net.capacity)
    q=fast_graph_transform([typed_graph(c.atoms,c.adjacency) for c in targets],ev.raw.graph_kernel).toarray().astype(np.float32)
    # A query is a raw input. Timed inference excludes reference encoding.
    inputs=make_inputs(ev,pipe[1],net,q);modes=['legacy_padded_single','padded_single','active_single','active_batch'];reference=None;comparisons={};data=[]
    for mode in modes:
        pack,_,_=infer_queries(pipe,q,mode,inputs)
        if reference is None:reference=pack
        comparisons[mode]=compare_packets(reference,pack)
        assert all(comparisons[mode][k]<2e-4 for k in ('z','prob','degree','atom_prob')),comparisons[mode]
    rng=np.random.default_rng(914)
    for rep in range(repeats):
        for mode in rng.permutation(modes):
            p,rows,_=infer_queries(pipe,q,mode,inputs)
            for r in rows:r.update(repeat=rep,device=device)
            data.extend(rows)
    df=pd.DataFrame(data);df.to_csv(out/'proposal_inference.csv',index=False)
    agg=df.groupby(['repeat','mode']).agg(total_ms=('total_ms','sum'),node_ms=('node_ms','sum'),typed_ms=('typed_ms','sum'),packet_ms=('packet_ms','sum'),graphs=('batch_size','sum')).reset_index()
    summary=agg.groupby('mode').median(numeric_only=True).drop(columns='repeat');summary['ms_per_graph']=summary.total_ms/summary.graphs
    summary.to_csv(out/'proposal_inference_summary.csv')
    artifact=dict(device=device,threads=threads,capacity=net.capacity,repeats=repeats,requests=len(q),checkpoint=checkpoint,comparisons=comparisons)
    (out/'proposal_equivalence.json').write_text(json.dumps(artifact,indent=2)+'\n');print(summary.to_string(),flush=True);print(artifact,flush=True)

def evaluate(model_dir,checkpoint,cohort,out,device='cpu',limit_per_bin=4,budget=64,workers=4,old_manifest=Path('.artifacts/molecular_nsppk_extended/cohort.json.gz'),decoder_path=None,decode_policy='all_pairs',method='both',feedback_mode='direct',feedback_critic=None,feedback_scale=None,feedback_direct_fraction=.5):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import resolve_feedback_config
    feedback=resolve_feedback_config(feedback_mode,feedback_critic,feedback_scale,feedback_direct_fraction)
    torch.set_num_threads(2);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pipe=load_pipeline(model_dir,checkpoint,device,decoder_path=decoder_path);ev,inv,net,*_=pipe
    m,targets,meta=query_targets(cohort,limit_per_bin,net.capacity)
    # Conservative novelty union: both the original 30k and expanded training.
    old=read_json_gz(old_manifest);ev.train_smiles=set(old['train'][:30000])|set(m['train'])
    ev_path=out/'evaluation-model.pkl'
    with ev_path.open('wb') as f:cloudpickle.dump(ev,f)
    print('Generating',len(targets),'molecules, sizes',[t['n'] for t in meta],flush=True)
    qtimes=[];qs=[]
    for t in targets:
        start=time.perf_counter();q=fast_graph_transform([typed_graph(t.atoms,t.adjacency)],ev.raw.graph_kernel).toarray()[0].astype(np.float32)
        qtimes.append(1000*(time.perf_counter()-start));qs.append(q)
    q=np.stack(qs)
    start=time.perf_counter();pack,timings,inv_ms=infer_queries(pipe,q,'active_batch');proposal_wall=time.perf_counter()-start
    pd.DataFrame(timings).to_csv(out/'generation_proposals.csv',index=False)
    by_size={r["n"]:r["total_ms"]/r["batch_size"]+inv_ms/len(q) for r in timings}
    tasks=[];seed=914
    for i,(p,t,info,qt) in enumerate(zip(pack,targets,meta,qtimes)):
        assert len(p['atoms'])==info['n']==int(p['q'][0])
        # The following uses the reference only to evaluate the already-generated node set.
        true_z,_=ev.encode_batch(t.atoms,[t.adjacency],graph=False);true_z=true_z[0]
        cost=((p['z'][:,None,:]-true_z[None,:,:])**2).mean(-1)
        ri,ci=linear_sum_assignment(cost+.1*(p['atoms'][:,None]!=t.atoms[None,:]))
        target_node_rmse=float(np.sqrt(cost[ri,ci].mean()))
        l=net.local_dim;goal=(ev.raw.node_kernel.graph_projection(p['q'][None])[0]-len(p['atoms'])*ev.node_scaler.mean_[l:])/ev.node_scaler.scale_[l:]
        sum_err=float(np.linalg.norm(p['z'][:,l:].sum(0)-goal)/max(np.linalg.norm(goal),1e-12))
        r=dict(target_id=i,draw=0,variant=checkpoint.removesuffix('.pt'),target_smiles=t.smiles,target_n=int(info['n']),target_bin=info['bin'],predicted_n=len(p['atoms']),predicted_cycle_rank=int(p['edge_target'])-len(p['atoms'])+1,query_encode_ms=qt,proposal_ms_per_graph=by_size[info['n']],target_node_rmse=target_node_rmse,projected_sum_rel_error=sum_err)
        if decode_policy not in ('all_pairs','adaptive'):raise ValueError(decode_policy)
        p['decode_policy']=decode_policy
        p.update(feedback)
        if method=='node_raw':p['reconstruction_methods']=('graph_raw_plus_feasibility',)
        elif method=='raw_only':p['reconstruction_methods']=('graph_raw_only_feasibility',)
        elif method!='both':raise ValueError(method)
        tasks.append((p,t,r))
    with (out/'proposal-packets.pkl').open('wb') as f:cloudpickle.dump(dict(tasks=tasks,budget=budget,seed=seed),f)
    results=[];now=time.perf_counter()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator_unordered',batch_size=1,initializer=initialize_model,initargs=(str(ev_path.resolve()),))(
            delayed(evaluate_full_field)(p,t,r,budget,seed+r['target_id']) for p,t,r in tasks)
        for i,rows in enumerate(stream,1):
            results.extend(rows)
            if i%4==0 or i==len(tasks):print(f'Reconstructed {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s',flush=True)
            if i%8==0:write_json_gz(out/'partial.json.gz',dict(rows=results))
    search_wall=time.perf_counter()-now;results.sort(key=lambda r:(r['target_id'],r['method']))
    write_json_gz(out/'generation.json.gz',dict(metadata=dict(checkpoint=checkpoint,decoder_path=str(decoder_path) if decoder_path else None,decode_policy=decode_policy,reconstruction_method=method,feedback=feedback,capacity=net.capacity,device=device,budget=budget,workers=workers,queries=len(targets),proposal_wall_seconds=proposal_wall,inventory_ms=inv_ms,reconstruction_wall_seconds=search_wall),rows=results))
    (out/'partial.json.gz').unlink(missing_ok=True)
    df=pd.DataFrame(results);df['cosine_all']=df.graph_cosine.fillna(0);df['exact_ne']=df.valid & (df.realized_n==df.target_n) & (df.realized_edges==df.target_n-1+df.predicted_cycle_rank);df['valid_novel']=df.valid & df.novel.eq(True)
    s=df.groupby(['target_bin','method'],sort=False).agg(n=('target_n','mean'),requests=('valid','size'),valid=('valid','sum'),valid_novel=('valid_novel','sum'),exact_ne=('exact_ne','sum'),median_seconds=('seconds','median'),median_evaluated=('evaluated','median'),cosine_all=('cosine_all','mean'),raw_l2_valid=('raw_relative_l2','mean'),query_encode_ms=('query_encode_ms','median'),proposal_ms_per_graph=('proposal_ms_per_graph','median'),target_node_rmse=('target_node_rmse','mean'),projected_sum_max_rel_error=('projected_sum_rel_error','max')).reset_index()
    s.to_csv(out/'generation_summary.csv',index=False);print(s.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='action',required=True)
    x=sp.add_parser('expand');x.add_argument('--source',type=Path,default=OLD/'joint_set_realizable.pt');x.add_argument('--dest',type=Path,default=ROOT/'expanded-warm-start.pt');x.add_argument('--capacity',type=int,default=38)
    for mode in ('benchmark','evaluate'):
        x=sp.add_parser(mode);x.add_argument('--model-dir',type=Path,required=True);x.add_argument('--checkpoint',default='joint_set_realizable.pt');x.add_argument('--cohort',type=Path,default=ROOT/'cohort.json.gz');x.add_argument('--out',type=Path,required=True);x.add_argument('--device',default='cpu')
        if mode=='benchmark':x.add_argument('--repeats',type=int,default=5);x.add_argument('--threads',type=int,default=2)
        else:x.add_argument('--limit-per-bin',type=int,default=4);x.add_argument('--budget',type=int,default=64);x.add_argument('--workers',type=int,default=4);x.add_argument('--decoder-path',type=Path);x.add_argument('--decode-policy',choices=['all_pairs','adaptive'],default='all_pairs');x.add_argument('--method',choices=['both','node_raw','raw_only'],default='both');x.add_argument('--feedback-mode',choices=['direct','critic','hybrid'],default='direct');x.add_argument('--feedback-critic',type=Path);x.add_argument('--feedback-scale',type=float);x.add_argument('--feedback-direct-fraction',type=float,default=.5)
    a=p.parse_args()
    if a.action=='expand':expand_checkpoint(a.source,a.dest,a.capacity)
    elif a.action=='benchmark':benchmark(a.model_dir,a.checkpoint,a.cohort,a.out,a.device,a.repeats,a.threads)
    else:evaluate(a.model_dir,a.checkpoint,a.cohort,a.out,a.device,a.limit_per_bin,a.budget,a.workers,decoder_path=a.decoder_path,decode_policy=a.decode_policy,method=a.method,feedback_mode=a.feedback_mode,feedback_critic=a.feedback_critic,feedback_scale=a.feedback_scale,feedback_direct_fraction=a.feedback_direct_fraction)
