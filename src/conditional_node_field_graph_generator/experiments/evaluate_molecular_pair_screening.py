"""Paired opt-in learned pair-screening quality and solver scaling on real queries.

Every variant uses the identical vector-only learned node set, predicted
N/E and inventory, typed atom/degree predictions, exact typed probabilities
on its retained pairs, solver constraints and initial time limit. Cheap
ranker masks K=6/8 are compared to unrestricted dense head and an additional
full-typed-probability K=6 screen. Explicit masks forbid omitted pairs. Failed
restricted runs retry the full dense head/solver; this extra time and outcome
are recorded separately. Four fixed targets per size bin also receive the
same 64-evaluation node+raw NSPPK reconstruction from each initializer.
"""
from __future__ import annotations
import argparse,collections,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import ROOT,load_pipeline,query_targets,infer_queries
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.experiments.molecular_pair_screening import predict_screened,candidate_mask
from conditional_node_field_graph_generator.experiments.benchmark_molecular_pair_screening import load_ranker
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model


def prepare(args):
    torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=True)
    model_dir=args.model_dir;decoder_path=model_dir/'typed_proposal_expanded.pt'
    pipe=load_pipeline(model_dir,'joint_set_realizable.pt','cpu',decoder_path=decoder_path)
    ev,inv,net,decoder,scale,bias,qscale,device=pipe
    manifest,targets,meta=query_targets(args.cohort,max_n=net.capacity)
    old=read_json_gz(args.old_manifest);ev.train_smiles=set(old['train'][:30000])|set(manifest['train'])
    ev_path=args.output/'evaluation-model.pkl'
    with ev_path.open('wb') as f:cloudpickle.dump(ev,f)
    q=fast_graph_transform([typed_graph(t.atoms,t.adjacency) for t in targets],ev.raw.graph_kernel).toarray().astype(np.float32)
    base,_,_=infer_queries(pipe,q,'active_batch');ranker=load_ranker(args.ranker,device,args.model_dir)
    chosen=collections.Counter();tasks=[];times=[];start=time.perf_counter()
    for i,(p,t,info) in enumerate(zip(base,targets,meta)):
        n=len(p['atoms']);u,v=np.triu_indices(n,1);mask=torch.ones((1,n),dtype=torch.bool,device=device)
        x=torch.as_tensor(p['z'][None],device=device)*scale+bias;qc=torch.as_tensor(p['q'][None]/qscale,dtype=torch.float32,device=device)
        # The original learned proposal z is held fixed, but a single-query
        # exact upper head is also evaluated to match each screened head's
        # numerical context and estimate operational per-query head latency.
        decoder.predict(x,qc,mask);s=time.perf_counter();atom,d,probs=decoder.predict(x,qc,mask);dense_time=1000*(time.perf_counter()-s)
        dense=dict(p,prob=probs[0,u,v].numpy(),degree=d[0].numpy(),atom_prob=atom[0].numpy())
        variants={'dense':dict(prob=dense['prob'],candidate_mask=None,head_ms=dense_time,max_retained_error=0.)}
        for k in args.ks:
            # Warm implementation and then measure with same deterministic x.
            predict_screened(decoder,ranker,x,qc,mask,k,spanning='connect');s=time.perf_counter();aa,dd,pp,keep,_=predict_screened(decoder,ranker,x,qc,mask,k,spanning='connect');dt=1000*(time.perf_counter()-s)
            km=keep[0,u,v].numpy();pr=pp[0,u,v].numpy();err=float(np.max(np.abs(pr[km]-dense['prob'][km])))
            assert err<2e-5 and np.max(np.abs(aa[0].numpy()-dense['atom_prob']))<2e-5 and np.max(np.abs(dd[0].numpy()-dense['degree']))<2e-5
            variants[f'learned_k{k}']=dict(prob=pr,candidate_mask=km,head_ms=dt,max_retained_error=err)
        if args.teacher_k:
            # Dense score screening is a separate comparator; no expensive
            # pair-MLP saving. Use exact typed maximum bond-vs-absence odds,
            # then the same cheap candidate union/connectivity policy.
            odds=(probs[...,1:].clamp_min(1e-6).log()-probs[...,:1].clamp_min(1e-6).log()).max(-1).values
            now=time.perf_counter();keep=candidate_mask(odds,mask,args.teacher_k,spanning='connect');dt=1000*(time.perf_counter()-now)
            variants[f'teacher_k{args.teacher_k}']=dict(prob=dense['prob'],candidate_mask=keep[0,u,v].numpy(),head_ms=dense_time+dt,max_retained_error=0.)
        refine=chosen[info['bin']]<args.refine_per_bin;chosen[info['bin']]+=1
        r=dict(target_id=i,target_n=n,target_bin=info['bin'],target_smiles=t.smiles,predicted_n=n,predicted_cycle_rank=int(p['edge_target'])-n+1)
        for name,var in variants.items():times.append(dict(target_id=i,n=n,variant=name,head_ms=var['head_ms'],total_pairs=len(u),candidate_pairs=len(u) if var['candidate_mask'] is None else int(var['candidate_mask'].sum()),max_retained_error=var['max_retained_error']))
        tasks.append((dense,variants,t,r,refine))
    with (args.output/'quality_packets.pkl').open('wb') as f:cloudpickle.dump(tasks,f)
    pd.DataFrame(times).to_csv(args.output/'quality_proposal_timing.csv',index=False)
    print('Prepared',len(tasks),'paired generated conditions in',round(time.perf_counter()-start,1),'s, refine',sum(x[-1] for x in tasks),flush=True)
    return tasks,ev_path


def evaluate_target(task,seconds,budget,seed):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import _EVAL_MODEL as ev
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph,molecule
    from conditional_node_field_graph_generator.experiments.benchmark_molecular_decoder_scaling import solver_cost
    p,variants,t,r,refine=task;atoms=p['atoms'];z=p['z'];q=p['q'];dense_a=None;dense_refined=None;records=[]
    u,v=np.triu_indices(len(atoms),1)
    def solve(prob,mask):
        diag={};start=time.perf_counter();a,b=solve_typed_graph(atoms,prob,p['degree'],p['edge_target'],bond_count_prior=p['bonds'],required_edge_count=p['required_edges'],time_limit=seconds,candidate_mask=mask,diagnostics=diag)
        return a,b,time.perf_counter()-start,diag
    for name,variant in variants.items():
        keep=variant['candidate_mask'];aa,a,dt,diag=solve(variant['prob'],keep)
        valid_restricted=a is not None and molecule(aa,a,allow_aromatic=True) is not None
        fallback=False;fallback_time=0.;fallback_diag={};restricted_time=dt
        if name!='dense' and not valid_restricted:
            fallback=True;aa,a,fallback_time,fallback_diag=solve(p['prob'],None)
        if name=='dense':dense_a=a
        total_pairs=len(u);candidates=total_pairs if keep is None else int(keep.sum())
        request=dict(r,variant=name,head_ms=float(variant['head_ms']),candidate_pairs=candidates,total_pairs=total_pairs,
            restricted_valid=bool(valid_restricted),fallback_used=bool(fallback),restricted_seconds=float(restricted_time),fallback_seconds=float(fallback_time),
            dense_fallback_head_ms=float(variants['dense']['head_ms']) if fallback and name.startswith('learned') else 0.,
            milp_calls=int(diag.get('milp_calls',0)),fallback_milp_calls=int(fallback_diag.get('milp_calls',0)),
            same_initial_as_dense=bool(a is not None and dense_a is not None and np.array_equal(a,dense_a)),
            dense_objective=solver_cost(p,a))
        rec=ev.score(aa,a,z,q,t,'initial',dt+fallback_time,0,request);records.append(rec)
        if refine and name!='teacher_k6' and not name.startswith('teacher_'):
            now=time.perf_counter();b,e=ev.refine(aa,a,z,q,'graph_raw_plus_feasibility',budget,seed+r['target_id']) if a is not None else (None,0)
            if name=='dense':dense_refined=b
            request=dict(request,same_refined_as_dense=bool(b is not None and dense_refined is not None and np.array_equal(b,dense_refined)))
            rec=ev.score(aa,b,z,q,t,'graph_raw_plus_feasibility',time.perf_counter()-now,e,request);records.append(rec)
    return records


def aggregate(rows,path):
    df=pd.DataFrame(rows);df['cosine_all']=df.graph_cosine.fillna(0);df['exact_ne']=df.valid&(df.realized_n==df.target_n)&(df.realized_edges==df.target_n-1+df.predicted_cycle_rank);df['valid_novel']=df.valid&df.novel.fillna(False).astype(bool)
    df['candidate_fraction']=df.candidate_pairs/df.total_pairs;df['head_and_solver_seconds']=df.restricted_seconds+df.fallback_seconds+(df.head_ms+df.dense_fallback_head_ms)/1000
    def summarize(groups):
        return df.groupby(groups,sort=False).agg(requests=('valid','size'),valid=('valid','sum'),valid_novel=('valid_novel','sum'),exact_ne=('exact_ne','sum'),restricted_valid=('restricted_valid','sum'),fallbacks=('fallback_used','sum'),same_initial=('same_initial_as_dense','sum'),cosine_all=('cosine_all','mean'),raw_l2_valid=('raw_relative_l2','mean'),candidate_pairs=('candidate_pairs','mean'),candidate_fraction=('candidate_fraction','mean'),median_head_ms=('head_ms','median'),median_solver_seconds=('restricted_seconds','median'),median_total_init_seconds=('head_and_solver_seconds','median'),mean_total_init_seconds=('head_and_solver_seconds','mean'),median_stage_seconds=('seconds','median'),median_evaluated=('evaluated','median'),mean_dense_objective=('dense_objective','mean')).reset_index()
    agg=summarize(['variant','method']);agg.to_csv(path/'quality_summary.csv',index=False);summarize(['target_bin','variant','method']).to_csv(path/'quality_by_size.csv',index=False)
    # Target-level paired differences on identical conditions; invalid cosine
    # contributes zero, L2 restricted to pairs where both are valid.
    comparisons=[];rng=np.random.default_rng(914)
    for method,g in df.groupby('method'):
        a=g[g.variant=='dense'].set_index('target_id')
        for name,b in g[g.variant!='dense'].groupby('variant'):
            b=b.set_index('target_id');ix=a.index.intersection(b.index)
            diff=b.loc[ix,'cosine_all'].to_numpy()-a.loc[ix,'cosine_all'].to_numpy();boot=np.mean(rng.choice(diff,size=(3000,len(diff)),replace=True),axis=1)
            pair_ix=ix[a.loc[ix,'valid'].to_numpy()&b.loc[ix,'valid'].to_numpy()]
            l2=(b.loc[pair_ix,'raw_relative_l2']-a.loc[pair_ix,'raw_relative_l2']).to_numpy(float)
            boot_l2=np.mean(rng.choice(l2,size=(3000,len(l2)),replace=True),axis=1) if len(l2) else np.array([np.nan])
            comparisons.append(dict(method=method,variant=name,n=len(ix),paired_valid=len(pair_ix),cos_delta=float(diff.mean()),cos_ci_low=float(np.quantile(boot,.025)),cos_ci_high=float(np.quantile(boot,.975)),l2_delta=float(l2.mean()) if len(l2) else np.nan,l2_ci_low=float(np.quantile(boot_l2,.025)),l2_ci_high=float(np.quantile(boot_l2,.975))))
    pd.DataFrame(comparisons).to_csv(path/'quality_paired.csv',index=False);print(agg.to_string(index=False),flush=True)


def run(args):
    tasks,ev_path=prepare(args);rows=[];start=time.perf_counter()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=args.workers,return_as='generator_unordered',batch_size=1,initializer=initialize_model,initargs=(str(ev_path.resolve()),))(
            delayed(evaluate_target)(t,args.time_limit,args.budget,args.seed) for t in tasks)
        for i,r in enumerate(stream,1):
            rows.extend(r)
            if i%4==0 or i==len(tasks):print('Quality reconstructed',i,'/',len(tasks),'elapsed',round(time.perf_counter()-start,1),flush=True)
            if i%8==0:write_json_gz(args.output/'quality_partial.json.gz',dict(rows=rows,complete_targets=i))
    rows.sort(key=lambda r:(r['target_id'],r['variant'],r['method']))
    write_json_gz(args.output/'quality.json.gz',dict(metadata=dict(targets=len(tasks),refine_targets=sum(t[-1] for t in tasks),budget=args.budget,ks=args.ks,teacher_k=args.teacher_k,time_limit=args.time_limit,seed=args.seed,ranker=str(args.ranker),workers=args.workers,wall_seconds=time.perf_counter()-start,spanning_policy='top-k union plus spanning tree only if disconnected'),rows=rows))
    (args.output/'quality_partial.json.gz').unlink(missing_ok=True);aggregate(rows,args.output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,default=ROOT/'expanded_model');p.add_argument('--output',type=Path,default=ROOT/'pair_screening');p.add_argument('--cohort',type=Path,default=ROOT/'cohort.json.gz');p.add_argument('--old-manifest',type=Path,default=Path('.artifacts/molecular_nsppk_extended/cohort.json.gz'));p.add_argument('--ranker',type=Path,default=ROOT/'pair_screening/pair_ranker_truth0.7.pt');p.add_argument('--ks',type=int,nargs='+',default=[6,8]);p.add_argument('--teacher-k',type=int,default=6);p.add_argument('--workers',type=int,default=6);p.add_argument('--time-limit',type=float,default=4.);p.add_argument('--budget',type=int,default=64);p.add_argument('--refine-per-bin',type=int,default=4);p.add_argument('--seed',type=int,default=914);a=p.parse_args();run(a)
