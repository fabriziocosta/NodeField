"""Few-round learned graph refinement. Selection uses frozen reverse error only."""
from pathlib import Path
import argparse,json,time,itertools
import numpy as np
import pandas as pd
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.optimize import linear_sum_assignment
from conditional_node_field_graph_generator.experiments.artificial_joint_data import encode_graphs
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,predict_conditions
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed, solve_generic
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph,flatten_parameter_records
from conditional_node_field_graph_generator.experiments.evaluate_node_set_guidance import load_est
from conditional_node_field_graph_generator.graph_denoiser import ConditionalGraphDenoiser

_CACHE={}
def worker(spec,rep_path,models_paths,judge_path,independent_paths,anchors,rounds,initial_record=None):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);torch.set_num_threads(1)
    p,q,i,draw=spec;rep_key=str(rep_path)
    if rep_key not in _CACHE:_CACHE[rep_key]=load_trusted_artifact(open(rep_path,'rb'))
    rep=_CACHE[rep_key];judge_key=str(judge_path)
    if judge_key not in _CACHE:_CACHE[judge_key]=load_est(judge_path)
    judge=_CACHE[judge_key];independent=[]
    for path in independent_paths:
        if str(path) not in _CACHE:_CACHE[str(path)]=load_est(path)
        independent.append(_CACHE[str(path)])
    models={}
    for path in models_paths:
        if str(path) not in _CACHE:
            ck=torch.load(path,map_location='cpu',weights_only=True);m=ConditionalGraphDenoiser(**ck['config']).eval();m.load_state_dict(ck['state']);_CACHE[str(path)]=m.requires_grad_(False)
        models[path.stem]=_CACHE[str(path)]
    start_initial=time.perf_counter()
    if initial_record is None:
        label=p['atom_prob'].argmax(-1);a,_=solve_generic(p['prob'],p['degree'],p['e'])
    else:
        # Transfer on an already selected graph: no new initializer or hidden
        # topology; use only its visible current typed graph and given q.
        label=np.array([v for _,v in sorted(initial_record['nodes'])],dtype=int)
        a=np.zeros((len(label),len(label)),dtype=int)
        for u,v,t in initial_record['edges']:a[u,v]=a[v,u]=t+1
        p=dict(e=len(initial_record['edges']),z=encode_graphs(rep,[graph_from_typed(a,label)])[0])
    q_t=torch.tensor(q[None],dtype=torch.float32);mask=torch.ones((1,len(label)),dtype=torch.bool)
    def state(l,a):
        g=graph_from_typed(a,l);z=encode_graphs(rep,[g])[0];x=torch.tensor(z[None],dtype=torch.float32)
        with torch.no_grad():prediction=judge(x,mask);err=float(((prediction-q_t)/judge.q_std).square().mean());indep=float(torch.stack([(m(x,mask)-q_t).abs().mean() for m in independent]).mean())
        cost=((z[:,None,:]-p['z'][None,:,:])**2).mean(-1);u,v=linear_sum_assignment(cost);anchor=float(cost[u,v].mean());judge_mae=float((prediction-q_t).abs().mean());return dict(l=l,a=a,x=x,err=err,indep=indep,anchor=anchor,judge_mae=judge_mae)
    initial=state(label,a);initial_seconds=time.perf_counter()-start_initial;results=[];trajectories= {};first_proposals={}
    for name,m in models.items():
        for weight in anchors:
            current=initial;path=[];accepted=0;calls=0;score_calls=1;began=time.perf_counter()
            for step in range(1,max(rounds)+1):
                with torch.no_grad():lp,degree,prob=m.predict(current['x'],mask,q_t,torch.tensor(current['l'][None],dtype=torch.long),torch.from_numpy(current['a'][None]).long())
                candidate_a,_=solve_generic(prob[0].numpy(),degree[0].numpy(),p['e']);calls+=1
                # Two generic options: predicted labels or preserve current labels.
                # Same solved typed adjacency; no rule projects label counts.
                options=[state(lp[0].argmax(-1).numpy(),candidate_a)]
                score_calls+=1
                if not np.array_equal(options[0]['l'],current['l']):options.append(state(current['l'],candidate_a));score_calls+=1
                if step==1 and name not in first_proposals:first_proposals[name]=options[0]
                cost=lambda s:s['err']+weight*s['anchor'];proposal=min(options,key=cost)
                improved=cost(proposal)<cost(current)-1e-7
                if improved:current=proposal;accepted+=1
                elapsed=initial_seconds+time.perf_counter()-began
                path.append((step,current,accepted,calls,score_calls,elapsed))
                # The head is deterministic; rejected state would propose
                # exactly the same graph again. Stop without spending budget.
                if not improved:
                    path.extend((k,current,accepted,calls,score_calls,elapsed) for k in range(step+1,max(rounds)+1));break
            trajectories[(name,weight)]=path
    # Exact grammar is evaluated only AFTER every learned selection/acceptance
    # decision. No row-level true score is exposed to the denoising policy.
    def record(method,s,accepted,calls,score_calls,elapsed):
        g=graph_from_typed(s['a'],s['l']);r=score_graph(q,g);r.update(method=method,condition=q.tolist(),sample=i,draw=draw,heldout=True,seed=914+i*100+draw,reverse_score=s['err'],judge_mae=s['judge_mae'],independent_mae=s['indep'],node_mse=s['anchor'],accepted=accepted,evaluated=calls,reverse_evals=score_calls,seconds=elapsed,nodes=[[k,int(v)] for k,v in enumerate(s['l'])],edges=[[int(u),int(v),int(s['a'][u,v]-1)] for u,v in zip(*np.where(np.triu(s['a'],1)>0))]);return r
    results.append(record('initial',initial,0,0,1,initial_seconds))
    for (name,w),path in trajectories.items():
        for step,s,acc,calls,score_calls,elapsed in path:
            if step in rounds:results.append(record(f'{name}_anchor{w:g}_round{step}',s,acc,calls,score_calls,elapsed))
    for name,s in first_proposals.items():results.append(record(f'{name}_raw_first_diagnostic',s,0,1,2,float('nan')))
    # JSON-safe missing timing on diagnostic rows (not a selected arm).
    for r in results:
        if not np.isfinite(r['seconds']):r['seconds']=None
    return results

def evaluate(args):
    torch.set_num_threads(2);d=np.load(args.data/f'{args.split}.npz');qs,idx=np.unique(d['q'],axis=0,return_index=True);spec=[]
    if args.learned_slots:
        from joblib import load
        from conditional_node_field_graph_generator.experiments.train_learned_inventory_joint_set import load_models as load_inventory_models
        from conditional_node_field_graph_generator.joint_generation import predict_joint_packets
        net,head=load_inventory_models(args.models,args.variant,head_variant=args.head_variant);inventory=load(args.inventory);ns=d['n'][idx];es=d['e'][idx];counts=np.stack([inventory.predict_groups(q,int(n)) for q,n in zip(qs,ns)])
        generate=lambda seed:predict_joint_packets(net.set_model,head,qs,ns,es,condition_scale=net.q_scale,inventory_counts=counts,draw_seed=seed)
    else:
        net,head=load_models(args.models,args.variant,head_variant=args.head_variant);assert not net.motif_slots
        generate=lambda seed:predict_conditions(net,head,qs,draw_seed=seed)
    for draw in range(args.draws):
        packets=generate(914+draw)
        spec.extend((p,q,i,draw) for i,(p,q) in enumerate(zip(packets,qs)))
    rows=[];start=time.perf_counter();args.output.mkdir(parents=True,exist_ok=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for i,r in enumerate(Parallel(n_jobs=args.workers,return_as='generator_unordered',batch_size=1)(delayed(worker)(s,args.data/'representation.pkl',args.denoisers,args.judge,args.independent,args.anchors,args.rounds) for s in spec),1):
            rows.extend(r)
            if i%8==0 or i==len(spec):print('evaluated',i,'/',len(spec),'secs',round(time.perf_counter()-start,1),flush=True)
    for r in rows:r['heldout']=args.split in ('fresh','heldout')
    df=pd.DataFrame(rows);summary=df.groupby('method').agg(draws=('sample','size'),exact=('exact_class','mean'),grammar_error=('grammar_error','mean'),reverse_score=('reverse_score','mean'),judge_mae=('judge_mae','mean'),independent_mae=('independent_mae','mean'),node_mse=('node_mse','mean'),accepted=('accepted','mean'),evaluated=('evaluated','mean'),reverse_evals=('reverse_evals','mean'),median_seconds=('seconds','median')).reset_index();summary.to_csv(args.output/'summary.csv',index=False)
    if args.split=='classdev':
        candidates=summary[summary.method.str.contains('_round')].copy()
        candidates[['checkpoint','anchor_weight','max_rounds']]=candidates.method.str.extract(r'(.+)_anchor([0-9.]+)_round([0-9]+)')
        candidates['anchor_weight']=candidates.anchor_weight.astype(float);candidates['max_rounds']=candidates.max_rounds.astype(int)
        selected=candidates.sort_values(['reverse_score','evaluated','max_rounds','anchor_weight']).iloc[0]
        (args.output/'selected_policy.json').write_text(json.dumps(dict(checkpoint=selected.checkpoint,anchor=float(selected.anchor_weight),rounds=int(selected.max_rounds),classdev_reverse_score=float(selected.reverse_score),selection='min learned judge residual; tie fewer solves/rounds/smaller anchor'),indent=2)+'\n')
    flat,params=flatten_parameter_records(rows);flat.to_csv(args.output/'parameter_rows.csv',index=False);params.to_csv(args.output/'parameter_summary.csv',index=False)
    (args.output/'results.json').write_text(json.dumps(dict(split=args.split,rows=rows),allow_nan=False));print(summary.to_string(index=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();r=Path('.artifacts/artificial_joint_set/factorial_reverse');p.add_argument('--data',type=Path,default=r);p.add_argument('--models',type=Path,default=r/'models_whole');p.add_argument('--variant',default='joint_matched');p.add_argument('--head-variant',default='generic_head_matched_adapted');p.add_argument('--denoisers',type=Path,nargs='+',required=True);p.add_argument('--judge',type=Path,default=r/'node_set_condition_judge/estimator_916.pt');p.add_argument('--independent',type=Path,nargs='+',default=[r/'node_set_condition/estimator_914.pt',r/'node_set_condition/estimator_915.pt']);p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['classdev','fresh','heldout'],default='classdev');p.add_argument('--draws',type=int,default=2);p.add_argument('--workers',type=int,default=3);p.add_argument('--rounds',type=int,nargs='+',default=[1,2,4]);p.add_argument('--anchors',type=float,nargs='+',default=[0.,4.]);p.add_argument('--learned-slots',action='store_true');p.add_argument('--inventory',type=Path,default=r/'learned_inventory.pkl');evaluate(p.parse_args())
