"""Held-out timing/quality of locked reverse-search teacher; no training here."""
from pathlib import Path
import argparse,json,time
import pandas as pd
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,predict_conditions
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed, solve_generic
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph,flatten_parameter_records
from conditional_node_field_graph_generator.experiments.artificial_joint_data import encode_graphs
from conditional_node_field_graph_generator.experiments.distill_artificial_reverse_search import teacher
from conditional_node_field_graph_generator.experiments.evaluate_node_set_guidance import load_est

_CACHE={}
def worker(task,rep_path,est_paths,budget,judge_path):
    p,q,seed,i,draw=task
    row,stat=teacher((p,q,seed),rep_path,est_paths,budget)
    x,q,l,a,L,b,rate=row;key=str(rep_path)
    if key not in _CACHE:_CACHE[key]=load_trusted_artifact(open(key,'rb'))
    if str(judge_path) not in _CACHE:_CACHE[str(judge_path)]=load_est(judge_path)
    graphs=[graph_from_typed(a,l),graph_from_typed(b,L)];nodes=np.stack(encode_graphs(_CACHE[key],graphs));m=_CACHE[str(judge_path)];mask=torch.ones(nodes.shape[:2],dtype=torch.bool)
    with torch.no_grad():pred=m(torch.tensor(nodes),mask).numpy();mae=np.abs(pred-q).mean(1);judge_mse=((pred-q)/m.q_std.numpy()).__pow__(2).mean(1)
    results=[]
    for k,(name,g) in enumerate(zip(('initial','reverse_teacher'),graphs)):
        r=score_graph(q,g);r.update(method=name,sample=i,draw=draw,condition=q.tolist(),heldout=True,seed=seed,nodes=[[int(v),int(d['label'])] for v,d in g.nodes(data=True)],edges=[[int(u),int(v),int(d['label'])] for u,v,d in g.edges(data=True)],valid_graph=bool(g.number_of_nodes()==p['n'] and g.number_of_edges()==p['e']),judge_mae=float(mae[k]),reverse_score=float(judge_mse[k]),ensemble_mae=stat['before_mae'] if k==0 else stat['after_mae'],seconds=stat['seconds'] if k else None,evaluated=stat['evaluated'] if k else 0,screened=stat['extra_screen'] if k else 0);results.append(r)
    return results

def run(args):
    torch.set_num_threads(1);q=np.unique(np.load(args.data/f'{args.split}.npz')['q'],axis=0);net,head=load_models(args.models,args.variant,head_variant=args.head_variant);assert not net.motif_slots;tasks=[];t=time.perf_counter();args.output.mkdir(parents=True,exist_ok=True)
    initial={}
    if args.initial_results:
        initial={(r['sample'],r['draw']):r for r in json.loads(args.initial_results.read_text())['rows'] if r['method']=='initial'}
    for draw in range(args.draws):
        packets=predict_conditions(net,head,q,draw_seed=914+draw)
        for i,(p,c) in enumerate(zip(packets,q)):
            if initial:
                r=initial[i,draw];assert np.array_equal(np.asarray(r['condition'],float),c)
                labels=np.zeros(p['n'],int);a=np.zeros((p['n'],p['n']),np.int8)
                for j,l in r['nodes']:labels[j]=l
                for u,v,edge_type in r['edges']:a[u,v]=a[v,u]=edge_type+1
                p=dict(p,initial_adj=a,initial_labels=labels,initial_seconds=r['seconds'])
            tasks.append((p,c,914+i*args.draws+draw,i,draw))
    rows=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for i,rs in enumerate(Parallel(n_jobs=args.workers,return_as='generator_unordered',batch_size=1)(delayed(worker)(s,args.data/'representation.pkl',args.estimators,args.budget,args.judge) for s in tasks),1):
            rows.extend(rs)
            if i%8==0 or i==len(tasks):print('teacher evaluation',i,'/',len(tasks),'elapsed',round(time.perf_counter()-t,1),flush=True)
    df=pd.DataFrame(rows);sm=df.groupby('method').agg(draws=('sample','size'),exact=('exact_class','mean'),error=('grammar_error','mean'),judge_mae=('judge_mae','mean'),reverse_score=('reverse_score','mean'),ensemble_mae=('ensemble_mae','mean'),median_seconds=('seconds','median'),evaluated=('evaluated','mean'),screened=('screened','mean')).reset_index();sm.to_csv(args.output/'summary.csv',index=False);_,params=flatten_parameter_records(rows);params.to_csv(args.output/'parameter_summary.csv',index=False);(args.output/'results.json').write_text(json.dumps(dict(rows=rows),allow_nan=False));print(sm.to_string(index=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();r=Path('.artifacts/artificial_joint_set/factorial_reverse');p.add_argument('--data',type=Path,default=r);p.add_argument('--models',type=Path,default=r/'models_whole');p.add_argument('--variant',default='joint_matched');p.add_argument('--head-variant',default='generic_head_matched_adapted');p.add_argument('--estimators',type=Path,nargs='+',default=[r/'node_set_condition/estimator_914.pt',r/'node_set_condition/estimator_915.pt']);p.add_argument('--judge',type=Path,default=r/'node_set_condition_judge/estimator_916.pt');p.add_argument('--output',type=Path,default=r/'graph_denoising/teacher_fresh');p.add_argument('--split',choices=['classdev','fresh'],default='fresh');p.add_argument('--draws',type=int,default=2);p.add_argument('--workers',type=int,default=3);p.add_argument('--budget',type=int,default=96);p.add_argument('--initial-results',type=Path);run(p.parse_args())
