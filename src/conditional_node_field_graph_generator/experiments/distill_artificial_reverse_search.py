"""Training-only distillation of generic reverse-guided graph search.

Construct learned refiner targets without any structural checker: use the
same encoded graph, frozen node-condition estimator, and typed head prior as
online reverse re-embedding search, then retain the selected learned target.
Train the generic graph denoiser on those start→optimized graph pairs later.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,predict_conditions
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed, solve_generic, typed_prior_search
from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
from conditional_node_field_graph_generator.experiments.evaluate_node_set_guidance import load_est
from conditional_node_field_graph_generator.experiments.train_artificial_graph_denoiser import pack
from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,ConditionFeedback,PredictedConditionFeedback
from conditional_node_field_graph_generator.condition_guided_moves import ConditionGuidedMoves
from conditional_node_field_graph_generator.reencoding import RewireMoves

_CACHE={}
def teacher(task,rep_path,est_paths,budget):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);torch.set_num_threads(1)
    p,q,seed=task;key=str(rep_path)
    if key not in _CACHE:_CACHE[key]=CachedLocalNodeEncoder(load_trusted_artifact(open(rep_path,'rb')),max_rows=32768)
    enc=_CACHE[key];models=[]
    for path in est_paths:
        if str(path) not in _CACHE:_CACHE[str(path)]=load_est(path)
        models.append(_CACHE[str(path)])
    f=lambda x,m:torch.stack([e(x,m) for e in models]).mean(0)
    z=p['z'];labels=p['atom_prob'].argmax(-1);prob=p['prob'];degree=p['degree'];n=p['n'];e=p['e'];start=time.perf_counter()
    if 'initial_adj' in p:a=np.asarray(p['initial_adj'],dtype=np.int8).copy();labels=np.asarray(p['initial_labels'],dtype=int)
    else:a,_=solve_generic(prob,degree,e)
    x0=enc.encode_graph(graph_from_typed(a,labels));cache={a.tobytes():x0}
    @torch.no_grad()
    def predict(nodes):
        x=torch.as_tensor(np.asarray(nodes),dtype=torch.float32);mask=torch.ones(x.shape[:2],dtype=torch.bool);return f(x,mask).numpy()
    feedback=ConditionFeedback([PredictedConditionFeedback(q,lambda b:predict(b.extras['node_embeddings']),models[0].q_std.numpy(),weight=.03,name='node_reverse')])
    def extract(batch,graphs=None):
        if graphs is None:graphs=[graph_from_typed(x,labels) for x in batch]
        nodes=np.asarray(enc(graphs),dtype=float).reshape(len(batch),n,-1)
        for graph,x in zip(batch,nodes):cache[graph.tobytes()]=x
        return nodes
    def cached(batch):
        if len(batch)==1 and batch[0].tobytes() in cache:return np.asarray([cache[batch[0].tobytes()]])
        return extract(batch)
    def encode(batch):
        graphs=[graph_from_typed(a,labels) for a in batch];nodes=extract(batch,graphs)
        return nodes,feedback.encode(CandidateFeedbackBatch(np.asarray(q),graphs,batch,labels,extras={'node_embeddings':nodes}))
    i,j=np.triu_indices(n,1);ln=-np.log(np.maximum(prob[i,j],1e-9))
    def extra(mat,nodes):return .1*((nodes-z[None])**2).mean((1,2))+.005*ln[np.arange(len(i))[None],mat[:,i,j].astype(int)].sum(1)/e
    guided=ConditionGuidedMoves(cached,f,q,models[0].q_std.numpy(),base=RewireMoves(relabel_values=[1,2,3]),gradient_mix=1.,screen_factor=4,condition_weight=.03,extra_score=extra)
    pred0=predict([x0])[0];r=typed_prior_search(a,z,encode,labels,prob,degree,budget,seed,.005,moves=guided,feedback=feedback,embedding_weight=.1);b=r.adjacency;actual=enc.encode_graph(graph_from_typed(b,labels));pred1=predict([actual])[0]
    # Preserve original row IDs and labels; the offline learned optimizer
    # target is not a hidden reference graph and no checker is called.
    row=(x0,q,labels,a,labels,b,1.);stat=dict(q=q.tolist(),requested_seed=seed,seconds=time.perf_counter()-start+float(p.get('initial_seconds',0.)),evaluated=r.evaluated,extra_screen=guided.screened,changed=bool(not np.array_equal(a,b)),before_mae=float(np.abs(pred0-q).mean()),after_mae=float(np.abs(pred1-q).mean()))
    return row,stat

def run(args):
    torch.set_num_threads(1);r=args.data;d=np.load(r/'training.npz');qs=np.unique(d['q'],axis=0);rng=np.random.default_rng(args.seed);qs=qs[rng.permutation(len(qs))];net,head=load_models(args.models,args.variant,head_variant=args.head_variant);assert not net.motif_slots;tasks=[]
    for draw in range(args.draws):
        p=predict_conditions(net,head,qs,draw_seed=args.seed+draw);tasks.extend((packet,q,args.seed+i*100+draw) for i,(packet,q) in enumerate(zip(p,qs)))
    results=[];stats=[];start=time.perf_counter();args.output.mkdir(parents=True,exist_ok=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for k,(row,stat) in enumerate(Parallel(n_jobs=args.workers,batch_size=1,return_as='generator')(delayed(teacher)(task,r/'representation.pkl',args.estimators,args.budget) for task in tasks),1):
            results.append(row);stats.append(stat)
            if k%16==0 or k==len(tasks):print('teacher',k,'/',len(tasks),'seconds',round(time.perf_counter()-start,1),'mean before/after',round(np.mean([x['before_mae'] for x in stats]),3),round(np.mean([x['after_mae'] for x in stats]),3),flush=True)
            if k%64==0:np.savez_compressed(args.output/'training_teacher_partial.npz',**pack(results,d['x'].shape[1]))
    np.savez_compressed(args.output/'training_teacher.npz',**pack(results,d['x'].shape[1]));(args.output/'teacher_stats.json').write_text(json.dumps(stats,indent=2)+'\n');print('READY teacher',len(results),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();r=Path('.artifacts/artificial_joint_set/factorial_reverse');p.add_argument('--data',type=Path,default=r);p.add_argument('--models',type=Path,default=r/'models_whole');p.add_argument('--variant',default='joint_matched');p.add_argument('--head-variant',default='generic_head_matched_adapted');p.add_argument('--estimators',type=Path,nargs='+',default=[r/'node_set_condition/estimator_914.pt',r/'node_set_condition/estimator_915.pt']);p.add_argument('--output',type=Path,default=r/'graph_denoising');p.add_argument('--workers',type=int,default=3);p.add_argument('--draws',type=int,default=1);p.add_argument('--budget',type=int,default=96);p.add_argument('--seed',type=int,default=10101);run(p.parse_args())
