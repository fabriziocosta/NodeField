"""Compare projection-free condition-estimator latent guidance on held-out artificial classes."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.node_set_condition import NodeSetConditionEstimator,refine_node_conditions
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,predict_conditions
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed
from conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction import evaluate_packet, encode_from_representation
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import PARAMETERS

def load_est(path):
 from conditional_node_field_graph_generator.context_reconstruction import load_context_estimator
 return load_context_estimator(path)
def evaluate(task,data,budget,estimator_paths):
 packet,q,method,seed,draw,i,local=task
 rep=load_trusted_artifact(open(Path(data)/'representation.pkl','rb'));enc=lambda gs:encode_from_representation(rep,gs)
 rows=evaluate_packet(packet,ArtificialCondition.from_vector(q),budget,seed,enc,method_prefix=method)
 models=[load_est(p) for p in estimator_paths]
 for row in rows:
  a=np.zeros((packet['n'],packet['n']),int);labels=np.zeros(packet['n'],int)
  for v,l in row['nodes']:labels[v]=l
  for u,v,t in row['edges']:a[u,v]=a[v,u]=t+1
  g=graph_from_typed(a,labels);z=torch.tensor(enc([g]),dtype=torch.float32);mask=torch.ones(z.shape[:2],dtype=torch.bool)
  with torch.no_grad():actual=torch.stack([m(z,mask) for m in models]).mean(0)[0].numpy()
  row.update(sample=i,draw=draw,latent_condition_error=local,actual_reencoded_cond_mae=float(np.abs(actual-q).mean()),actual_reencoded_condition=actual.tolist())
 return rows

def run(args):
 torch.set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=True);paths=sorted(args.estimators.glob('estimator*.pt'));assert len(paths)>=1;models=[load_est(p) for p in paths];judge_paths=list(args.judge) if args.judge else paths;judges=[load_est(p) for p in judge_paths];net,head=load_models(args.models,args.variant,head_variant=args.head_variant);assert not net.motif_slots
 d=np.load(args.data/f'{args.split}.npz');qs=np.unique(d['q'],axis=0);tasks=[];diag=[]
 for draw in range(args.draws):
  base=predict_conditions(net,head,qs,draw_seed=914+draw)
  for i,(q,p) in enumerate(zip(qs,base)):
   x=torch.tensor(p['z'][None],dtype=torch.float32);mask=torch.ones(x.shape[:2],dtype=torch.bool);target=torch.tensor(q[None],dtype=torch.float32)
   for anchor in [None,*args.anchors]:
    name='baseline' if anchor is None else f'guided_anchor{anchor:g}';z=x if anchor is None else refine_node_conditions(models,x,mask,target,steps=args.steps,anchor=anchor,radius=args.radius)
    with torch.no_grad():pred=torch.stack([m(z,mask) for m in models]).mean(0);judge=torch.stack([m(z,mask) for m in judges]).mean(0);a,degree,prob=head.predict(z,target/net.q_scale,mask)
    local=float((pred-target).abs().mean());diag.append(dict(method=name,sample=i,draw=draw,requested=q.tolist(),predicted=pred[0].tolist(),condition_mae=local,independent_estimator_mae=float((judge-target).abs().mean()),node_shift_rmse=float((z-x).square().mean().sqrt().item())))
    pp=dict(p,z=z[0].numpy(),atom_prob=a[0].numpy(),degree=degree[0].numpy(),prob=prob[0].numpy());tasks.append((pp,q,name,914+i*args.draws+draw,draw,i,local))
 pd.DataFrame(diag).to_csv(out/'latent_diagnostics.csv',index=False);print(pd.DataFrame(diag).groupby('method')[['condition_mae','independent_estimator_mae','node_shift_rmse']].mean(),flush=True)
 rows=[]
 with parallel_config(backend='loky',inner_max_num_threads=1):
  for i,rs in enumerate(Parallel(n_jobs=args.workers,return_as='generator_unordered',batch_size=1)(delayed(evaluate)(t,args.data,args.budget,judge_paths) for t in tasks),1):
   rows.extend(rs)
   if i%8==0 or i==len(tasks):print('evaluated',i,'/',len(tasks),flush=True)
 for r in rows:r['heldout']=args.split in ('heldout','fresh')
 (out/'generation.json').write_text(json.dumps(dict(rows=rows),allow_nan=False));df=pd.DataFrame(rows);summary=df.groupby('method').agg(draws=('sample','size'),exact=('exact_class','mean'),error=('error','mean'),valid=('valid_graph','mean'),actual_reencoded_cond_mae=('actual_reencoded_cond_mae','mean')).reset_index();summary.to_csv(out/'summary.csv',index=False);print(summary.to_string(index=False),flush=True)
 measured=[]
 for r in rows:
  for name,target in zip(PARAMETERS,r['condition']):
   v=r['realized'][name];lengths=r['realized']['arm_lengths'] if name=='ray_length' else None
   measured.append(dict(method=r['method'],parameter=name,requested=target,realized=v,measurable=v is not None,exact=bool(v is not None and (all(k==target for k in lengths) if lengths is not None else v==target)),mae=(float(np.mean([abs(k-target) for k in lengths])) if lengths else abs(v-target)) if v is not None else None))
 m=pd.DataFrame(measured);m.to_csv(out/'parameter_measurements.csv',index=False);stats=[]
 for (method,param),g in m.groupby(['method','parameter']):
  v=g[g.measurable];stats.append(dict(method=method,parameter=param,coverage=g.measurable.mean(),exact_rate=g.exact.mean(),mae=v.mae.mean(),pearson=v.requested.corr(v.realized) if len(v)>1 else None))
 pd.DataFrame(stats).to_csv(out/'parameter_summary.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--models',type=Path,default=Path('.artifacts/artificial_joint_set/wide/models_whole'));p.add_argument('--estimators',type=Path,default=Path('.artifacts/artificial_joint_set/wide/node_set_condition'));p.add_argument('--output',type=Path,default=Path('.artifacts/artificial_joint_set/wide/node_set_guidance'));p.add_argument('--variant',default='joint_matched');p.add_argument('--head-variant',default='generic_head');p.add_argument('--anchors',type=float,nargs='*',default=[2.,.25]);p.add_argument('--radius',type=float,default=.5);p.add_argument('--steps',type=int,default=30);p.add_argument('--draws',type=int,default=2);p.add_argument('--budget',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--split',choices=['heldout','dev','classdev','fresh'],default='heldout');p.add_argument('--judge',nargs='+',type=Path);run(p.parse_args())
