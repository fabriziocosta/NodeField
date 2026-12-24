"""Matched generator continuations with optional frozen differentiable condition loss."""
from pathlib import Path
import argparse,json,shutil,time
import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,load_data,batch,align
from conditional_node_field_graph_generator.experiments.evaluate_node_set_guidance import load_est
from conditional_node_field_graph_generator.joint_set import graph_balanced_mse
from conditional_node_field_graph_generator.context_reconstruction import ContextReconstruction,ContextReconstructionSettings

def run(args):
 torch.set_num_threads(args.threads);dev=torch.device(args.device);args.output.mkdir(exist_ok=True,parents=True)
 shutil.copy2(args.models/'config.json',args.output/'config.json');shutil.copy2(args.models/f'{args.head_variant}.pt',args.output/'generic_head.pt')
 net,head=load_models(args.models,args.variant,device=dev,head_variant=args.head_variant);assert not net.motif_slots
 estimator_dir=args.estimators or args.data/('node_set_condition_linear_map' if args.context_reconstruction=='linear' else 'node_set_condition')
 models=[load_est(p).to(dev) for p in sorted(estimator_dir.glob('estimator*.pt'))];assert models
 context=ContextReconstruction(ContextReconstructionSettings(args.context_reconstruction),models).to(dev)
 train=load_data(args.data/'training.npz');validation=load_data(args.data/f'{args.validation_split}.npz');tests={k:load_data(args.data/f'{k}.npz') for k in args.test_splits};assert all(not set(map(tuple,train['q'].tolist()))&set(map(tuple,v['q'].tolist())) for v in tests.values())
 state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};n=train['n'].numpy();buckets=[np.flatnonzero(n==i) for i in np.unique(n)];weights=np.array([len(x) for x in buckets],float)/len(n)
 def losses(b):
  from conditional_node_field_graph_generator.pipeline import EncodedBatch, TrainingSettings, joint_training_loss
  counts=torch.zeros_like(b['counts']);counts[:,0]=b['n'];slots=torch.zeros_like(b['slots'])
  batch=EncodedBatch(b['q']/net.q_scale,b['x'],b['labels'],b['adj'],b['n'],b['e'],counts,slots,
                     reverse_target=b['q'])
  loss=joint_training_loss(net.set_model,head,batch,context=context,settings=TrainingSettings(graph_weight=0.,reverse_weight=1.))
  mae=(context.predict(loss.nodes,loss.mask)-b['q']).abs().mean(0)
  return loss.node,loss.context,mae
 @torch.no_grad()
 def measure(d):
  net.eval();res=[]
  for i in range(0,len(d['n']),args.batch):
   b=batch(d,np.arange(i,min(i+args.batch,len(d['n']))),dev);nl,ql,mae=losses(b);res.append((len(b['n']),float(nl),float(ql),mae.cpu().numpy()))
  count=sum(r[0] for r in res);return dict(node_mse=sum(r[0]*r[1] for r in res)/count,condition_normalized_mse=sum(r[0]*r[2] for r in res)/count,condition_mae=(sum(r[0]*r[3] for r in res)/count).tolist())
 report={'validation_split':args.validation_split,'initial_dev':measure(validation),'weights':{}};print('initial',report['initial_dev'],flush=True)
 for w in args.weights:
  rng=np.random.default_rng(args.seed);torch.manual_seed(args.seed);net.load_state_dict(state);net.train();opt=torch.optim.AdamW(net.parameters(),lr=args.lr);t=time.perf_counter();name=f'aux_{w:g}'
  for step in range(args.steps):
   pool=buckets[rng.choice(len(buckets),p=weights)];ix=rng.choice(pool,args.batch,replace=len(pool)<args.batch);b=batch(train,ix,dev);opt.zero_grad(set_to_none=True);nl,ql,_=losses(b);loss=nl+w*ql;loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
   if (step+1)%200==0 or step==args.steps-1:
    print(name,step+1,measure(validation),'elapsed',round(time.perf_counter()-t,1),flush=True);net.train()
  stat=measure(validation);torch.save(dict(config=net.config,state={k:v.cpu() for k,v in net.state_dict().items()},step=args.steps,dev=stat,auxiliary_weight=w,context_reconstruction=args.context_reconstruction),args.output/f'{name}.pt');report['weights'][name]=dict(weight=w,dev=stat)
 # Select auxiliary weight by dev normalized condition error with a fixed
 # node-matching tolerance relative to matched no-loss continuation.
 control=report['weights']['aux_0']['dev']['node_mse'];eligible=[(k,v) for k,v in report['weights'].items() if v['weight']>0 and v['dev']['node_mse']<=1.20*control]
 report['selected_by_dev']=min(eligible,key=lambda kv:kv[1]['dev']['condition_normalized_mse'])[0] if eligible else None
 for name,v in report['weights'].items():net.load_state_dict(torch.load(args.output/f'{name}.pt',map_location=dev,weights_only=True)['state']);v.update({k:measure(d) for k,d in tests.items()})
 (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',report,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();root=Path('.artifacts/artificial_joint_set/wide');p.add_argument('--data',type=Path,default=root);p.add_argument('--models',type=Path,default=root/'models_whole');p.add_argument('--context-reconstruction',choices=['linear','nonlinear'],default='nonlinear');p.add_argument('--estimators',type=Path);p.add_argument('--output',type=Path,default=root/'node_condition_auxiliary');p.add_argument('--variant',default='joint_matched');p.add_argument('--head-variant',default='generic_head');p.add_argument('--weights',nargs='+',type=float,default=[0.,.005,.02]);p.add_argument('--steps',type=int,default=1000);p.add_argument('--threads',type=int,default=2);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=914);p.add_argument('--batch',type=int,default=64);p.add_argument('--lr',type=float,default=.0004);p.add_argument('--validation-split',default='dev');p.add_argument('--test-splits',nargs='+',default=['heldout']);run(p.parse_args())
