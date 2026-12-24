"""Matched exact-versus-sampled realization continuation and size stress.

Both arms start from the same expanded real-molecule joint-set checkpoint,
use identical size-bucket examples, optimizer schedule and generator dropout
seeds. Final validation always evaluates the *exact* upper-triangle loss;
the held-out graph generator is evaluated separately using the same solver.
"""
from __future__ import annotations
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,fitted_inputs,assignment,crop_training_batch,graph_balanced_mse,slot_labels
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss
from conditional_node_field_graph_generator.experiments.molecular_sampled_realization import typed_loss_sampled
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import SOURCE,SCALERS,ROOT,synchronize
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS

def train(model_dir,steps=1200,batch_size=64,negatives=4,device_name='mps',seed=1914):
    model_dir=Path(model_dir);device=torch.device(device_name);torch.set_num_threads(2)
    with (SOURCE/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    with np.load(model_dir/'training.npz') as d:
        assert str(d['signature'])==sig
        decoder,xs,ys,scale,bias=load_frozen(SOURCE,SCALERS,ev,device)
        data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,inv).items()}
    ck=torch.load(model_dir/'joint_set_realizable.pt',map_location='cpu',weights_only=True);assert ck['training_signature']==sig
    net=ConditionalJointSet(**ck['config']).to(device);net.load_state_dict(ck['state'])
    # Reuse the original project's dev split (seed 914) so those observations
    # are not fed back into either continuation.
    rng=np.random.default_rng(914);order=rng.permutation(len(data['n']));dev=order[:1000];train=order[1000:];sizes=data['n'].numpy();buckets=[train[sizes[train]==n] for n in np.unique(sizes[train])];weights=np.asarray([len(b) for b in buckets],float)/len(train)
    def losses(b,sampled):
        z,m=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots']);x,l,a=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n']);node=graph_balanced_mse(z,x,m)
        graph=typed_loss_sampled(decoder,z*scale+bias,b['q'],m,l,a,negatives_per_node=negatives) if sampled else typed_loss(decoder,z*scale+bias,b['q'],m,l,a)
        return node+.2*graph,node,graph
    @torch.no_grad()
    def measure():
        net.eval();ls=[]
        for i in range(0,len(dev),batch_size):
            _,a,b=losses(crop_training_batch(data,dev[i:i+batch_size],device),False);ls.append((float(a.cpu()),float(b.cpu())))
        node,graph=np.mean(ls,0);return dict(node_rmse=float(np.sqrt(node)),exact_decoder_loss=float(graph))
    before=measure();print('Before',before,flush=True);rows=[];summary={}
    for sampled in (False,True):
        name='sampled_extra' if sampled else 'exact_extra';net.load_state_dict(ck['state']);net.train();rng=np.random.default_rng(seed);opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006);start=time.perf_counter()
        for step in range(steps):
            bucket=buckets[rng.choice(len(buckets),p=weights)];ix=rng.choice(bucket,batch_size,replace=len(bucket)<batch_size)
            torch.manual_seed(seed+step);now=time.perf_counter();b=crop_training_batch(data,ix,device)
            loss,node,graph=losses(b,sampled);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sched.step();synchronize(device)
            rows.append(dict(variant=name,step=step+1,n=int(sizes[ix[0]]),step_ms=1000*(time.perf_counter()-now),node_loss=float(node.detach().cpu()),graph_loss=float(graph.detach().cpu())))
            if (step+1)%400==0 or step==steps-1:print(name,step+1,'wall',round(time.perf_counter()-start,2),'loss',float(loss.detach().cpu()),flush=True)
        elapsed=time.perf_counter()-start;m=measure();m['training_seconds']=elapsed;summary[name]=m;print(name,'complete',m,flush=True)
        torch.save({**ck,'state':{k:v.detach().cpu() for k,v in net.state_dict().items()},'step':steps,'loss_kind':name,'negatives_per_node':negatives if sampled else None,'dev':m},model_dir/f'joint_set_realizable_{name}.pt')
    df=pd.DataFrame(rows);df.to_csv(model_dir/'sampled_realization_history.csv',index=False)
    t=df[df.step>20].groupby(['variant','n']).agg(steps=('step','size'),median_ms=('step_ms','median')).reset_index();t.to_csv(model_dir/'sampled_realization_times.csv',index=False)
    meta=dict(device=device_name,steps=steps,batch_size=batch_size,negatives_per_node=negatives,initial=before,final=summary)
    (model_dir/'sampled_realization_summary.json').write_text(json.dumps(meta,indent=2)+'\n');print('COMPLETE',meta,flush=True)

def stress(out,device_name='mps',sizes=(16,32,64,128,256),batch=8,repeats=6,negatives=4):
    """Controlled synthetic shapes, not trained molecule accuracy."""
    torch.set_num_threads(2);device=torch.device(device_name);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (SOURCE/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    decoder,xs,ys,scale,bias=load_frozen(SOURCE,SCALERS,ev,device)
    results=[]
    for n in sizes:
        torch.manual_seed(n+914);net=ConditionalJointSet(capacity=n,width=256,layers=4,heads=8).to(device).train();opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
        q=torch.rand(batch,2048,device=device);goal=torch.rand(batch,64,device=device);counts=torch.zeros(batch,len(ELEMENTS),device=device);counts[:,0]=n
        ns=torch.full((batch,),n,device=device,dtype=torch.long);es=ns.float();slots=torch.zeros(batch,n,device=device,dtype=torch.long)
        x=torch.randn(batch,n,96,device=device);labels=torch.zeros(batch,n,device=device,dtype=torch.long);adj=torch.zeros(batch,n,n,device=device,dtype=torch.long);i=torch.arange(n,device=device);j=(i+1)%n;adj[:,i,j]=adj[:,j,i]=1
        def run(sampled):
            synchronize(device);t0=time.perf_counter();z,m=net(q,goal,ns,es,counts,slots);xx,yy,aa=assignment(z,x,labels,adj,slots,ns);node=graph_balanced_mse(z,xx,m)
            if sampled:graph,parts=typed_loss_sampled(decoder,z*scale+bias,q,m,yy,aa,negatives_per_node=negatives,return_parts=True);pair_count=parts['pair_slots']
            else:graph=typed_loss(decoder,z*scale+bias,q,m,yy,aa);pair_count=batch*n*(n-1)//2
            synchronize(device);alloc=torch.mps.current_allocated_memory()/2**20 if device_name=='mps' else None
            loss=node+.2*graph;opt.zero_grad(set_to_none=True);loss.backward();opt.step();synchronize(device);return 1000*(time.perf_counter()-t0),alloc,pair_count
        # Warm both variants at each shape; alternate timed variants.
        for mode in (False,True):run(mode)
        for rep in range(repeats):
            for mode in (False,True) if rep%2==0 else (True,False):
                ms,alloc,pairs=run(mode);results.append(dict(n=n,batch=batch,variant='sampled' if mode else 'exact_upper',rep=rep,step_ms=ms,post_forward_live_mib=alloc,pair_slots=pairs,device=device_name))
        print('Finished synthetic size',n,flush=True)
        # Drop the closure and tensors before the next size benchmark.
        del run
        net=opt=q=goal=counts=ns=es=slots=x=labels=adj=None
        if device_name=='mps':torch.mps.empty_cache()
    df=pd.DataFrame(results);df.to_csv(out/'sampled_stress.csv',index=False);s=df.groupby(['n','variant']).median(numeric_only=True).reset_index();s.to_csv(out/'sampled_stress_summary.csv',index=False);print(s.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True);t=s.add_parser('train');t.add_argument('--model-dir',type=Path,default=ROOT/'expanded_model');t.add_argument('--steps',type=int,default=1200);t.add_argument('--batch-size',type=int,default=64);t.add_argument('--negatives',type=int,default=4);t.add_argument('--device',default='mps');b=s.add_parser('stress');b.add_argument('--out',type=Path,default=ROOT/'sampled_stress');b.add_argument('--device',default='mps');b.add_argument('--sizes',type=int,nargs='+',default=[16,32,64,128,256]);b.add_argument('--batch',type=int,default=8);b.add_argument('--repeats',type=int,default=6);b.add_argument('--negatives',type=int,default=4);a=p.parse_args()
    if a.action=='train':train(a.model_dir,a.steps,a.batch_size,a.negatives,a.device)
    else:stress(a.out,a.device,a.sizes,a.batch,a.repeats,a.negatives)
