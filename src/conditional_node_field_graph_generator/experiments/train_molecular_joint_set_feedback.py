"""Reward-weighted improvement using actual generated graph re-embedding.

The NSPPK vector is non-differentiable through discrete graph reconstruction.
Use training-query exploration: rank valid sampled node sets by the actual
raw NSPPK error of their decoded graph. Compare matched continuation,
random-sample distillation, reward-selected node vectors, and the re-embedded
nodes of the reward-selected realized graph. The true training set and
frozen decoder supervision remain active in every arm.
"""
from __future__ import annotations
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import (ConditionalJointSet,load_frozen,fitted_inputs,
    assignment,graph_balanced_mse,project_root_sum)
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss

def run(source,scalers,model_dir,training,feedback,out,steps,batch_size,teacher_weight,seed,device_name):
    source,model_dir,training,feedback,out=map(Path,(source,model_dir,training,feedback,out));out.mkdir(parents=True,exist_ok=True)
    devc=torch.device(device_name);torch.set_num_threads(2);torch.manual_seed(seed)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inv,sig=load_trusted_artifact(f)
    shutil.copy2(model_dir/'inventory-head.pkl',out/'inventory-head.pkl')
    decoder,xs,ys,scale,bias=load_frozen(source,scalers,ev,devc)
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,inv).items()};del d
    f=np.load(feedback/'feedback.npz');assert str(f['training_signature'])==sig
    ok=f['valid'];err=f['error'];selected=f['indices'];keep=ok.any(1);safe=np.flatnonzero(keep)
    best=np.argmin(err,axis=1)
    rng=np.random.default_rng(seed);random=np.array([rng.choice(np.flatnonzero(v)) if v.any() else 0 for v in ok])
    idx=selected[safe];j=best[safe];r=random[safe]
    pp=f['pred'];rr=f['realized'];n=data['n'][idx];mask=torch.arange(data['x'].shape[1])[None]<n[:,None]
    genbest=torch.as_tensor(pp[safe,j]);randomset=torch.as_tensor(pp[safe,r])
    realized=project_root_sum(torch.as_tensor(rr[safe,j]),mask,data['goal'][idx],32)
    teacher={'reward_random':randomset,'reward_best':genbest,'reward_realized':realized};del pp,rr
    reward=dict(training_queries=len(selected),valid_candidates=int(ok.sum()),total_candidates=int(ok.size),
        usable_queries=int(keep.sum()),first_raw_l2=float(err[:,0][ok[:,0]].mean()),
        random_valid_l2=float(err[safe,r].mean()),selected_valid_l2=float(err[safe,j].mean()))
    print('Actual train-only reconstruction reward:',reward,flush=True)
    ck=torch.load(model_dir/'joint_set_realizable.pt',map_location='cpu',weights_only=True)
    assert ck['training_signature']==sig
    net=ConditionalJointSet(**ck['config']).to(devc)
    n_total=len(data['q']);perm=np.random.default_rng(914).permutation(n_total)
    dev=perm[:1000];train=perm[1000:];assert not set(idx)&set(dev)
    def batch(indices):return {k:v[indices].to(devc) for k,v in data.items()}
    def loss(net,b,teacher_values=None):
        z,mask=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
        a,l,g=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'])
        mse=graph_balanced_mse(z,a,mask);graph=typed_loss(decoder,z*scale+bias,b['q'],mask,l,g)
        aux=z.new_zeros(())
        if teacher_values is not None:
            k=len(teacher_values);p=z[-k:];bmask=mask[-k:];x=teacher_values.to(devc)
            aa,_,_=assignment(p,x,b['labels'][-k:],b['adj'][-k:],b['slots'][-k:],b['n'][-k:],type_cost=0.)
            aux=graph_balanced_mse(p,aa,bmask)
        return mse+.20*graph+teacher_weight*aux,mse,graph,aux
    @torch.no_grad()
    def measure(net,indices):
        net.eval();r=[]
        for i in range(0,len(indices),batch_size):
            z=loss(net,batch(indices[i:i+batch_size]));r.append([float(x.cpu()) for x in z[1:3]])
        a,b=np.mean(r,0)
        return dict(node_rmse=float(np.sqrt(a)),decoder_loss=float(b))
    result={}
    for name in ('reward_control','reward_random','reward_best','reward_realized'):
        net.load_state_dict(ck['state'],strict=True);net.train();g=np.random.default_rng(seed+9);torch.manual_seed(seed+9)
        opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00007);now=time.perf_counter();history=[]
        for step in range(steps):
            a=g.choice(train,batch_size-16,replace=False);b=g.choice(len(idx),16,replace=False)
            inputs=batch(np.r_[a,idx[b]])
            opt.zero_grad(set_to_none=True);L,mse,gl,aux=loss(net,inputs,teacher[name][b] if name in teacher else None)
            L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();scheduler.step()
            history.append([float(mse.detach().cpu()),float(gl.detach().cpu()),float(aux.detach().cpu())])
            if (step+1)%250==0 or step+1==steps:
                stat=measure(net,dev[:256]);stat.update(step=step+1,train=np.mean(history[-100:],0).tolist())
                print(name,stat,f'{time.perf_counter()-now:.1f}s',flush=True);net.train()
                torch.save(dict(config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                      training_signature=sig,dev=stat,step=step+1,weight=teacher_weight),out/f'{name}.pt')
        result[name]=measure(net,dev);np.save(out/f'{name}-history.npy',np.array(history))
        print(name,'final train-development',result[name],flush=True)
    (out/'feedback-summary.json').write_text(json.dumps(dict(reward=reward,steps=steps,teacher_weight=teacher_weight,final=result),indent=2)+'\n')
    print('COMPLETE reward training',result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','scalers','model-dir','training','feedback','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--teacher-weight',type=float,default=.4);p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--device',default='mps')
    a=p.parse_args();run(a.source,a.scalers,a.model_dir,a.training,a.feedback,a.out,a.steps,a.batch_size,a.teacher_weight,a.seed,a.device)
