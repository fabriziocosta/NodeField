"""Fine-tune the joint predictor with training-only observed prototype support."""
from __future__ import annotations
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,fitted_inputs,assignment,graph_balanced_mse
from conditional_node_field_graph_generator.experiments.molecular_joint_set_codebook import support_project
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss

def run(source,scalers,training,model_dir,out,steps,batch_size,blend,device_name,seed):
    source,model_dir,training,out=map(Path,(source,model_dir,training,out));device=torch.device(device_name)
    torch.set_num_threads(2);torch.manual_seed(seed)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    shutil.copy2(model_dir/'inventory-head.pkl',out/'inventory-head.pkl')
    decoder,xs,ys,scale,bias=load_frozen(source,scalers,ev,device)
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,head).items()};del d
    p=np.load(out/'prototypes.npz');assert str(p['training_signature'])==sig
    proto=torch.as_tensor(p['prototypes'],device=device);types=torch.as_tensor(p['labels'],device=device)
    ck=torch.load(model_dir/'joint_set_realizable.pt',map_location='cpu',weights_only=True)
    net=ConditionalJointSet(**ck['config']).to(device);net.load_state_dict(ck['state'],strict=True)
    perm=np.random.default_rng(914).permutation(len(data['q']));dev=perm[:1000];train=perm[1000:]
    def batch(ix):return {k:v[ix].to(device) for k,v in data.items()}
    def loss(b):
        z,m=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
        zq=support_project(z,m,b['slots'],b['goal'],proto,types,blend=blend)
        x,l,a=assignment(zq,b['x'],b['labels'],b['adj'],b['slots'],b['n'])
        mse=graph_balanced_mse(zq,x,m);commit=graph_balanced_mse(z,zq.detach(),m)
        graph=typed_loss(decoder,zq*scale+bias,b['q'],m,l,a)
        return mse+.20*graph+.05*commit,mse,graph,commit
    @torch.no_grad()
    def measure(ix):
        net.eval();ls=[]
        for j in range(0,len(ix),batch_size):
            _,n,g,c=loss(batch(ix[j:j+batch_size]));ls.append([float(n.cpu()),float(g.cpu()),float(c.cpu())])
        n,g,c=np.mean(ls,0);return dict(node_rmse=float(np.sqrt(n)),decoder_loss=float(g),commitment=float(c))
    before=measure(dev);print('Naive prototype projection, train-dev',before,flush=True)
    rng=np.random.default_rng(seed);opt=torch.optim.AdamW(net.parameters(),lr=3e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=6e-5);history=[];now=time.perf_counter();net.train()
    for i in range(steps):
        b=batch(rng.choice(train,batch_size,replace=False));opt.zero_grad(set_to_none=True)
        L,n,g,c=loss(b);L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sched.step()
        history.append([float(n.detach().cpu()),float(g.detach().cpu()),float(c.detach().cpu())])
        if (i+1)%250==0 or i+1==steps:
            stat=measure(dev[:256]);stat.update(step=i+1,train=np.mean(history[-100:],0).tolist())
            print('Codebook',stat,f'{time.perf_counter()-now:.1f}s',flush=True);net.train()
            torch.save(dict(config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                       dev=stat,training_signature=sig,step=i+1,blend=blend),out/'joint_set_codebook.pt')
    after=measure(dev);summary=dict(steps=steps,blend=blend,prototypes=int(len(proto)),prototype_rmse=float(p['quantization_rmse']),
        before=before,after=after);(out/'codebook-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.save(out/'codebook-history.npy',np.array(history));print('COMPLETE',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','scalers','training','model-dir','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--blend',type=float,default=.6);p.add_argument('--device',default='mps');p.add_argument('--seed',type=int,default=2601)
    a=p.parse_args();run(a.source,a.scalers,a.training,a.model_dir,a.out,a.steps,a.batch_size,a.blend,a.device,a.seed)
