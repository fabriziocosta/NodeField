"""Adapt the typed reconstruction head to the actual new learned node sets.

Freeze the generator and use identical query embeddings/inventories; align
clean nodes to its sampled unordered set and train a decoder on the generated
distribution plus clean examples. This isolates decoder distribution shift
from improvement in the node-set generator.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,fitted_inputs,assignment,project_root_sum
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss

def run(source,scalers,training,model_dir,out,model_name,steps,batch_size,device_name,seed):
    source,model_dir,training,out=map(Path,(source,model_dir,training,out));out.mkdir(parents=True,exist_ok=True)
    device=torch.device(device_name);torch.set_num_threads(2);torch.manual_seed(seed)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:head,sig=load_trusted_artifact(f)
    decoder,xs,ys,scale,bias=load_frozen(source,scalers,ev,device)
    d=np.load(training/'training.npz');assert str(d['signature'])==sig
    data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,head).items()};del d
    ck=torch.load(model_dir/f'{model_name}.pt',map_location='cpu',weights_only=True);assert ck['training_signature']==sig
    gen=ConditionalJointSet(**ck['config']).to(device);gen.load_state_dict(ck['state'],strict=True);gen.eval()
    for p in gen.parameters():p.requires_grad_(False)
    for p in decoder.parameters():p.requires_grad_(True)
    perm=np.random.default_rng(914).permutation(len(data['q']));dev=perm[:1000];train=perm[1000:]
    rng=np.random.default_rng(seed);history=[]
    def batch(ix):return {k:v[ix].to(device) for k,v in data.items()}
    def proposal(b,mix):
        with torch.no_grad():
            gen.eval()
            z,mask=gen(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
            # MPS's no-grad attention does not support dropout. Use small
            # sum-preserving exploration noise on the actual frozen outputs.
            if mix:z=project_root_sum(z+.04*torch.randn_like(z),mask,b['goal'],32)
            x,l,a=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'])
            if mix:
                use=torch.rand((len(z),1,1),device=device)<.75
                z=torch.where(use,z,x)
        return z*scale+bias,mask,l,a
    @torch.no_grad()
    def measure(ix):
        decoder.eval();r=[];torch.manual_seed(31944)
        for k in range(0,len(ix),batch_size):
            b=batch(ix[k:k+batch_size]);z,m,l,a=proposal(b,False);r.append(float(typed_loss(decoder,z,b['q'],m,l,a).cpu()))
        return float(np.mean(r))
    before=measure(dev);print('Original head, new generator train-development decoder loss',before,flush=True)
    opt=torch.optim.AdamW(decoder.parameters(),lr=3e-4);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=6e-5)
    now=time.perf_counter();decoder.train()
    for k in range(steps):
        b=batch(rng.choice(train,batch_size,replace=False));z,m,l,a=proposal(b,True)
        opt.zero_grad(set_to_none=True);loss=typed_loss(decoder,z,b['q'],m,l,a)
        loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),2.);opt.step();scheduler.step();history.append(float(loss.detach().cpu()))
        if (k+1)%250==0 or k+1==steps:
            print(f'Decoder adaptation {k+1}/{steps} loss {np.mean(history[-100:]):.4f}, development {measure(dev[:256]):.4f}, {time.perf_counter()-now:.1f}s',flush=True)
            decoder.train();torch.save({k:v.detach().cpu() for k,v in decoder.state_dict().items()},out/'typed_joint_set_adapted.pt')
    after=measure(dev)
    (out/'decoder-adaptation-summary.json').write_text(json.dumps(dict(generator=model_name,train_size=len(data['q']),steps=steps,
        development_decoder_loss_before=before,development_decoder_loss_after=after),indent=2)+'\n')
    print('COMPLETE adapted decoder',before,after,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','scalers','training','model-dir','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model-name',default='joint_set_realizable');p.add_argument('--steps',type=int,default=2500)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--device',default='mps');p.add_argument('--seed',type=int,default=934)
    a=p.parse_args();run(a.source,a.scalers,a.training,a.model_dir,a.out,a.model_name,a.steps,a.batch_size,a.device,a.seed)
