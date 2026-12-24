"""Train/test an opt-in cheap candidate ranker on frozen expanded node contexts."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,fitted_inputs,assignment,crop_training_batch
from conditional_node_field_graph_generator.experiments.molecular_pair_screening import LowRankPairRanker,ranking_loss,candidate_mask,valid_pairs
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import SOURCE,SCALERS,ROOT,synchronize
from conditional_node_field_graph_generator.experiments.molecular_set_training_data import encode_block
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz


def frozen_models(model_dir,device):
    model_dir=Path(model_dir)
    with (SOURCE/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    with (model_dir/'inventory-head.pkl').open('rb') as f:inventory,sig=load_trusted_artifact(f)
    decoder,xs,ys,scale,bias=load_frozen(SOURCE,SCALERS,ev,device)
    decoder.load_state_dict(torch.load(model_dir/'typed_proposal_expanded.pt',map_location=device,weights_only=True),strict=True);decoder.eval().requires_grad_(False)
    ck=torch.load(model_dir/'joint_set_realizable.pt',map_location='cpu',weights_only=True);assert ck['training_signature']==sig
    net=ConditionalJointSet(**ck['config']).to(device).eval();net.load_state_dict(ck['state']);net.requires_grad_(False)
    return ev,inventory,sig,net,decoder,xs,ys,scale,bias


@torch.no_grad()
def contexts(decoder,x,q,mask):
    """Return contextual rows, dense symmetric teacher logit and bond odds."""
    h=decoder.node_context(x,q,mask);u,v=torch.triu_indices(h.shape[1],h.shape[1],1,device=h.device)
    pair=decoder.pair_context(h[:,u],h[:,v]);exist=decoder.edge_exist(pair).squeeze(-1)
    bond_odds=exist+decoder.edge_type(pair).log_softmax(-1).max(-1).values
    e=h.new_zeros((h.shape[0],h.shape[1],h.shape[1]));odds=torch.zeros_like(e)
    e[:,u,v]=exist;e[:,v,u]=exist;odds[:,u,v]=bond_odds;odds[:,v,u]=bond_odds
    return h,e,odds


@torch.no_grad()
def cache_contexts(data,net,decoder,scale,bias,device,batch_size,*,precision=np.float16,save_inputs=False):
    size,cap=data['x'].shape[:2];dim=decoder.node_dim+decoder.node.out_features
    out={kind:dict(h=np.zeros((size,cap,dim),precision),teacher=np.zeros((size,cap,cap),precision),odds=np.zeros((size,cap,cap),precision)) for kind in ('generated','true')}
    out['adj']=np.zeros((size,cap,cap),np.int8);out['n']=data['n'].numpy().astype(np.int16)
    if save_inputs:
        out['qscaled']=data['q'].numpy();out['x_generated']=np.zeros((size,cap,decoder.node_dim),np.float32);out['x_true']=np.zeros_like(out['x_generated'])
    start=time.perf_counter()
    for n in np.unique(out['n']):
        ids=np.flatnonzero(out['n']==n)
        for st in range(0,len(ids),batch_size):
            ix=ids[st:st+batch_size];b=crop_training_batch(data,ix,device)
            z,m=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
            x,l,a=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'])
            out['adj'][ix,:n,:n]=a.cpu().numpy().astype(np.int8)
            for name,v in [('generated',z),('true',x)]:
                inp=v*scale+bias
                if save_inputs:out['x_'+name][ix,:n]=inp.cpu().numpy()
                h,teacher,odds=contexts(decoder,inp,b['q'],m)
                for key,t in [('h',h),('teacher',teacher),('odds',odds)]:
                    v=t.cpu().numpy().astype(precision)
                    if key=='h':out[name][key][ix,:n]=v
                    else:out[name][key][ix,:n,:n]=v
        print('context cache n',n,'graphs',len(ids),'elapsed',round(time.perf_counter()-start,1),flush=True)
    return out


def batch_cache(cache,kind,ids,device):
    ns=cache['n'][ids];n=int(ns.max());m=torch.arange(n,device=device)[None]<torch.as_tensor(ns,device=device)[:,None]
    vals=cache[kind]
    return (torch.as_tensor(vals['h'][ids,:n],device=device,dtype=torch.float32),m,
            torch.as_tensor(cache['adj'][ids,:n,:n],device=device),torch.as_tensor(vals['teacher'][ids,:n,:n],device=device,dtype=torch.float32),torch.as_tensor(vals['odds'][ids,:n,:n],device=device,dtype=torch.float32))


def save_cache(cache,path):
    # Uncompressed arrays are large but cheap to load; use half precision
    # frozen contexts solely for ranker training, not inference probabilities.
    extra={k:cache[k] for k in ('qscaled','x_generated','x_true') if k in cache}
    np.savez(path,n=cache['n'],adj=cache['adj'],**{kind+'_'+k:v for kind in ('true','generated') for k,v in cache[kind].items()},**extra)


def load_cache(path):
    with np.load(path) as f:return dict(n=f['n'],adj=f['adj'],**{kind:{k:f[kind+'_'+k] for k in ('h','teacher','odds')} for kind in ('true','generated')})


@torch.no_grad()
def eval_cache(ranker,cache,ids,device,ks=(2,3,4,6,8,12),spanning=True,batch_size=64):
    ranker.eval();rows=[]
    for kind in ('true','generated'):
        for start in range(0,len(ids),batch_size):
            ix=ids[start:start+batch_size];h,m,a,t,o=batch_cache(cache,kind,ix,device);scores=ranker(h)
            valid=valid_pairs(m);true=(a>0)&valid
            for k in ks:
                keep=candidate_mask(scores,m,k,spanning=spanning);teacher=candidate_mask(t,m,k,spanning=spanning)
                # Compare candidate inclusion against actual teacher top-E
                # (highest predicted typed bond/no-edge odds) and teacher's
                # same-k local candidate union. Reference adjacency is aligned
                # to generated rows by Hungarian only at evaluation/training.
                for j,idx in enumerate(ix):
                    n=int(cache['n'][idx]);u,v=torch.triu_indices(n,n,1,device=device)
                    e=int(true[j].sum().item()/2);positive=true[j,u,v];pred=keep[j,u,v]
                    topE=o[j,u,v].topk(e).indices if e else torch.empty(0,dtype=torch.long,device=device)
                    tp=teacher[j,u,v]
                    rows.append(dict(kind=kind,index=int(idx),n=n,k=k,candidate_pairs=int(pred.sum()),total_pairs=len(u),true_edges=e,
                        true_recall=float((pred&positive).sum()/positive.sum().clamp_min(1)),
                        teacher_top_e_recall=float(pred[topE].float().mean()) if e else 1.,
                        teacher_same_k_recall=float((pred&tp).sum()/tp.sum().clamp_min(1)),
                        teacher_true_recall=float((tp&positive).sum()/positive.sum().clamp_min(1))))
    return pd.DataFrame(rows)


def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(2);device=torch.device(args.device);args.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();path=args.output/'training_context_cache.npz';manifest_path=args.output/'context_cache_manifest.json'
    ev,inv,sig,net,decoder,xs,ys,scale,bias=frozen_models(args.model_dir,device)
    signature={"training_signature":sig,"decoder_sha256":hashlib.sha256((args.model_dir/'typed_proposal_expanded.pt').read_bytes()).hexdigest(),"generator_sha256":hashlib.sha256((args.model_dir/'joint_set_realizable.pt').read_bytes()).hexdigest()}
    if path.exists() and manifest_path.exists() and json.loads(manifest_path.read_text())==signature:
        cache=load_cache(path)
    else:
        with np.load(args.model_dir/'training.npz') as d:
            assert str(d['signature'])==sig;data={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,xs,ys,inv).items()}
        cache=cache_contexts(data,net,decoder,scale,bias,device,args.context_batch);del data
        save_cache(cache,path);manifest_path.write_text(json.dumps(signature,indent=2)+'\n')
    print('Prepared contexts in',round(time.perf_counter()-start,1),'s',flush=True)
    # Same deterministic held-out training-development partition as the
    # expanded generator and decoder (not the scaffold-disjoint test cohort).
    rng=np.random.default_rng(args.seed);order=rng.permutation(len(cache['n']));dev=order[:1000];train=order[1000:]
    buckets=[train[cache['n'][train]==n] for n in np.unique(cache['n'][train])];weights=np.asarray([len(b) for b in buckets],float)/len(train)
    for weight in args.true_weights:
        ranker=LowRankPairRanker(context_dim=cache['generated']['h'].shape[-1],rank=args.rank,hidden=args.hidden).to(device)
        optimizer=torch.optim.AdamW(ranker.parameters(),lr=.0015,weight_decay=.001);rng=np.random.default_rng(args.seed+1);log=[];now=time.perf_counter()
        for step in range(args.steps):
            pool=buckets[rng.choice(len(buckets),p=weights)];ix=rng.choice(pool,args.batch,replace=len(pool)<args.batch)
            kind='generated' if rng.random()<.65 else 'true';h,m,a,t,_=batch_cache(cache,kind,ix,device)
            ranker.train();loss=ranking_loss(ranker(h),m,a,t,true_weight=weight)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();log.append(float(loss.detach().cpu()))
            if (step+1)%400==0 or step==args.steps-1:print('ranker',weight,step+1,'loss',np.mean(log[-100:]),'wall',round(time.perf_counter()-now,1),flush=True)
        name=f'pair_ranker_truth{weight:g}';torch.save(dict(config=ranker.config,state={k:v.detach().cpu() for k,v in ranker.state_dict().items()},true_weight=weight,steps=args.steps,signature=signature),args.output/f'{name}.pt')
        pd.DataFrame(dict(step=np.arange(1,len(log)+1),loss=log)).to_csv(args.output/f'{name}_history.csv',index=False)
        # CPU vectorized ranker validation to avoid thousands of scalar MPS
        # synchronizations and to release GPU promptly after optimization.
        cpu_ranker=ranker.cpu();d=eval_cache(cpu_ranker,cache,dev[:args.dev_limit],torch.device('cpu'),ks=(2,3,4,6,8,12),batch_size=64)
        d['variant']=name;d.to_csv(args.output/f'{name}_dev.csv',index=False)
        print('DEV',name,d.groupby(['kind','k'])[['true_recall','teacher_top_e_recall','teacher_same_k_recall']].mean().round(3).to_string(),flush=True)
    print('COMPLETE ranker training',round(time.perf_counter()-start,1),'s',flush=True)


def heldout(args):
    device=torch.device(args.device);torch.set_num_threads(2);ev,inv,sig,net,decoder,xs,ys,scale,bias=frozen_models(args.model_dir,device)
    cohort=read_json_gz(args.cohort);smiles=cohort['targets'];x,q,l,a,n=encode_block(ev.raw.node_kernel,ev.node_scaler,smiles,net.capacity)
    data={k:torch.as_tensor(v) for k,v in fitted_inputs(dict(x=x,q=q,labels=l,adj=a,n=n),ev,xs,ys,inv).items()}
    cache=cache_contexts(data,net,decoder,scale,bias,device,args.context_batch,precision=np.float32,save_inputs=True);save_cache(cache,args.output/'heldout_context_cache.npz')
    rows=[]
    for path in sorted(args.output.glob('pair_ranker_truth*.pt')):
        ck=torch.load(path,map_location='cpu',weights_only=True);ranker=LowRankPairRanker(**ck['config']);ranker.load_state_dict(ck['state']);d=eval_cache(ranker,cache,np.arange(len(n)),torch.device('cpu'),ks=(2,3,4,6,8,12),batch_size=32)
        d['variant']=path.stem;rows.append(d)
    d=pd.concat(rows,ignore_index=True);d.to_csv(args.output/'heldout_recall.csv',index=False)
    print(d.groupby(['variant','kind','k'])[['true_recall','teacher_top_e_recall','teacher_same_k_recall','candidate_pairs']].mean().round(3).to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['train','heldout'],default='train');p.add_argument('--model-dir',type=Path,default=ROOT/'expanded_model');p.add_argument('--output',type=Path,default=ROOT/'pair_screening');p.add_argument('--cohort',type=Path,default=ROOT/'cohort.json.gz');p.add_argument('--device',default='mps');p.add_argument('--seed',type=int,default=914);p.add_argument('--rank',type=int,default=32);p.add_argument('--hidden',type=int,default=96);p.add_argument('--steps',type=int,default=2400);p.add_argument('--batch',type=int,default=128);p.add_argument('--context-batch',type=int,default=128);p.add_argument('--dev-limit',type=int,default=400);p.add_argument('--true-weights',type=float,nargs='+',default=[.7,0.]);a=p.parse_args();train(a) if a.mode=='train' else heldout(a)
