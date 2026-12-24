"""Artificial adapter: train-only genuine/mismatched/edited node-set support."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from sklearn.metrics import roc_auc_score,average_precision_score
from conditional_node_field_graph_generator.experiments.artificial_reverse_support import edit_graph,choose_sources
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed
from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators
from conditional_node_field_graph_generator.node_set_support import NodeSetSupportEstimator
from conditional_node_field_graph_generator.node_set_condition import NodeSetConditionEstimator

def build_edit_block(path,rep_path,indices,edits,seed):
    d=dict(np.load(path));rep=load_trusted_artifact(open(rep_path,'rb'));cache=CachedLocalNodeEncoder(rep)
    out=[];gs=[];ids=[]
    for i in indices:
        n=int(d['n'][i]);l=d['labels'][i,:n];a=d['adj'][i,:n,:n];t=d['edge_types'][i,:n,:n];rng=np.random.default_rng(seed+int(i))
        for k in range(edits):
            ll,aa,tt=l,a,t
            kind=('relocate','swap','label_swap','edge_label')[(i+k)%4]
            repeats=1 if k%2==0 else 2
            for _ in range(repeats):ll,aa,tt=edit_graph(ll,aa,tt,rng,kind)
            if np.array_equal(l,ll) and np.array_equal(t,tt):continue
            gs.append(graph_from_typed(tt,ll));ids.append(i)
    feats=cache(gs)
    for xx,i in zip(feats,ids):
        n=d['n'][i];x=np.zeros_like(d['x'][i]);x[:n]=xx
        if np.array_equal(x,d['x'][i]):continue
        out.append((int(i),x))
    return out

def build_examples(data,split,per_class,workers,edits,seed):
    d=dict(np.load(data/f'{split}.npz'));rng=np.random.default_rng(seed);indices=choose_sources(d['q'],per_class,seed)
    by_size=defaultdict(list)
    # For evaluation, alternatives can come from training or the split itself;
    # never generate negative examples from heldout for fitting.
    sources=[d] if split=='training' else [d,dict(np.load(data/'training.npz'))]
    for s in sources:
        for q,n,e in zip(s['q'],s['n'],s['e']):
            key=(int(n),int(e));u=tuple(map(float,q))
            if u not in by_size[key]:by_size[key].append(u)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        blocks=Parallel(n_jobs=workers,batch_size=1)(delayed(build_edit_block)(str(data/f'{split}.npz'),str(data/'representation.pkl'),indices[i:i+64],edits,seed) for i in range(0,len(indices),64))
    x=[];m=[];q=[];y=[];w=[];kind=[]
    def add(i,xx,qq,yy,ww,k):
        x.append(xx);m.append(d['mask'][i]);q.append(qq);y.append(yy);w.append(ww);kind.append(k)
    for i in indices:
        add(i,d['x'][i],d['q'][i],1.,1.,'genuine')
        alternatives=[u for u in by_size[(int(d['n'][i]),int(d['e'][i]))] if u!=tuple(d['q'][i])]
        if alternatives:
            for j in rng.choice(len(alternatives),min(2,len(alternatives)),replace=False):
                add(i,d['x'][i],alternatives[j],0.,.8,'mismatch')
    for block in blocks:
        for i,xx in block:add(i,xx,d['q'][i],0.,.35,'edited')
    return dict(x=np.asarray(x,np.float32),mask=np.asarray(m,bool),q=np.asarray(q,np.float32),y=np.asarray(y,np.float32),weight=np.asarray(w,np.float32),kind=np.asarray(kind))

def fit(data,out,workers=4,per_class=16,steps=1200,seed=314):
    data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed);torch.set_num_threads(3);start=time.perf_counter()
    sets={}
    for split,count in [('training',per_class),('classdev',4)]:
        p=out/f'{split}_examples.npz'
        if p.exists():sets[split]=dict(np.load(p))
        else:
            sets[split]=build_examples(data,split,count,workers,2,seed);np.savez_compressed(p,**sets[split])
        print(split,len(sets[split]['y']),round(time.perf_counter()-start,1),flush=True)
    reverse=load_node_estimators([data/'node_set_condition'/'estimator_914.pt'])[0];support=NodeSetSupportEstimator(reverse)
    def features(d):
        support.eval();rows=[]
        with torch.no_grad():
            for i in range(0,len(d['y']),128):
                s=slice(i,i+128);rows.append(support.features(torch.from_numpy(d['x'][s]),torch.from_numpy(d['mask'][s]),torch.from_numpy(d['q'][s])))
        return torch.cat(rows),torch.from_numpy(d['y']),torch.from_numpy(d['weight'])
    tr,y,w=features(sets['training']);dv,dy,dw=features(sets['classdev'])
    opt=torch.optim.AdamW(support.head.parameters(),lr=.0015,weight_decay=.001);rng=np.random.default_rng(seed);best=-np.inf
    def metric(f,y,d):
        support.eval()
        with torch.no_grad():p=support.from_features(f).sigmoid().numpy()
        yy=y.numpy();result=dict(auc=float(roc_auc_score(yy,p)),ap=float(average_precision_score(yy,p)),n=len(p))
        for k in ('mismatch','edited'):
            ix=(d['kind']=='genuine')|(d['kind']==k);result[k+'_auc']=float(roc_auc_score(yy[ix],p[ix]))
        return result
    hist=[]
    for i in range(steps):
        support.head.train();ix=rng.integers(len(tr),size=128);loss=torch.nn.functional.binary_cross_entropy_with_logits(support.from_features(tr[ix]),y[ix],weight=w[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (i+1)%100==0:
            met=metric(dv,dy,sets['classdev']);hist.append(dict(step=i+1,**met));print('support',i+1,met,flush=True)
            if met['auc']>best:
                best=met['auc'];torch.save(dict(config=support.config,state=support.state_dict(),step=i+1),out/'support.pt')
    support=load_support(out/'support.pt');report={'classdev':metric(dv,dy,sets['classdev'])}
    for split in ('heldout','fresh'):
        # Only after checkpoint selection.
        p=out/f'{split}_examples.npz'
        if p.exists():d=dict(np.load(p))
        else:d=build_examples(data,split,4,workers,2,seed+99);np.savez_compressed(p,**d)
        xx,yyval,ww=features(d);report[split]=metric(xx,yyval,d)
    summary=dict(train_rows=len(tr),classdev_history=hist,report=report,seconds=time.perf_counter()-start,no_checker_training=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('DONE',report,flush=True)

def load_support(path):
    ck=torch.load(path,map_location='cpu',weights_only=True);cfg=dict(ck['config']);reverse=NodeSetConditionEstimator(**cfg.pop('reverse_config'))
    s=NodeSetSupportEstimator(reverse,**cfg).eval();s.load_state_dict(ck['state']);s.requires_grad_(False);return s

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--per-class',type=int,default=16);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();fit(a.data,a.out,a.workers,a.per_class,a.steps)
