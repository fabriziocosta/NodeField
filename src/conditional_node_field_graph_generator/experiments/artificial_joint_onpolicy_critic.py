"""On-policy conditional critic: train on generated SEEN classes only."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from conditional_node_field_graph_generator.experiments.artificial_joint_critic import ArtificialCritic,features,_perturb,build_examples,evaluate,load_critic
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,predict_conditions
from conditional_node_field_graph_generator.typed_reconstruction import solve_generic
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import graph_from_arrays
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar


def acquire_one(p,q,seed,neighbors):
    rng=np.random.default_rng(seed);c=ArtificialCondition.from_vector(q);n=c.node_count
    # No checker involved in proposal or topology decoding.
    l=np.asarray(p.get('atom_prob',p.get('node_prob')))[:n].argmax(-1)
    pr=np.asarray(p['prob'])[:n,:n];degree=np.asarray(p['degree'])[:n]
    t,_=solve_generic(pr,degree,c.edge_count,time_limit=1.0,typed=True);a=(t>0).astype(np.int8)
    # Only now use independent true error as a supervision target.
    checker=ArtificialGrammar(c);xs=[];ys=[]
    def add(ll,aa,tt):
        xs.append(features(ll,aa,q,tt));ys.append(np.log1p(checker.error(graph_from_arrays(ll,aa,tt)).total))
    add(l,a,t)
    for i in range(neighbors):
        kind='rewire' if i%3 else 'edge_types';strength=1+int(rng.integers(3));ll,aa,tt=_perturb(l,a,t,rng,kind,strength);add(ll,aa,tt)
    return np.stack(xs),np.asarray(ys,np.float32)


def collect(net,head,q,draws,seed,neighbors,workers):
    specs=[]
    for j in range(draws):
        packets=predict_conditions(net,head,q,device='cpu',draw_seed=seed+j)
        specs.extend((p,v,seed+10000*j+i,neighbors) for i,(p,v) in enumerate(zip(packets,q)))
    start=time.perf_counter();xs=[];ys=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,batch_size=1,return_as='generator')(delayed(acquire_one)(*s) for s in specs)
        for i,(x,y) in enumerate(stream,1):
            xs.append(x);ys.append(y)
            if i%32==0 or i==len(specs):print('generated',i,'/',len(specs),'elapsed',round(time.perf_counter()-start,2),flush=True)
    return np.concatenate(xs),np.concatenate(ys)


def existing_heldout(path,unique=False):
    # Previously generated heldout records only used after model is frozen.
    rows=json.loads((path/'reconstruction_matched_adapted'/'generation.json').read_text())['rows'];xs=[];ys=[];seen=set()
    for r in rows:
        if not r['heldout']:continue
        key=json.dumps([r['condition'],r['nodes'],r['edges']],sort_keys=True)
        if unique and key in seen:continue
        seen.add(key)
        l=np.array([v for _,v in r['nodes']]);n=len(l);a=np.zeros((n,n),np.int8);t=a.copy()
        for u,v,typ in r['edges']:a[u,v]=a[v,u]=1;t[u,v]=t[v,u]=typ+1
        xs.append(features(l,a,r['condition'][:4],t));ys.append(np.log1p(r['error']))
    return np.stack(xs),np.asarray(ys,np.float32)


def train(path,workers=4,draws=4,neighbors=16,seed=19031,on_weight=8.):
    path=Path(path);start=time.perf_counter();torch.set_num_threads(2)
    m=json.loads((path/'metadata.json').read_text());q=np.asarray(m['train_classes'],np.float32);assert not set(map(tuple,q))&set(map(tuple,m['heldout_classes']))
    net,head=load_models(path/'models',variant='joint_matched',device='cpu',head_variant='generic_head_matched_adapted')
    gx,gy=collect(net,head,q,draws,seed,neighbors,workers);np.savez_compressed(path/'critic_onpolicy_train.npz',x=gx,y=gy)
    print('onpolicy examples',len(gy),'elapsed',round(time.perf_counter()-start,2),flush=True)
    base=dict(np.load(path/'training.npz'));x,y=build_examples(base,m['train_classes'],211,4,workers)
    xx=np.concatenate([x,gx]);yy=np.concatenate([y,gy]);weights=np.r_[np.ones(len(y)),np.full(len(gy),on_weight)]
    with threadpool_limits(limits=workers):model=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=31,min_samples_leaf=10,l2_regularization=.1,learning_rate=.10,random_state=seed).fit(xx,yy,sample_weight=weights)
    critic=ArtificialCritic(model)
    with (path/'critic_onpolicy.pkl.tmp').open('wb') as f:cloudpickle.dump(critic,f)
    (path/'critic_onpolicy.pkl.tmp').replace(path/'critic_onpolicy.pkl');print('ONPOLICY CRITIC READY',round(time.perf_counter()-start,2),flush=True)
    # After model frozen, evaluate separate seen generation seeds and existing heldout.
    vx,vy=collect(net,head,q,2,seed+100000,8,workers);old=load_critic(path/'critic.pkl').model
    def compare(ax,ay):
        # Some actual generated sets may have zero true exact-class outputs.
        from scipy.stats import spearmanr
        from sklearn.metrics import mean_absolute_error
        out={}
        for name,mod in [('original',old),('onpolicy',model)]:
            p=np.maximum(mod.predict(ax),0.);out[name]=dict(examples=len(ay),mae=float(mean_absolute_error(ay,p)),spearman=float(spearmanr(ay,p).statistic))
        return out
    result=dict(train_examples=len(y),onpolicy_examples=len(gy),onpolicy_weight=on_weight,train_draws=draws,train_conditions=len(q),seed=seed,seen_separate=compare(vx,vy),seconds=time.perf_counter()-start)
    hx,hy=existing_heldout(path);result['existing_heldout_after_freeze']=compare(hx,hy)
    ux,uy=existing_heldout(path,unique=True);result['existing_heldout_unique_after_freeze']=compare(ux,uy)
    (path/'critic-onpolicy-summary.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--workers',type=int,default=4);p.add_argument('--draws',type=int,default=4);p.add_argument('--neighbors',type=int,default=16);p.add_argument('--seed',type=int,default=19031);p.add_argument('--weight',type=float,default=8.);a=p.parse_args();train(a.path,a.workers,a.draws,a.neighbors,a.seed,a.weight)
