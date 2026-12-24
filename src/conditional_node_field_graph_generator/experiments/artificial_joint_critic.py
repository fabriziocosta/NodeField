"""Learn conditional graph error from training-only actual and corrupted graphs.

The independent grammar checker supplies regression labels ONLY during fit and
held-out evaluation. Inference uses compact generic typed graph statistics,
not grammar templates, realized parameters or an exact error oracle.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,roc_auc_score
from scipy.stats import spearmanr
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits


def _components(a):
    return 0 if not len(a) else int(connected_components(a,directed=False,return_labels=False))


def features(labels,a,q,edge_types=None):
    """Generic type/degree/connectivity descriptors; no requested motif errors."""
    labels=np.asarray(labels,int);a=np.asarray(a)>0;q=np.asarray(q,float);n=len(labels)
    # Label alphabets are semantically available. Pool raw labels and their
    # coarse type groups as generic typed subgraph statistics, not templates.
    lab=np.clip(labels,0,8);ty=lab//3;ii,jj=np.where(np.triu(a,1));deg=a.sum(1)
    if edge_types is None:edge=np.maximum(ty[ii],ty[jj])+1
    else:edge=np.asarray(edge_types)[ii,jj]
    f=[*q,n,len(ii),_components(a),*np.bincount(lab,minlength=9),*np.bincount(np.minimum(deg,9),minlength=10)]
    # Typed edge profile and joint label-degree histograms.
    f.extend(np.bincount(np.minimum(lab[ii],lab[jj])*9+np.maximum(lab[ii],lab[jj]),minlength=81))
    f.extend(np.bincount(np.clip(edge,0,3),minlength=4))
    f.extend(np.bincount(ty*10+np.minimum(deg,9),minlength=30))
    for g in range(3):
        ix=np.flatnonzero(ty==g);b=a[np.ix_(ix,ix)];inside=b.sum(1);cross=deg[ix]-inside
        f.extend([len(ix),int(b.sum()//2),_components(b),*np.bincount(np.minimum(inside,9),minlength=10),*np.bincount(np.minimum(cross,9),minlength=10)])
    return np.asarray(f,np.float32)


class ArtificialCritic:
    def __init__(self,model):self.model=model
    def predict(self,labels,adjacencies,q,edge_types=None):
        a=np.asarray(adjacencies);ls=np.asarray(labels);qq=np.asarray(q)
        if a.ndim==2:a=a[None]
        if ls.ndim==1:ls=np.broadcast_to(ls,(len(a),len(ls)))
        if qq.ndim==1:qq=np.broadcast_to(qq,(len(a),len(qq)))
        if edge_types is not None:
            edge_types=np.asarray(edge_types)
            if edge_types.ndim==2:edge_types=edge_types[None]
        if len(ls)!=len(a) or len(qq)!=len(a):raise ValueError('Critic batch mismatch')
        x=np.stack([features(l,b,c,None if edge_types is None else edge_types[i]) for i,(l,b,c) in enumerate(zip(ls,a,qq))])
        return np.maximum(self.model.predict(x),0.)

    def predict_graphs(self,graphs,q):
        qq=np.asarray(q);qq=np.broadcast_to(qq,(len(graphs),4)) if qq.ndim==1 else qq
        xs=[]
        for g,c in zip(graphs,qq):
            import networkx as nx
            v=list(g);l=[g.nodes[x].get('label',0) for x in v];a=nx.to_numpy_array(g,nodelist=v,weight=None,dtype=int)
            ind={x:i for i,x in enumerate(v)};et=np.zeros_like(a)
            for u,w,d in g.edges(data=True):et[ind[u],ind[w]]=et[ind[w],ind[u]]=int(d.get('label',0))+1
            xs.append(features(l,a,c,et))
        return np.maximum(self.model.predict(np.stack(xs)),0.)


def load_critic(path):
    with open(path,'rb') as f:return load_trusted_artifact(f)


def _perturb(labels,a,types,rng,kind,strength):
    l=labels.copy();b=a.copy();t=types.copy();n=len(l)
    if kind in ('rewire','mixed'):
        for _ in range(strength):
            edge=np.argwhere(np.triu(b,1)>0);absent=np.argwhere(np.triu(np.ones_like(b)-b,1)>0)
            if len(edge) and len(absent):
                u,v=edge[rng.integers(len(edge))];w,z=absent[rng.integers(len(absent))]
                b[u,v]=b[v,u]=0;t[u,v]=t[v,u]=0;b[w,z]=b[z,w]=1
                t[w,z]=t[z,w]=1+max(l[w]//3,l[z]//3)
    if kind in ('labels','mixed'):
        for _ in range(strength):
            u,v=rng.choice(n,2,replace=False)
            if rng.random()<.5:l[u],l[v]=l[v],l[u]
            else:l[u]=int(rng.integers(9))
        # Half of corruptions obey endpoint edge types; the others teach typed
        # edge feasibility directly rather than accidentally hide it.
        if rng.random()<.5:t=np.where(b,1+np.maximum(l[:,None]//3,l[None,:]//3),0).astype(np.int8)
    if kind=='edge_types':
        edge=np.argwhere(np.triu(b,1)>0)
        for _ in range(strength):
            u,v=edge[rng.integers(len(edge))];t[u,v]=t[v,u]=1+int(rng.integers(3))
    return l,b,t


def examples_block(data,indices,classes,seed,negative_count):
    from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import graph_from_arrays
    from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar
    checkers={tuple(c):ArtificialGrammar(ArtificialCondition.from_vector(c)) for c in classes}
    condition_counts={}
    for c in classes:
        k=ArtificialCondition.from_vector(c);condition_counts.setdefault((k.node_count,k.edge_count),[]).append(tuple(c))
    xx=[];yy=[]
    for i in indices:
        rng=np.random.default_rng(seed+int(i));n=int(data['n'][i]);q=data['q'][i];l=data['labels'][i,:n];a=data['adj'][i,:n,:n];t=data['edge_types'][i,:n,:n]
        def add(ll,aa,tt,query):
            e=checkers[tuple(query)].error(graph_from_arrays(ll,aa,tt)).total
            xx.append(features(ll,aa,query,tt));yy.append(np.log1p(e))
        add(l,a,t,q)
        for k in range(negative_count):
            kind=['rewire','labels','mixed','edge_types'][k%4];strength=1+int(rng.integers(max(2,n//4)))
            ll,aa,tt=_perturb(l,a,t,rng,kind,strength);add(ll,aa,tt,q)
        others=[c for c in condition_counts[(n,int(data['e'][i]))] if c!=tuple(q)]
        if others:add(l,a,t,others[rng.integers(len(others))])
    return np.stack(xx),np.array(yy,np.float32)


def build_examples(data,classes,seed,negatives,workers):
    indices=np.arange(len(data['q']));chunks=[indices[i:i+128] for i in range(0,len(indices),128)]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers,batch_size=1)(delayed(examples_block)(data,ix,classes,seed,negatives) for ix in chunks)
    return np.concatenate([x for x,_ in parts]),np.concatenate([y for _,y in parts])


def evaluate(model,x,y):
    p=np.maximum(model.predict(x),0.);return dict(examples=len(y),mean_absolute_log_error=float(mean_absolute_error(y,p)),spearman=float(spearmanr(y,p).statistic),valid_auc=float(roc_auc_score(y==0,-p)),valid=int((y==0).sum()),mean_pred_valid=float(p[y==0].mean()),mean_pred_invalid=float(p[y>0].mean()))


def hard_negative_evaluation(critic,held,metadata,path):
    """Post-fit true graph, correct q versus every alternative with same N/E."""
    from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import graph_from_arrays,score_graph
    from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition
    groups={};held_classes=set(map(tuple,metadata['heldout_classes']))
    for q in metadata['train_classes']+metadata['heldout_classes']:
        c=ArtificialCondition.from_vector(q);groups.setdefault((c.node_count,c.edge_count),[]).append(q)
    rows=[]
    for i,n in enumerate(held['n']):
        q=held['q'][i];a=held['adj'][i,:n,:n];l=held['labels'][i,:n];t=held['edge_types'][i,:n,:n]
        g=graph_from_arrays(l,a,t);qq=[q]+[v for v in groups[(int(n),int(held['e'][i]))] if tuple(v)!=tuple(q)]
        pred=critic.predict(l,np.broadcast_to(a,(len(qq),n,n)),np.array(qq),np.broadcast_to(t,(len(qq),n,n)))
        errs=[score_graph(v,g)['grammar_error'] for v in qq]
        for j in range(1,len(qq)):
            assert errs[j]>0
            rows.append((float(pred[0]),float(pred[j]),errs[j],tuple(qq[j]) in held_classes))
    r=np.array(rows);same=r[r[:,3]>0]
    result=dict(mismatched_same_ne_pairs=len(r),accuracy=float((r[:,0]<r[:,1]).mean()),mean_margin=float((r[:,1]-r[:,0]).mean()),heldout_to_heldout_pairs=len(same),heldout_to_heldout_accuracy=float((same[:,0]<same[:,1]).mean()))
    (path/'critic-hard-negative-summary.json').write_text(json.dumps(result,indent=2)+'\n');return result

def train(path,workers=4,negatives=4,seed=211):
    start=time.perf_counter();path=Path(path);m=json.loads((path/'metadata.json').read_text());classes=m['train_classes'];train=dict(np.load(path/'training.npz'));dev=dict(np.load(path/'dev.npz'))
    assert set(map(tuple,train['q']))==set(map(tuple,classes)) and not set(map(tuple,m['heldout_classes']))&set(map(tuple,classes))
    x,y=build_examples(train,classes,seed,negatives,workers);print('train examples',len(y),'elapsed',round(time.perf_counter()-start,2),flush=True)
    with threadpool_limits(limits=workers):model=HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=31,min_samples_leaf=10,l2_regularization=.1,learning_rate=.12,random_state=seed).fit(x,y)
    critic=ArtificialCritic(model)
    with (path/'critic.pkl.tmp').open('wb') as f:cloudpickle.dump(critic,f)
    (path/'critic.pkl.tmp').replace(path/'critic.pkl');print('CRITIC READY',path/'critic.pkl',round(time.perf_counter()-start,2),flush=True)
    # All dev examples use separate source graphs. Held-out class examples are
    # generated solely for post-fit diagnosis (the model is already frozen).
    with threadpool_limits(limits=1):
        result={'training':evaluate(model,x,y)}
        dx,dy=build_examples(dev,classes,seed+100000,negatives,workers);result['dev']=evaluate(model,dx,dy)
        held=dict(np.load(path/'heldout.npz'));hx,hy=build_examples(held,m['heldout_classes'],seed+200000,negatives,workers);result['heldout']=evaluate(model,hx,hy)
        hard_negative_evaluation(critic,held,m,path)
    result.update(training_classes=len(classes),heldout_classes=len(m['heldout_classes']),feature_dim=x.shape[1],target='log1p(grammar_error)',negatives=negatives,seed=seed,seconds=time.perf_counter()-start)
    (path/'critic-summary.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--workers',type=int,default=4);p.add_argument('--negatives',type=int,default=4);p.add_argument('--seed',type=int,default=211);a=p.parse_args();train(a.path,a.workers,a.negatives,a.seed)
