"""Learn graph NSPPK -> four requested structural coordinates, no motif rules.

All model selection uses an inner class-disjoint split of available training
classes. Refit chosen hyperparameters on the full training split, then freeze
before evaluating independently sampled seen and entirely held-out classes.
"""
from __future__ import annotations
import argparse,json,time,math,collections,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,vstack,hstack,issparse,save_npz,load_npz
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler,StandardScaler,normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed,parallel_config
from nsppk import NSPPK
from conditional_node_field_graph_generator.nsppk_graph_embedding import NSPPKGraphEmbedding,GraphConditionPredictor,load_predictor
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import graph_from_arrays

DATA=Path('.artifacts/artificial_joint_set/wide')
OUT=Path('.artifacts/artificial_joint_set/reverse_condition')
PARAMETERS=('cycle_length','path_length','num_rays','ray_length')
GRAPH_CONFIG=dict(radius=2,distance=4,connector=1,nbits=11,dense=False,parallel=False)


class DescriptorView(BaseEstimator,TransformerMixin):
    """Generic count-descriptor transforms; no semantic motif coordinates."""
    def __init__(self,mode='log',count_indices=(0,1),include_counts=True):
        self.mode=mode;self.count_indices=count_indices;self.include_counts=include_counts
    def fit(self,x,y=None):return self
    def transform(self,x):
        a=csr_matrix(x,dtype=np.float32).copy()
        counts=a[:,list(self.count_indices)].toarray() if self.count_indices else np.empty((a.shape[0],0),np.float32)
        if self.mode=='raw':pass
        elif self.mode=='log':a.data=np.log1p(a.data)
        elif self.mode in ('relative_log','hellinger','frequency'):
            # Remove explicit count coordinates from shape part while retaining
            # them separately when requested. Row mass is generic descriptor mass.
            a=a.tolil();a[:,list(self.count_indices)]=0;a=a.tocsr();a.eliminate_zeros()
            if self.mode=='relative_log':
                den=np.maximum(counts[:,0] if counts.shape[1] else np.asarray(a.sum(1)).ravel(),1.)
                a=a.multiply((1./den)[:,None]).tocsr();a.data=np.log1p(a.data)
            else:
                a=normalize(a,norm='l1',copy=False)
                if self.mode=='hellinger':a.data=np.sqrt(a.data)
        else:raise ValueError(self.mode)
        if self.include_counts and self.mode in ('relative_log','hellinger','frequency'):
            # Mild scaling keeps explicit graph-size coordinates informative,
            # without drowning out the rest of a normalized count profile.
            a=hstack([a,csr_matrix(np.log1p(counts)/4.)],format='csr')
        return a


class DenseView(BaseEstimator,TransformerMixin):
    def fit(self,x,y=None):return self
    def transform(self,x):return x.toarray() if issparse(x) else np.asarray(x)


class WeightedEnsemble:
    def __init__(self,models,weights):self.models=list(models);self.weights=np.asarray(weights,float)/np.sum(weights)
    def predict(self,x):return sum(w*np.asarray(m.predict(x)) for w,m in zip(self.weights,self.models))


def graph_block(labels,adj,types,ns,encoder):
    gs=[graph_from_arrays(l[:n],a[:n,:n],t[:n,:n]) for l,a,t,n in zip(labels,adj,types,ns)]
    return encoder.transform(gs)


def encode_split(path,split,encoder,out,workers):
    source=path/f'{split}.npz';dest=out/f'{split}-embeddings.npz';stamp=dest.with_suffix('.json')
    d=np.load(source);q=d['q'];n=d['n'];e=d['e']
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest();signature=dict(source_sha256=source_hash,graph_config=GRAPH_CONFIG,rows=len(q))
    if dest.is_file() and stamp.is_file() and json.loads(stamp.read_text())==signature:
        x=load_npz(dest);assert x.shape[0]==len(q);return x,q,n,e
    labels=d['labels'];adj=d['adj'];types=d['edge_types'];start=time.perf_counter()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers,batch_size=1)(delayed(graph_block)(labels[i:i+64],adj[i:i+64],types[i:i+64],n[i:i+64],encoder) for i in range(0,len(n),64))
    x=vstack(parts,format='csr');assert np.array_equal(x[:,0].toarray().ravel(),n) and np.array_equal(x[:,1].toarray().ravel(),2*e)
    save_npz(dest,x);stamp.write_text(json.dumps(signature,indent=2)+'\n');print('embedded',split,len(q),'seconds',round(time.perf_counter()-start,2),flush=True)
    return x,q,n,e


def check_reference(path,encoder,seed=914):
    d=np.load(path/'training.npz');rng=np.random.default_rng(seed);ix=rng.choice(len(d['n']),min(64,len(d['n'])),replace=False)
    gs=[graph_from_arrays(d['labels'][i,:d['n'][i]],d['adj'][i,:d['n'][i],:d['n'][i]],d['edge_types'][i,:d['n'][i],:d['n'][i]]) for i in ix]
    a=encoder.kernel.transform(gs);b=encoder.transform(gs)
    diff=(a-b).tocsr();assert diff.nnz==0
    return dict(graphs=len(gs),reference_exact=True,max_abs_difference=0)


def inner_split(q,n,e,seed=914,val_fraction=.25):
    classes,index=np.unique(q,axis=0,return_index=True);keys=list(map(tuple,classes));counts=np.stack([n[index],e[index]],axis=1)
    rng=np.random.default_rng(seed);nval=max(2,round(len(classes)*val_fraction));nval=min(nval,len(classes)-2)
    levels=[np.unique(classes[:,j]) for j in range(classes.shape[1])];best=None
    for _ in range(4000):
        vi=rng.choice(len(classes),nval,replace=False);mask=np.ones(len(classes),bool);mask[vi]=False;train=classes[mask];val=classes[vi]
        # Prefer balanced levels and known-N/E companions. This selection uses
        # only class/count metadata, never graph embeddings or held-out targets.
        score=0.
        for j,lv in enumerate(levels):
            for x in lv:
                want=nval*np.mean(classes[:,j]==x);actual=np.sum(val[:,j]==x)
                score+=(actual-want)**2+30*(not np.any(train[:,j]==x))+12*(actual==0)
        train_counts=set(map(tuple,counts[mask]));score+=20*sum(tuple(c) not in train_counts for c in counts[vi])
        if best is None or score<best[0]:best=(score,vi.copy())
        if score==0:break
    val_classes={tuple(map(float,keys[j])) for j in best[1]};mask=np.array([tuple(row) in val_classes for row in q])
    return ~mask,mask,sorted(val_classes),float(best[0])


def condition_scale(q):
    # Range normalization gives equal importance to each requested coordinate.
    return np.maximum(np.ptp(np.asarray(q,float),axis=0),1.)


def rounded_levels(pred,levels):
    return np.stack([lv[np.abs(pred[:,j,None]-lv[None]).argmin(1)] for j,lv in enumerate(levels)],axis=1)


def corr(y,p,rank=False):
    if len(y)<2 or np.ptp(y)==0 or np.ptp(p)==0:return None
    return float(spearmanr(y,p).statistic if rank else np.corrcoef(y,p)[0,1])


def metrics(y,p,scale,levels):
    p=np.asarray(p,float);y=np.asarray(y,float);d=p-y;r=rounded_levels(p,levels);qkeys,ids=np.unique(y,axis=0,return_inverse=True)
    class_means=np.stack([p[ids==i].mean(0) for i in range(len(qkeys))]);cr=rounded_levels(class_means,levels)
    result=dict(normalized_mae=float(np.mean(np.abs(d)/scale)),normalized_rmse=float(np.sqrt(np.mean((d/scale)**2))),all_exact_rounded=float(np.all(r==y,axis=1).mean()),class_mean_all_exact_rounded=float(np.all(cr==qkeys,axis=1).mean()),samples=len(y),classes=len(qkeys))
    rows=[]
    for j,name in enumerate(PARAMETERS if y.shape[1]==4 else [f'condition_{k}' for k in range(y.shape[1])]):
        rows.append(dict(parameter=name,mae=float(np.abs(d[:,j]).mean()),rmse=float(np.sqrt((d[:,j]**2).mean())),pearson=corr(y[:,j],p[:,j]),spearman=corr(y[:,j],p[:,j],True),rounded_exact=float((r[:,j]==y[:,j]).mean()),class_mean_mae=float(np.abs(class_means[:,j]-qkeys[:,j]).mean()),class_mean_pearson=corr(qkeys[:,j],class_means[:,j])))
    return result,rows


class SizeMean:
    """Empirical condition mean at same raw graph N/E; no shape information."""
    def fit(self,x,y):
        c=x[:,:2].toarray() if issparse(x) else np.asarray(x)[:,:2];self.globalmean=np.asarray(y).mean(0);self.lookup={tuple(k):np.asarray(y)[(c==k).all(1)].mean(0) for k in np.unique(c,axis=0)};return self
    def predict(self,x):
        c=x[:,:2].toarray() if issparse(x) else np.asarray(x)[:,:2]
        return np.stack([self.lookup.get(tuple(k),self.globalmean) for k in c])


def create_model(spec,x,workers):
    kind=spec['kind'];view=DescriptorView(spec.get('view','log'))
    if kind=='size':return SizeMean()
    if kind=='ridge':return make_pipeline(view,MaxAbsScaler(),Ridge(alpha=spec['alpha'],solver='lsqr',tol=1e-5,max_iter=1000))
    if kind=='knn':return make_pipeline(view,KNeighborsRegressor(n_neighbors=spec['k'],weights='distance',metric='euclidean',algorithm='brute',n_jobs=workers))
    if kind=='krr':
        z=view.transform(x);rng=np.random.default_rng(914);ids=rng.choice(x.shape[0],min(x.shape[0],512),replace=False);v=z[ids];d=np.asarray((v.multiply(v)).sum(1)).ravel();dist=d[:,None]+d[None]-2*(v@v.T).toarray();median=float(np.median(dist[np.triu_indices(v.shape[0],1)]));gamma=spec['gamma_factor']/max(median,1e-8)
        return make_pipeline(view,TransformedTargetRegressor(regressor=KernelRidge(alpha=spec['alpha'],kernel='rbf',gamma=gamma),transformer=StandardScaler()))
    if kind=='trees':return make_pipeline(view,ExtraTreesRegressor(n_estimators=spec.get('trees',160),max_features=spec.get('max_features',.35),min_samples_leaf=spec.get('leaf',2),n_jobs=workers,random_state=914))
    if kind=='hgb':return make_pipeline(view,TruncatedSVD(n_components=spec.get('svd',96),random_state=0),MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=spec.get('iterations',160),max_leaf_nodes=31,min_samples_leaf=12,l2_regularization=.1,learning_rate=.1,random_state=914),n_jobs=1))
    if kind=='mlp':return make_pipeline(view,TruncatedSVD(n_components=spec.get('svd',128),random_state=0),StandardScaler(),TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=spec.get('hidden',(128,128)),activation='relu',alpha=.01,batch_size=64,learning_rate_init=.001,max_iter=spec.get('iterations',240),early_stopping=True,n_iter_no_change=20,random_state=914),transformer=StandardScaler()))
    raise ValueError(kind)


def model_specs(quick=False):
    specs=[dict(name='size_mean',kind='size')]
    for v in ('log','relative_log','hellinger'):
        for a in (.3,3.,30.):specs.append(dict(name=f'ridge_{v}_{a:g}',kind='ridge',view=v,alpha=a))
    for k in (3,12,32):specs.append(dict(name=f'knn_hellinger_{k}',kind='knn',view='hellinger',k=k))
    for v in ('hellinger','relative_log'):
        for gamma in (.5,2.):
            for a in (.01,.1):specs.append(dict(name=f'krr_{v}_{gamma:g}_{a:g}',kind='krr',view=v,gamma_factor=gamma,alpha=a))
    specs.extend([dict(name='trees_raw',kind='trees',view='raw'),dict(name='trees_relative',kind='trees',view='relative_log'),dict(name='hgb_svd96',kind='hgb',view='log'),dict(name='mlp_svd128',kind='mlp',view='relative_log')])
    if quick:specs=[s for s in specs if s['kind'] in ('size','ridge') or s['name'] in ('krr_relative_log_0.5_0.01','krr_relative_log_0.5_0.1','hgb_svd96','mlp_svd128')]
    return specs


def hard_negative_condition_test(pred,y,n,e,classes,scale):
    group=collections.defaultdict(list)
    for c,nn,ee in classes:group[(int(nn),int(ee))].append(tuple(c))
    rows=[]
    for i,(p,q) in enumerate(zip(pred,y)):
        correct=np.mean(((p-q)/scale)**2)
        for wrong in group[(int(n[i]),int(e[i]))]:
            if tuple(q)==wrong:continue
            alt=np.mean(((p-np.array(wrong))/scale)**2)
            rows.append((correct,alt))
    r=np.asarray(rows,float)
    return dict(pairs=len(r),strict_accuracy=float((r[:,0]<r[:,1]).mean()) if len(r) else None,tie_adjusted_accuracy=float(((r[:,0]<r[:,1])+0.5*(r[:,0]==r[:,1])).mean()) if len(r) else None,mean_margin=float(np.mean(r[:,1]-r[:,0])) if len(r) else None)


def within_ne_correlations(records):
    """Demean predictions/targets by exact N/E to test shape-only variation."""
    frame=pd.DataFrame(records);rows=[]
    names=[k.removeprefix('requested_') for k in frame.columns if k.startswith('requested_')]
    for (split,model),g in frame.groupby(['split','model']):
        for k in names:
            a=g[f'requested_{k}'];b=g[f'predicted_{k}']
            aa=a-a.groupby([g.n,g.e]).transform('mean');bb=b-b.groupby([g.n,g.e]).transform('mean')
            keep=g.groupby(['n','e'])[f'requested_{k}'].transform('nunique')>1
            r=float(np.corrcoef(aa[keep],bb[keep])[0,1]) if int(keep.sum())>1 and np.ptp(bb[keep])>1e-10 else np.nan
            rows.append(dict(split=split,model=model,parameter=k,rows_with_same_ne_variation=int(keep.sum()),within_ne_pearson=r))
    return pd.DataFrame(rows)


def train(data,out,workers=4,seed=914,quick=False):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    # Pre-fit stateless graph kernel exactly as the existing molecular graph
    # descriptor; all label interpretation is delegated to NSPPK.
    d=np.load(data/'training.npz');n=int(d['n'][0]);g=graph_from_arrays(d['labels'][0,:n],d['adj'][0,:n,:n],d['edge_types'][0,:n,:n]);kernel=NSPPK(**GRAPH_CONFIG).fit([g]);enc=NSPPKGraphEmbedding(kernel)
    reference=check_reference(data,enc,seed)
    x,y,n,e=encode_split(data,'training',enc,out,workers)
    dx,dy,dn,de=encode_split(data,'dev',enc,out,workers)
    tr,va,val_classes,split_score=inner_split(y,n,e,seed);val_set=set(map(tuple,val_classes));dv=np.array([tuple(q) in val_set for q in dy])
    xx=x[tr];yy=y[tr];vx=vstack([x[va],dx[dv]],format='csr');vy=np.concatenate([y[va],dy[dv]])
    inner_rows=len(vy);classdev_rows=0
    if (data/'classdev.npz').exists():
        cx,cy,cn,ce=encode_split(data,'classdev',enc,out,workers)
        assert not set(map(tuple,y))&set(map(tuple,cy))
        vx=vstack([vx,cx],format='csr');vy=np.concatenate([vy,cy]);classdev_rows=len(cy)
    assert not set(map(tuple,yy))&set(map(tuple,vy));scale=condition_scale(yy);levels=[np.unique(yy[:,i]) for i in range(y.shape[1])]
    def selection_metrics(p):
        result,_=metrics(vy,p,scale,levels)
        inner,_=metrics(vy[:inner_rows],p[:inner_rows],scale,levels);result['inner_normalized_mae']=inner['normalized_mae']
        if classdev_rows:
            extra,_=metrics(vy[inner_rows:],p[inner_rows:],scale,levels)
            result['classdev_normalized_mae']=extra['normalized_mae'];result['selection_score']=.5*(inner['normalized_mae']+extra['normalized_mae'])
        else:result['selection_score']=inner['normalized_mae']
        return result
    rows=[];predictions={};models={};specs=model_specs(quick)
    for spec in specs:
        name=spec['name'];t=time.perf_counter()
        try:
            model=create_model(spec,xx,workers)
            with threadpool_limits(limits=workers):model.fit(xx,yy);p=model.predict(vx)
            result=selection_metrics(p);rows.append(dict(model=name,seconds=time.perf_counter()-t,**result));predictions[name]=p;models[name]=model
            print(name,'inner MAE',round(result['selection_score'],4),'exact4',round(result['all_exact_rounded'],3),'sec',round(time.perf_counter()-t,2),flush=True)
        except Exception as exc:
            print('FAILED',name,type(exc).__name__,str(exc)[:200],flush=True)
    if len(rows)<2:raise RuntimeError('No learned reverse model fitted')
    table=pd.DataFrame(rows).sort_values('selection_score');table.to_csv(out/'inner_model_selection.csv',index=False)
    top=[r['model'] for r in sorted(rows,key=lambda r:r['selection_score']) if r['model']!='size_mean'][:3]
    # Predeclare ensemble candidates of top 2 or top 3 equally weighted on
    # the inner dev; select on that split only.
    combos=[(name,[name]) for name in top]
    for k in (2,3):
        if len(top)>=k:combos.append((f'mean_top{k}',top[:k]))
    combo_scores=[]
    for name,names in combos:
        p=np.mean([predictions[k] for k in names],axis=0);r=selection_metrics(p);combo_scores.append(dict(name=name,models=names,**r))
    chosen=min(combo_scores,key=lambda r:r['selection_score']);print('SELECTED',chosen,flush=True)
    # Refit chosen fixed models on all declared training classes only.
    lookup={s['name']:s for s in specs};final=[]
    with threadpool_limits(limits=workers):
        for name in chosen['models']:
            model=create_model(lookup[name],x,workers);model.fit(x,y);final.append(model)
        baseline=SizeMean().fit(x,y)
    scale=condition_scale(y);levels=[np.unique(y[:,i]) for i in range(y.shape[1])]
    final_model=final[0] if len(final)==1 else WeightedEnsemble(final,[1]*len(final))
    meta=dict(data_dir=str(data),graph_config=GRAPH_CONFIG,seed=seed,selection='inner class disjoint normalized MAE; no test selection',inner_train_classes=len(set(map(tuple,yy))),inner_validation_classes=len(val_classes),inner_validation_conditions=val_classes,inner_split_score=split_score,inner_train_graphs=len(yy),inner_val_graphs=inner_rows,classdev_graphs=classdev_rows,selected=chosen,ensemble_candidates=combo_scores,full_training_classes=len(set(map(tuple,y))),full_training_graphs=len(y),condition_scale=scale.tolist(),reference_equivalence=reference)
    predictor=GraphConditionPredictor(enc,final_model,scale,metadata=meta);predictor.save(out/'model.pkl');print('REVERSE MODEL FROZEN',out/'model.pkl',flush=True)
    # Held-out descriptor encoding/evaluation only AFTER model persisted.
    all_records=[];summary=[];paramrows=[];negative={}
    classes=[]
    splits=[k for k in ('training','dev','classdev','seen','heldout','fresh') if (data/f'{k}.npz').exists()]
    for split in splits:
        data_np=np.load(data/f'{split}.npz');keys,first=np.unique(data_np['q'],axis=0,return_index=True);classes.extend((q,int(data_np['n'][i]),int(data_np['e'][i])) for q,i in zip(keys,first))
    classes=list({tuple(q):(q,nn,ee) for q,nn,ee in classes}.values())
    for split in [k for k in splits if k!='training']:
        sx,sy,sn,se=encode_split(data,split,enc,out,workers)
        with threadpool_limits(limits=workers):pairs=[('reverse',predictor.predict_embeddings(sx)),('size_only',baseline.predict(sx))]
        for name,p in pairs:
            r,pr=metrics(sy,p,scale,levels);summary.append(dict(split=split,model=name,**r));paramrows.extend(dict(split=split,model=name,**z) for z in pr)
            negative[f'{split}_{name}']=hard_negative_condition_test(p,sy,sn,se,classes,scale)
            for i,(q,qhat,nn,ee) in enumerate(zip(sy,p,sn,se)):
                row=dict(split=split,model=name,sample=i,n=int(nn),e=int(ee))
                for j,k in enumerate(PARAMETERS if sy.shape[1]==4 else range(sy.shape[1])):row[f'requested_{k}']=float(q[j]);row[f'predicted_{k}']=float(qhat[j])
                row['reverse_error']=float(np.mean(((qhat-q)/scale)**2));all_records.append(row)
    pd.DataFrame(summary).to_csv(out/'reverse_summary.csv',index=False);pd.DataFrame(paramrows).to_csv(out/'per_parameter.csv',index=False);pd.DataFrame(all_records).to_csv(out/'predictions.csv',index=False)
    within_ne_correlations(all_records).to_csv(out/'within_ne_parameter_correlations.csv',index=False)
    meta.update(hard_negative_same_ne=negative,elapsed_seconds=time.perf_counter()-start);(out/'metadata.json').write_text(json.dumps(meta,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n');print(pd.DataFrame(summary).round(4).to_string(index=False),flush=True);print('COMPLETE',meta['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=914);p.add_argument('--quick',action='store_true');a=p.parse_args();train(a.data,a.out,a.workers,a.seed,a.quick)
