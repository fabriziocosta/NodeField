"""Scalable landmark approximation of the selected graph RBF reverse model.

Landmark counts and ridge strengths selected by the same class-disjoint
inner/classdev protocol as the exact model. Frozen heldout scores evaluated
only after choosing the smallest landmark rank within 5% of exact validation
MAE (or the best validation model if none meets that threshold).
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,vstack,load_npz
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils.extmath import row_norms,safe_sparse_dot
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.nsppk_graph_embedding import GraphConditionPredictor,load_predictor
from conditional_node_field_graph_generator.experiments.artificial_reverse_condition import DescriptorView,inner_split,condition_scale,metrics,hard_negative_condition_test


class LandmarkRBFModel:
    """Approximate fitted RBF with fixed landmark count, collapsed linear readout."""
    def __init__(self,view,landmarks,gamma,dual,offset,target_scaler):
        self.view=view;self.gamma=float(gamma);self.dual=np.asarray(dual,np.float32);self.offset=np.asarray(offset,np.float32);self.scaler=target_scaler
        support=csr_matrix(landmarks,dtype=np.float64);self.norm2=row_norms(support,squared=True);self.support_transpose=support.T.tocsr()
    def predict(self,x):
        z=csr_matrix(self.view.transform(x),dtype=np.float64);d=-2*safe_sparse_dot(z,self.support_transpose,dense_output=True)
        d+=row_norms(z,squared=True)[:,None];d+=self.norm2[None,:];k=d.astype(np.float32);np.maximum(k,0,out=k);k*=-self.gamma;np.exp(k,out=k)
        return self.scaler.inverse_transform(k@self.dual+self.offset)


def choose_landmarks(y,rank,seed):
    # Balanced random landmark coverage across the allowed training classes.
    # Still generic labels and arbitrary condition vectors.
    rng=np.random.default_rng(seed);_,inv=np.unique(y,axis=0,return_inverse=True);groups=[rng.permutation(np.flatnonzero(inv==i)).tolist() for i in range(inv.max()+1)];order=rng.permutation(len(groups));out=[]
    while len(out)<rank:
        before=len(out)
        for i in order:
            if groups[i]:out.append(groups[i].pop())
            if len(out)>=rank:break
        if len(out)==before:break
    return np.asarray(out,int)


def basis(x,y,rank,gamma,seed):
    view=DescriptorView('relative_log');z=view.transform(x);idx=choose_landmarks(y,rank,seed);landmark=z[idx]
    w=np.asarray(rbf_kernel(landmark,landmark,gamma=gamma),np.float64)
    e,u=np.linalg.eigh((w+w.T)*.5);invsqrt=((u/np.sqrt(np.maximum(e,1e-7)))@u.T).astype(np.float32)
    k=rbf_kernel(z,landmark,gamma=gamma);phi=k@invsqrt;return view,landmark,invsqrt,phi


def fit_basis(view,landmark,invsqrt,phi,y,gamma,alpha):
    scaler=StandardScaler().fit(y);r=Ridge(alpha=alpha,solver='cholesky').fit(phi,scaler.transform(y))
    dual=invsqrt@r.coef_.T
    return LandmarkRBFModel(view,landmark,gamma,dual,r.intercept_,scaler)


def get(data,reverse,split):
    d=np.load(data/f'{split}.npz');return load_npz(reverse/f'{split}-embeddings.npz'),d['q'],d['n'],d['e']


def run(data,reverse,out,workers=4,seed=914):
    data=Path(data);reverse=Path(reverse);out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();exact=load_predictor(reverse/'model.pkl')
    x,y,n,e=get(data,reverse,'training');dx,dy,_,_=get(data,reverse,'dev');tr,va,val_classes,_=inner_split(y,n,e,seed);valset=set(map(tuple,val_classes));dv=np.array([tuple(c) in valset for c in dy]);xx=x[tr];yy=y[tr]
    vx=vstack([x[va],dx[dv]],format='csr');vy=np.concatenate([y[va],dy[dv]]);inner_rows=len(vy)
    if (data/'classdev.npz').exists():cx,cy,_,_=get(data,reverse,'classdev');vx=vstack([vx,cx],format='csr');vy=np.concatenate([vy,cy])
    scale=condition_scale(yy);levels=[np.unique(yy[:,i]) for i in range(y.shape[1])]
    # The selected exact RBF model's gamma is train-derived and fixed.
    gamma=float(exact.model.steps[-1][1].regressor_.gamma)
    try:threshold=float(exact.metadata['selected']['selection_score'])*1.05
    except KeyError:threshold=float(exact.metadata['selected']['normalized_mae'])*1.05
    rows=[]
    with threadpool_limits(limits=workers):
        for rank in (256,512,1024,2048):
            if rank>len(yy):continue
            t=time.perf_counter();view,landmark,w,phi=basis(xx,yy,rank,gamma,seed)
            for alpha in (.01,.1):
                model=fit_basis(view,landmark,w,phi,yy,gamma,alpha);pred=model.predict(vx);r,_=metrics(vy,pred,scale,levels)
                rin,_=metrics(vy[:inner_rows],pred[:inner_rows],scale,levels);score=rin['normalized_mae']
                if len(vy)>inner_rows:
                    rex,_=metrics(vy[inner_rows:],pred[inner_rows:],scale,levels);score=.5*(score+rex['normalized_mae'])
                rows.append(dict(rank=rank,alpha=alpha,selection_score=score,normalized_mae=r['normalized_mae'],exact4=r['all_exact_rounded'],seconds=time.perf_counter()-t));print('landmarks',rank,alpha,round(score,4),'sec',round(time.perf_counter()-t,2),flush=True)
        table=pd.DataFrame(rows);table.to_csv(out/'landmark-selection.csv',index=False)
        eligible=table[table.selection_score<=threshold];chosen=(eligible.sort_values(['rank','selection_score']).iloc[0] if len(eligible) else table.sort_values('selection_score').iloc[0]).to_dict()
        rank=int(chosen['rank']);alpha=float(chosen['alpha']);view,landmark,w,phi=basis(x,y,rank,gamma,seed);model=fit_basis(view,landmark,w,phi,y,gamma,alpha)
    p=GraphConditionPredictor(exact.embedding,model,condition_scale(y),metadata=dict(model='nystrom landmark reverse',rank=rank,alpha=alpha,gamma=gamma,selection_threshold=threshold,selected=chosen,meets_predeclared_threshold=bool(len(eligible))))
    p.save(out/'model.pkl');print('LANDMARK MODEL FROZEN',rank,alpha,chosen['selection_score'],flush=True)
    summary=[];param=[];latencies={}
    with threadpool_limits(limits=1):
        levels=[np.unique(y[:,i]) for i in range(y.shape[1])]
        for split in ('seen','heldout','fresh'):
            if not (data/f'{split}.npz').exists():continue
            sx,sy,_,_=get(data,reverse,split)
            for name,m in [('landmark',p),('exact',exact)]:
                pred=m.predict_embeddings(sx);r,pr=metrics(sy,pred,p.condition_scale,levels);summary.append(dict(split=split,model=name,**r));param.extend(dict(split=split,model=name,**a) for a in pr)
        for batch in (1,8,32,96):
            z=sx[:batch];latencies[str(batch)]={}
            for name,m in [('landmark',p),('exact',exact)]:
                m.predict_embeddings(z);t=time.perf_counter()
                for _ in range(10):m.predict_embeddings(z)
                latencies[str(batch)][name]=(time.perf_counter()-t)*100
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(param).to_csv(out/'per_parameter.csv',index=False)
    report=dict(chosen=chosen,threshold=threshold,meets_predeclared_threshold=bool(len(eligible)),rank=rank,gamma=gamma,latencies_ms=latencies,elapsed_seconds=time.perf_counter()-start)
    (out/'metadata.json').write_text(json.dumps(report,indent=2)+'\n');print(pd.DataFrame(summary).to_string(index=False),flush=True);print('COMPLETE',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/factorial_reverse'));p.add_argument('--reverse',type=Path,default=Path('.artifacts/artificial_joint_set/reverse_condition_factorial'));p.add_argument('--out',type=Path,default=Path('.artifacts/artificial_joint_set/reverse_condition_factorial/landmark'));p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=914);a=p.parse_args();run(a.data,a.reverse,a.out,a.workers,a.seed)
