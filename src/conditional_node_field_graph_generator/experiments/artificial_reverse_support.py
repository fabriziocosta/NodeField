"""Learn generic contrastive graph/condition support from provenance alone.

This is separate from the reverse regressor. Train positive genuine graph-q
pairs, hard same-N/E mismatched condition negatives and lower-weight generic
edited-graph negatives. No grammar checker supervises this score. Edits can
accidentally remain valid; their label is weak *source provenance*, not an
assertion of grammar failure. No corrupted graph receives a false reverse
condition regression label.
"""
from __future__ import annotations
import argparse,json,time,collections
from pathlib import Path
import numpy as np
from scipy.sparse import vstack,csr_matrix,load_npz
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.nsppk_graph_embedding import ReverseCompatibilitySupport,load_predictor
from conditional_node_field_graph_generator.experiments.artificial_reverse_condition import DescriptorView,create_model,encode_split,DATA,OUT
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import graph_from_arrays


def edit_graph(labels,adj,types,rng,kind):
    l=labels.copy();a=adj.copy();t=types.copy();n=len(l)
    if kind=='relocate':
        for _ in range(48):
            edge=np.argwhere(np.triu(a,1)>0);missing=np.argwhere(np.triu(a==0,1));
            if not len(edge) or not len(missing):break
            u,v=edge[rng.integers(len(edge))];w,z=missing[rng.integers(len(missing))]
            b=a.copy();b[u,v]=b[v,u]=0;b[w,z]=b[z,w]=1
            if connected_components(b,directed=False,return_labels=False)==1:
                t[w,z]=t[z,w]=t[u,v];t[u,v]=t[v,u]=0;a=b;break
    elif kind=='swap':
        edge=np.argwhere(np.triu(a,1)>0)
        for _ in range(48):
            i,j=rng.choice(len(edge),2,replace=False);u,v=edge[i];w,z=edge[j]
            if len({u,v,w,z})<4 or a[u,w] or a[v,z]:continue
            b=a.copy();b[u,v]=b[v,u]=b[w,z]=b[z,w]=0;b[u,w]=b[w,u]=b[v,z]=b[z,v]=1
            if connected_components(b,directed=False,return_labels=False)==1:
                t[u,w]=t[w,u]=t[u,v];t[v,z]=t[z,v]=t[w,z];t[u,v]=t[v,u]=t[w,z]=t[z,w]=0;a=b;break
    elif kind=='label_swap':
        for _ in range(12):
            i,j=rng.choice(n,2,replace=False)
            if l[i]!=l[j]:l[i],l[j]=l[j],l[i];break
    elif kind=='edge_label':
        edge=np.argwhere(np.triu(a,1)>0);u,v=edge[rng.integers(len(edge))];vals=np.unique(types[types>0]);alts=vals[vals!=t[u,v]]
        if len(alts):t[u,v]=t[v,u]=rng.choice(alts)
    else:raise ValueError(kind)
    return l,a,t


def edit_block(data_path,indices,encoder,edits,seed):
    d=np.load(data_path);ns=d['n'];labels=d['labels'];adj=d['adj'];types=d['edge_types'];graphs=[];ids=[];kinds=[]
    for i in indices:
        n=int(ns[i]);l=labels[i,:n];a=adj[i,:n,:n];t=types[i,:n,:n];rng=np.random.default_rng(seed+int(i))
        for j in range(edits):
            kind=('relocate','swap','label_swap','edge_label')[(int(i)+j)%4]
            ll,aa,tt=edit_graph(l,a,t,rng,kind)
            if np.array_equal(l,ll) and np.array_equal(a,aa) and np.array_equal(t,tt):continue
            graphs.append(graph_from_arrays(ll,aa,tt));ids.append(i);kinds.append(kind)
    if not graphs:return csr_matrix((0,2048)),np.asarray(ids,int),np.asarray(kinds,str)
    return encoder.transform(graphs),np.asarray(ids,int),np.asarray(kinds,str)


def corruptions(path,indices,encoder,edits,workers,seed):
    with parallel_config(backend='loky',inner_max_num_threads=1):
        parts=Parallel(n_jobs=workers,batch_size=1)(delayed(edit_block)(path,indices[i:i+64],encoder,edits,seed) for i in range(0,len(indices),64))
    return vstack([p[0] for p in parts],format='csr'),np.concatenate([p[1] for p in parts]),np.concatenate([p[2] for p in parts])


class SupportFeatures:
    """Generic descriptor, q and cross-fitted reverse prediction residuals."""
    def __init__(self,reverse,view,svd,qmean,qscale):self.reverse=reverse;self.view=view;self.svd=svd;self.qmean=np.asarray(qmean);self.qscale=np.asarray(qscale)
    def transform(self,x,q,prediction=None):
        x=csr_matrix(x,dtype=np.float32);q=np.asarray(q,np.float32)
        if q.ndim==1:q=np.broadcast_to(q,(x.shape[0],len(q)))
        if q.shape!=(x.shape[0],len(self.qmean)):raise ValueError('Support condition shape mismatch')
        zraw=self.view.transform(x);z=self.svd.transform(zraw)
        p=np.asarray(self.reverse.predict(x) if prediction is None else prediction,float)
        qs=(q-self.qmean)/self.qscale;ps=(p-self.qmean)/self.qscale;res=ps-qs
        original_norm2=np.asarray(zraw.multiply(zraw).sum(1)).ravel();residual=np.maximum(original_norm2-(z*z).sum(1),0.)/np.maximum(original_norm2,1e-9)
        # Generic interactions let the classifier learn compatibility between
        # condition coordinates and descriptor components.
        interact=(z[:,:32,None]*qs[:,None,:]).reshape(len(z),-1)
        return np.c_[z,qs,ps,res,np.abs(res),res*res,residual,interact].astype(np.float32)


def choose_sources(q,limit_per_class,seed):
    rng=np.random.default_rng(seed);classes,inv=np.unique(q,axis=0,return_inverse=True);out=[]
    for i in range(len(classes)):
        ix=np.flatnonzero(inv==i);out.extend(rng.choice(ix,min(len(ix),limit_per_class),replace=False))
    return np.asarray(out,int)


def same_ne_choices(q,n,e,classes=None):
    if classes is None:
        qs,first=np.unique(q,axis=0,return_index=True);classes=list(zip(qs,n[first],e[first]))
    groups=collections.defaultdict(list)
    for c,nn,ee in classes:groups[(int(nn),int(ee))].append(np.asarray(c,np.float32))
    return groups


def pair_examples(x,q,n,e,idx,edited,edited_ids,edited_kind,seed,choices):
    rng=np.random.default_rng(seed);baseids=idx.tolist();matrix_indices=idx.tolist();query=[q[i].copy() for i in idx];labels=[1]*len(idx);weight=[1.]*len(idx);kind=['genuine']*len(idx)
    # Same-N/E mismatches are legitimate contrastive negatives: one authentic
    # graph has its known source condition, not every class of the same size.
    for i in idx:
        alternatives=[z for z in choices[(int(n[i]),int(e[i]))] if not np.array_equal(q[i],z)]
        if not alternatives:continue
        for j in rng.choice(len(alternatives),min(2,len(alternatives)),replace=False):
            baseids.append(int(i));matrix_indices.append(int(i));query.append(alternatives[j]);labels.append(0);weight.append(.8);kind.append('same_ne_mismatch')
    bx=x[matrix_indices];extras=[]
    for j,i in enumerate(edited_ids):
        # Skip descriptor-preserving edits, avoiding contradictory pair labels.
        if (edited[j]-x[i]).nnz==0:continue
        extras.append(j);baseids.append(int(i));query.append(q[i]);labels.append(0);weight.append(.35);kind.append(str(edited_kind[j]))
    if extras:bx=vstack([bx,edited[extras]],format='csr')
    return bx,np.asarray(query,np.float32),np.asarray(labels,np.int8),np.asarray(weight,np.float32),np.asarray(baseids,int),np.asarray(kind)


def fold_predictions(x,q,bx,baseids,workers,seed):
    classes,inv=np.unique(q,axis=0,return_inverse=True);rng=np.random.default_rng(seed);fold=np.empty(len(classes),int);fold[rng.permutation(len(classes))]=np.arange(len(classes))%4
    pred=np.zeros((len(baseids),q.shape[1]),np.float32);spec=dict(kind='ridge',view='relative_log',alpha=.3)
    with threadpool_limits(limits=workers):
        for k in range(4):
            tr=fold[inv]!=k;te=fold[inv[baseids]]==k
            model=create_model(spec,x,workers);model.fit(x[tr],q[tr]);pred[te]=model.predict(bx[te])
        final=create_model(spec,x,workers);final.fit(x,q)
    return pred,final


def evaluate_support(support,bx,qq,y,w,kind,baseids):
    p=support.predict_support(condition=qq,embeddings=bx)
    report=dict(rows=len(y),auc_all=float(roc_auc_score(y,p)),ap_all=float(average_precision_score(y,p)),positive_mean=float(p[y==1].mean()))
    for k in np.unique(kind):report[str(k)]={'rows':int((kind==k).sum()),'mean_support':float(p[kind==k].mean())}
    for k in ('same_ne_mismatch','relocate','swap','label_swap','edge_label'):
        select=(kind=='genuine')|(kind==k)
        if len(np.unique(y[select]))>1:report[k]['auc_vs_authentic']=float(roc_auc_score(y[select],p[select]))
    pairs=[]
    for i in np.unique(baseids):
        ix=np.flatnonzero(baseids==i);pos=ix[kind[ix]=='genuine'];neg=ix[kind[ix]=='same_ne_mismatch']
        if len(pos)==1:pairs.extend([float(p[pos[0]]>p[j])+.5*float(p[pos[0]]==p[j]) for j in neg])
    report['same_ne_pairwise_order']={'pairs':len(pairs),'accuracy':float(np.mean(pairs)) if pairs else None}
    return report


def train(data,out,reverse_out,workers=4,per_class=16,edits=2,seed=1121):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True);reverse_out=Path(reverse_out);start=time.perf_counter()
    predictor=load_predictor(reverse_out/'model.pkl');enc=predictor.embedding
    x,q,n,e=encode_split(data,'training',enc,reverse_out,workers);idx=choose_sources(q,per_class,seed)
    edited,eids,kinds=corruptions(data/'training.npz',idx,enc,edits,workers,seed)
    bx,qq,y,w,baseids,kind=pair_examples(x,q,n,e,idx,edited,eids,kinds,seed,same_ne_choices(q,n,e))
    print('support rows',len(y),'genuine',int(y.sum()),'edits',len(eids),'elapsed',round(time.perf_counter()-start,1),flush=True)
    pred,reverse=fold_predictions(x,q,bx,baseids,workers,seed)
    view=DescriptorView('relative_log');svd=TruncatedSVD(n_components=96,n_iter=2,n_oversamples=5,random_state=0).fit(view.transform(x))
    f=SupportFeatures(reverse,view,svd,q.mean(0),np.maximum(np.ptp(q,axis=0),1.));features=f.transform(bx,qq,prediction=pred)
    with threadpool_limits(limits=workers):model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=31,min_samples_leaf=15,l2_regularization=.1,learning_rate=.1,random_state=seed).fit(features,y,sample_weight=w)
    support=ReverseCompatibilitySupport(enc,f,model,metadata=dict(train_classes=len(np.unique(q,axis=0)),labels='authentic pair vs same-N/E mismatch and weak generic edited provenance',no_checker_training=True))
    tmp=out/'support.pkl.tmp'
    with tmp.open('wb') as h:cloudpickle.dump(support,h)
    tmp.replace(out/'support.pkl');print('SUPPORT FROZEN',out/'support.pkl',round(time.perf_counter()-start,1),flush=True)
    # Evaluate after fit; all pair choices and negatives remain provenance-only.
    classes=[];splits=[k for k in ('training','dev','classdev','seen','heldout','fresh') if (data/f'{k}.npz').exists()]
    for k in splits:
        d=np.load(data/f'{k}.npz');c,i=np.unique(d['q'],axis=0,return_index=True);classes.extend(zip(c,d['n'][i],d['e'][i]))
    classes=list({tuple(c):(c,n,e) for c,n,e in classes}.values())
    result={}
    for split in [k for k in splits if k!='training']:
        x0,q0,n0,e0=encode_split(data,split,enc,reverse_out,workers);i=choose_sources(q0,min(per_class,4),seed+991)
        ed,eid,kk=corruptions(data/f'{split}.npz',i,enc,edits,workers,seed+991)
        xq,qc,yc,wc,ids,kc=pair_examples(x0,q0,n0,e0,i,ed,eid,kk,seed+991,same_ne_choices(q0,n0,e0,classes))
        result[split]=evaluate_support(support,xq,qc,yc,wc,kc,ids);print(split,result[split]['auc_all'],flush=True)
    summary=dict(train_rows=len(y),genuine_train=int(y.sum()),classes=len(np.unique(q,axis=0)),per_class=per_class,train_weight_edited=.35,train_weight_mismatch=.8,fit_seconds=time.perf_counter()-start,report=result)
    (out/'support-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('COMPLETE',summary['fit_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--reverse',type=Path,default=OUT);p.add_argument('--workers',type=int,default=4);p.add_argument('--per-class',type=int,default=16);p.add_argument('--edits',type=int,default=2);p.add_argument('--seed',type=int,default=1121);a=p.parse_args();train(a.data,a.out,a.reverse,a.workers,a.per_class,a.edits,a.seed)
