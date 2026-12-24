"""Learn molecular compatibility from structural mismatch, not raw NSPPK L2.

Only train molecules provide targets. The supervised label compares generic
structural profiles of candidate and reference graphs; reference profiles are
unavailable at inference, so learn the conditional relationship from q.
"""
from __future__ import annotations
import argparse,collections,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,MAX_VALENCE
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule,read_json_gz
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset
from conditional_node_field_graph_generator.experiments.learned_condition_critic import fit_critic

ROOT=Path('.artifacts/molecular_size_scaling')
SOURCE=Path('.artifacts/molecular_nsppk_additive_fresh_16k')


def hist(v,k):
    a=np.bincount(np.minimum(np.asarray(v,int),k-1),minlength=k).astype(np.float32);return a/max(float(a.sum()),1.)


def profile(atoms,adj):
    """Generic graph structural profile: typed inventory and topology."""
    l=np.asarray(atoms,int);t=np.asarray(adj);a=t>0;n=len(l);ii,jj=np.where(np.triu(a,1));e=len(ii)
    # Atom/bond inventory, graph degree, weighted valence and element-pair bonds.
    p1=hist(l,9);p2=hist(t[ii,jj]-1,3);p3=hist(a.sum(1),8);p4=hist(t.sum(1),9)
    p5=hist(np.minimum(l[ii],l[jj])*9+np.maximum(l[ii],l[jj]),81)
    # Global and typed-local topology: exact unweighted shortest path lengths
    # and degree profiles. No NSPPK feature-distance enters this label.
    dist=shortest_path(a,directed=False,unweighted=True);u,v=np.triu_indices(n,1)
    d=np.where(np.isfinite(dist[u,v]),dist[u,v],12).astype(int)
    p6=hist(d,13)
    p7=hist(l*8+np.minimum(a.sum(1),7),72)
    # Induced short closed-walk counts, cycle-rank density and branching.
    af=a.astype(np.float32);a2=af@af;tri=float(np.sum(a2*af)/6);four=float((np.sum(a2*a2)-2*e-4*np.sum(a.sum(1)*(a.sum(1)-1)//2))/8)
    p8=np.array([np.log1p(max(tri,0))/max(np.log1p(n),1),np.log1p(max(four,0))/max(np.log1p(n),1),max(e-n+1,0)/max(n,1),np.mean(a.sum(1)>=3)],np.float32)
    return tuple([p1,p2,p3,p4,p5,p6,p7,p8])


def structure_error(a,b):
    # Average TV of normalized distributions + bounded topology discrepancy.
    parts=[.5*np.abs(x-y).sum() for x,y in zip(a[:-1],b[:-1])];parts.append(np.abs(a[-1]-b[-1]).mean())
    return float(np.mean(parts))


class MolecularFeatures:
    def __init__(self,kernel,components):self.kernel=kernel;self.components=np.asarray(components,np.float32)
    def sketch(self,q,r,p):
        q=np.asarray(q,np.float32);r=np.asarray(r,np.float32);n=max(float(q[0]),1.)
        a=np.log1p(q/n);b=np.log1p(r/n);qa=self.components@a;ra=self.components@b
        # Retain direction, sign and coordinate distribution of differences
        # rather than one exact L2/cosine scalar. Fixed grouped residual bins.
        signed=(b-a).reshape(32,64).mean(1);absdiff=np.abs(b-a).reshape(32,64).mean(1)
        return np.concatenate([qa,ra,ra-qa,np.abs(ra-qa),signed,absdiff,np.array([q[0],q[1]],np.float32),*p]).astype(np.float32)
    def transform(self,atoms,adjacencies,q,actual_q=None):
        a=np.asarray(adjacencies);l=np.asarray(atoms);qq=np.asarray(q)
        if a.ndim==2:a=a[None]
        if l.ndim==1:l=np.broadcast_to(l,(len(a),len(l)))
        if qq.ndim==1:qq=np.broadcast_to(qq,(len(a),len(qq)))
        if actual_q is None:
            rr=fast_graph_transform([typed_graph(ll,b) for ll,b in zip(l,a)],self.kernel,pair_batch=True).toarray()
        else:
            rr=actual_q.toarray() if hasattr(actual_q,'toarray') else np.asarray(actual_q)
            if rr.ndim==1:rr=rr[None]
        if a.ndim!=3 or a.shape[1]!=a.shape[2] or l.shape!=a.shape[:2] or qq.shape!=(len(a),2048) or rr.shape!=(len(a),2048):
            raise ValueError("Critic requires aligned fixed-size candidate graph batch and raw descriptors")
        return np.stack([self.sketch(v,r,profile(ll,b)) for ll,b,v,r in zip(l,a,qq,rr)])


def load_critic(path):
    with open(path,'rb') as f:return load_trusted_artifact(f)


def local_edit(l,a,rng,tries=48):
    n=len(l)
    for _ in range(tries):
        edge=np.argwhere(np.triu(a,1)>0);empty=np.argwhere(np.triu(a==0,1))
        b=a.copy();u,v=edge[rng.integers(len(edge))]
        if rng.random()<.75 and len(empty):
            w,z=empty[rng.integers(len(empty))];b[w,z]=b[z,w]=a[u,v];b[u,v]=b[v,u]=0
        else:b[u,v]=b[v,u]=int(rng.integers(1,4))
        if np.array_equal(a,b) or np.any(b.sum(1)>MAX_VALENCE[l]):continue
        if molecule(l,b) is not None:return b
    return None


def packed_case(ds,i):
    _,l,edges=ds.graph(int(i));l=np.asarray(l,int);a=np.zeros((len(l),len(l)),np.int8);u,v,t=edges.T;a[u,v]=a[v,u]=t
    return l,a


def raw_sq(q,r):return float(np.sum((q-r)**2)/max(np.sum(q*q),1e-12))


def collect_block(path,indices,partners,adapter,seed,edits):
    ds=PackedMolecularDataset(path);xs=[];ys=[];distance=[];kind=[];ids=[]
    for i,j in zip(indices,partners):
        i=int(i);rng=np.random.default_rng(seed+i);l,a=packed_case(ds,i);q=np.asarray(ds.q[i]);p=profile(l,a)
        def add(ll,b,r,k):
            pp=profile(ll,b);xs.append(adapter.sketch(q,r,pp));ys.append(structure_error(p,pp));distance.append(raw_sq(q,r));kind.append(k);ids.append(i)
        add(l,a,q,'true')
        if j>=0:
            ll,b=packed_case(ds,j);r=np.asarray(ds.q[j]);add(ll,b,r,'same_ne_mismatch')
        b=a
        for k in range(edits):
            new=local_edit(l,b,rng)
            if new is None:break
            b=new;r=fast_graph_transform([typed_graph(l,b)],adapter.kernel).toarray()[0].astype(np.float32);add(l,b,r,'valid_edit')
    return np.stack(xs),np.asarray(ys,np.float32),np.asarray(distance,np.float32),np.asarray(kind),np.asarray(ids)


def choose_partners(ds,indices,components,seed):
    """Nearest same-N/E hard negatives from within respective split only."""
    rng=np.random.default_rng(seed);qs=np.asarray(ds.q[indices]);v=np.log1p(qs/qs[:,:1])@components.T;v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
    partners=np.full(len(indices),-1,int);groups=collections.defaultdict(list)
    for i,q in enumerate(qs):groups[(int(q[0]),int(q[1]))].append(i)
    for group in groups.values():
        if len(group)<2:continue
        g=np.asarray(group);sim=v[g]@v[g].T;np.fill_diagonal(sim,-np.inf)
        rank=np.argsort(-sim,axis=1)
        for row,i in enumerate(g):partners[i]=indices[g[rank[row,rng.integers(min(4,len(g)-1))]]]
    return partners


def collect(ds,idx,adapter,seed,edits,workers):
    partners=choose_partners(ds,idx,adapter.components,seed)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,batch_size=1,return_as='generator')(delayed(collect_block)(ds.path,idx[i:i+96],partners[i:i+96],adapter,seed,edits) for i in range(0,len(idx),96))
        parts=[];t=time.perf_counter()
        for i,p in enumerate(stream,1):
            parts.append(p)
            if i%8==0:print('blocks',i,'elapsed',round(time.perf_counter()-t,1),flush=True)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(5))


def diagnostics(model,data):
    x,y,d,k,ids=data;p=np.maximum(model.predict(x),0.)
    # Comparable exact-distance pairs only: compare candidates for the same q
    # with <=.03 squared relative NSPPK L2 difference but distinct real structure.
    scores=[];raw_scores=[]
    for i in np.unique(ids):
        ix=np.flatnonzero(ids==i)
        for u in range(len(ix)):
            for v in range(u+1,len(ix)):
                a,b=ix[u],ix[v]
                if abs(float(d[a]-d[b]))<=.03 and abs(float(y[a]-y[b]))>.015:
                    scores.append(np.sign(p[a]-p[b])==np.sign(y[a]-y[b]));raw_scores.append(np.sign(d[a]-d[b])==np.sign(y[a]-y[b]))
    return dict(rows=len(y),structure_mae=float(mean_absolute_error(y,p)),structure_spearman=float(spearmanr(y,p).statistic),raw_distance_spearman=float(spearmanr(y,d).statistic),prediction_raw_spearman=float(spearmanr(p,d).statistic),comparable_exact_distance_pairs=len(scores),critic_pair_accuracy=float(np.mean(scores)) if scores else None,direct_pair_accuracy=float(np.mean(raw_scores)) if raw_scores else None,mean_pred=float(p.mean()),mean_raw_sq=float(d.mean()),counts={str(a):int(b) for a,b in zip(*np.unique(k,return_counts=True))})


def train(out,packed=ROOT/'packed_100k_data',workers=4,train_molecules=4000,dev_molecules=800,seed=914):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();ds=PackedMolecularDataset(packed)
    with (SOURCE/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    adapter=MolecularFeatures(ev.raw.graph_kernel,ev.raw.node_kernel.root_svd.components_)
    # Only appended training pool, excludes inherited old-heldout conflicts.
    rng=np.random.default_rng(seed);idx=rng.choice(np.arange(16084,len(ds)),train_molecules+dev_molecules,replace=False)
    from conditional_node_field_graph_generator.experiments.molecular_size_cohort import case_group
    manifest=read_json_gz(ROOT/'packed_100k_cohort.json.gz');heldout=[]
    for name in ('cohort.json.gz','confirmation_cohort.json.gz','throughput_100_cohort.json.gz'):
        heldout.extend(read_json_gz(ROOT/name)['targets'])
    forbidden={case_group(s)[2] for s in set(heldout)}
    kept=[int(i) for i in idx if case_group(manifest['train'][int(i)])[2] not in forbidden]
    if len(kept)<len(idx):
        seen=set(map(int,idx))
        for i in rng.permutation(np.arange(16084,len(ds))):
            if int(i) in seen or case_group(manifest['train'][int(i)])[2] in forbidden:continue
            kept.append(int(i))
            if len(kept)==len(idx):break
    idx=np.array(kept);assert len(idx)==train_molecules+dev_molecules
    train_idx=idx[:train_molecules];dev_idx=idx[train_molecules:];np.savez(out/'source_indices.npz',train=train_idx,dev=dev_idx)
    (out/'scaffold-validation.json').write_text(json.dumps(dict(heldout_targets=len(set(heldout)),heldout_scaffolds=len(forbidden),train_dev_molecules=len(idx),scaffold_conflicts=0,first_index=16084),indent=2)+'\n')
    tr=collect(ds,train_idx,adapter,seed,2,workers);print('train rows',len(tr[1]),'elapsed',round(time.perf_counter()-start,1),flush=True)
    dv=collect(ds,dev_idx,adapter,seed+100000,2,workers);print('dev rows',len(dv[1]),flush=True)
    critic=fit_critic(adapter,tr[0],tr[1],workers=workers,seed=seed)
    with (out/'critic.pkl.tmp').open('wb') as f:cloudpickle.dump(critic,f)
    (out/'critic.pkl.tmp').replace(out/'critic.pkl')
    with threadpool_limits(limits=1):report=dict(train=diagnostics(critic.model,tr),dev=diagnostics(critic.model,dv))
    scale=report['dev']['mean_raw_sq']/max(report['dev']['mean_pred'],1e-8);report.update(nll_to_squared_l2_scale=scale,score_to_squared_l2_scale=scale,target='Mean TV of typed graph structural profiles plus topology-stat discrepancy; not raw NSPPK distance',fit_molecules=train_molecules,dev_molecules=dev_molecules,features=tr[0].shape[1],seconds=time.perf_counter()-start)
    (out/'critic-summary.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'train_features.npz',x=tr[0],y=tr[1],distance=tr[2],kind=tr[3],ids=tr[4]);np.savez_compressed(out/'dev_features.npz',x=dv[0],y=dv[1],distance=dv[2],kind=dv[3],ids=dv[4]);print('COMPLETE',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'molecular_critic');p.add_argument('--workers',type=int,default=4);p.add_argument('--train-molecules',type=int,default=4000);p.add_argument('--dev-molecules',type=int,default=800);p.add_argument('--seed',type=int,default=914);a=p.parse_args();train(a.out,workers=a.workers,train_molecules=a.train_molecules,dev_molecules=a.dev_molecules,seed=a.seed)
