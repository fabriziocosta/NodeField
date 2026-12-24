"""Actual artificial cycle/path/star node data for parallel joint-set learning."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.sparse import vstack
from nsppk import NodeNSPPK
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import conditions,training_graph
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialGrammar
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import realized_parameters,PARAMETERS


def encode_graphs(representation,graphs):
    k=representation['kernel'];svd=representation['svd'];scaler=representation['scaler']
    return [scaler.transform(svd.transform(r)).astype(np.float32) for r in k.transform(list(graphs))]


def encode_chunk(graphs,kernel):return kernel.transform(graphs)


def pack(graphs,rows,rep,capacity):
    n=len(graphs);d=32;q=np.zeros((n,4),np.float32);x=np.zeros((n,capacity,d),np.float32)
    ns=np.zeros(n,np.int64);es=ns.copy();labels=np.zeros((n,capacity),np.int64);adj=np.zeros((n,capacity,capacity),np.int8);edge_types=adj.copy();counts=np.zeros((n,3),np.float32);slots=labels.copy();mask=np.zeros((n,capacity),bool)
    from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition
    for i,(g,r) in enumerate(zip(graphs,rows)):
        c=ArtificialCondition.from_vector(g.graph['training_condition']);q[i]=c.vector[:4];k=c.node_count
        ns[i]=k;es[i]=c.edge_count;counts[i]=c.component_counts;slots[i,:k]=np.repeat(np.arange(3),c.component_counts);mask[i,:k]=1
        x[i,:k]=rep['scaler'].transform(rep['svd'].transform(r));labels[i,:k]=[g.nodes[v]['label'] for v in g]
        for u,v,a in g.edges(data=True):adj[i,u,v]=adj[i,v,u]=1;edge_types[i,u,v]=edge_types[i,v,u]=1+int(a['label'])
        assert (adj[i]>0).sum()==2*c.edge_count
    return dict(q=q,x=x,n=ns,e=es,labels=labels,adj=adj,edge_types=edge_types,counts=counts,slots=slots,mask=mask)


def build(out,protocol='wide',train_per_class=64,dev_per_class=8,test_per_class=8,seed=211,workers=4):
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    classes,held=conditions(protocol);tr=[c for c in classes if c not in held];te=[c for c in classes if c in held];capacity=max(c.node_count for c in classes)
    rng=np.random.default_rng(seed)
    # First 12 samples per training class coincide with original protocol's label distribution,
    # and remain a nested subset of expanded data. Separate random draws for dev and seen.
    base=[training_graph(c,rng) for c in tr for _ in range(min(12,train_per_class))]
    extra=[training_graph(c,rng) for c in tr for _ in range(max(0,train_per_class-12))]
    splits={'training':base+extra,'dev':[training_graph(c,rng) for c in tr for _ in range(dev_per_class)],
            'heldout':[training_graph(c,rng) for c in te for _ in range(test_per_class)],
            'seen':[training_graph(c,rng) for c in tr for _ in range(test_per_class)]}
    # Validate every constructed graph independently by exact grammar and measured parameters.
    for c in classes:
        g=next(g for s in splits.values() for g in s if g.graph['training_condition']==c.vector)
        assert ArtificialGrammar(c)(g)==0
        realized=realized_parameters(g);assert all(realized[k]==v for k,v in zip(PARAMETERS,c.vector[:4]))
    kernel=NodeNSPPK(radius=1,distance=2,connector=0,nbits=10,dense=False,parallel=False).fit(base[:1])
    encoded={}
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for name,graphs in splits.items():
            parts=Parallel(n_jobs=workers,batch_size=1)(delayed(encode_chunk)(graphs[i:i+64],kernel) for i in range(0,len(graphs),64))
            encoded[name]=[r for p in parts for r in p];print(name,len(graphs),'encoded',round(time.perf_counter()-start,2),flush=True)
    signature=hashlib.sha256(str([g.graph['training_condition'] for g in splits['training']]).encode()).hexdigest()
    def write_rep(dest,fit_graphs,fit_rows,indices=None):
        dest.mkdir(parents=True,exist_ok=True)
        svd=TruncatedSVD(n_components=32,n_iter=2,n_oversamples=5,random_state=0).fit(vstack(fit_rows))
        raw=np.vstack([svd.transform(r) for r in fit_rows]+[np.zeros((1,32))]);scaler=MinMaxScaler().fit(raw)
        rep=dict(kernel=kernel,svd=svd,scaler=scaler,capacity=capacity,signature=signature)
        with (dest/'representation.pkl').open('wb') as f:cloudpickle.dump(rep,f)
        for name,graphs in splits.items():
            rows=encoded[name];gg=graphs
            if name=='training':gg=fit_graphs;rows=fit_rows
            np.savez(dest/f'{name}.npz',**pack(gg,rows,rep,capacity))
        md=dict(protocol=protocol,seed=seed,capacity=capacity,node_dim=32,train_per_class=len(fit_rows)//len(tr),train_count=len(fit_rows),train_classes=[list(c.vector[:4]) for c in tr],heldout_classes=[list(c.vector[:4]) for c in te],condition='raw structural parameter vector; n/e/motif counts derived analytically',node_kernel=dict(radius=1,distance=2,connector=0,nbits=10),scaling='training-only TruncatedSVD32 and MinMax incl padding zero',signature=signature,splits={k:len(v) for k,v in splits.items()})
        md['splits']['training']=len(fit_rows);(dest/'metadata.json').write_text(json.dumps(md,indent=2)+'\n');print('READY',dest,len(fit_rows),flush=True)
    write_rep(out,splits['training'],encoded['training'])
    if extra:write_rep(out/'original_12_per_class',base,encoded['training'][:len(base)])
    print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('.artifacts/artificial_joint_set/wide'));p.add_argument('--protocol',default='wide');p.add_argument('--train-per-class',type=int,default=64);p.add_argument('--dev-per-class',type=int,default=8);p.add_argument('--test-per-class',type=int,default=8);p.add_argument('--seed',type=int,default=211);p.add_argument('--workers',type=int,default=4);a=p.parse_args();build(a.out,a.protocol,a.train_per_class,a.dev_per_class,a.test_per_class,a.seed,a.workers)
