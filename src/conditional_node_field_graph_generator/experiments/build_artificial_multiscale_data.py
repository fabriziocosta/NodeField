"""Extend the exact same artificial data split with train-only root NSPPK rows."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import vstack
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed
from conditional_node_field_graph_generator.experiments.multiscale_node_representation import MultiscaleNodeRepresentation,discrete_string_graph,fast_root_rows

def block(labels,edge_types,ns):
    gs=[discrete_string_graph(graph_from_typed(a[:n,:n],l[:n])) for a,l,n in zip(edge_types,labels,ns)]
    return fast_root_rows(gs,pair_batch=True)

def build(data,out,workers=3,root_dim=64):
    data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    local=load_trusted_artifact(open(data/'representation.pkl','rb'));root_svd=None;root_scaler=None
    for split in ('training','dev','seen','classdev','heldout','fresh'):
        d=dict(np.load(data/f'{split}.npz'));n=len(d['n'])
        with parallel_config(backend='loky',inner_max_num_threads=1):
            blocks=Parallel(n_jobs=workers,batch_size=1)(delayed(block)(d['labels'][i:i+64],d['edge_types'][i:i+64],d['n'][i:i+64]) for i in range(0,n,64))
        rows=[r for b in blocks for r in b];raw=vstack(rows,format='csr')
        if split=='training':
            root_svd=TruncatedSVD(n_components=root_dim,n_iter=2,n_oversamples=8,random_state=44).fit(raw)
            root=root_svd.transform(raw);root_scaler=MinMaxScaler().fit(np.vstack([root,np.zeros((1,root_dim))]))
            cloudpickle.dump(MultiscaleNodeRepresentation(local,root_svd,root_scaler),(out/'representation.pkl').open('wb'))
        else:root=root_svd.transform(raw)
        root=root_scaler.transform(root).astype(np.float32)
        xx=np.zeros((*d['x'].shape[:2],d['x'].shape[-1]+root_dim),np.float32);xx[...,:d['x'].shape[-1]]=d['x']
        xx[d['mask'],d['x'].shape[-1]:]=root
        d['x']=xx;np.savez(out/f'{split}.npz',**d);print(split,n,'rows',len(root),'seconds',round(time.perf_counter()-start,1),flush=True)
    meta=json.loads((data/'metadata.json').read_text());meta.update(node_dim=32+root_dim,representation='local NodeNSPPK32 plus unweighted root NSPPK64, entirely train-fitted',root_dim=root_dim)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('COMPLETE',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--root-dim',type=int,default=64);a=p.parse_args();build(a.data,a.out,a.workers,a.root_dim)
