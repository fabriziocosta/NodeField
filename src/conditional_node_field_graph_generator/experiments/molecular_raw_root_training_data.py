"""Sparse raw rooted NSPPK supervision, with exact query sum checks."""
from __future__ import annotations
import argparse,time,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import vstack,csr_matrix,save_npz
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,parse_case,typed_graph

def encode(root,smiles,capacity):
    cases=[parse_case(s) for s in smiles]
    rows=root.transform([typed_graph(c.atoms,c.adjacency) for c in cases])
    q=np.stack([np.asarray(x.sum(0)).ravel() for x in rows]).astype(np.float32)
    padded=[vstack([x,csr_matrix((capacity-x.shape[0],x.shape[1]))]).astype(np.float32) for x in rows]
    return vstack(padded).tocsr(),q

def run(source,cohort,training,out,workers):
    source,training,out=map(Path,(source,training,out));out.mkdir(parents=True,exist_ok=True)
    d=np.load(training/'training.npz');size=int(d['train_size']);capacity=d['x'].shape[1]
    smiles=read_json_gz(cohort)['train'][:size]
    sig=hashlib.sha256('\n'.join(smiles).encode()).hexdigest();assert sig==str(d['signature'])
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    root=ev.raw.node_kernel.root_kernel;actual=d['q'];parts=[];now=time.perf_counter();offset=0
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,return_as='generator',batch_size=1)(delayed(encode)(root,smiles[i:i+64],capacity) for i in range(0,size,64))
        for k,(p,q) in enumerate(stream,1):
            if not np.array_equal(actual[offset:offset+len(q)],q):raise ValueError('Raw root sum does not match the original conditioning')
            parts.append(p);offset+=len(q)
            if k%16==0 or offset==size:print(f'Raw roots {offset}/{size} in {time.perf_counter()-now:.1f}s',flush=True)
    root=vstack(parts).tocsr();assert root.shape==(size*capacity,actual.shape[1])
    save_npz(out/'raw-roots.npz',root,compressed=True);(out/'training-signature.txt').write_text(sig+'\n')
    print(f'COMPLETE raw root matrix {root.shape}: {root.nnz:,} values, exact raw graph sums verified',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','cohort','training','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=6);a=p.parse_args();run(a.source,a.cohort,a.training,a.out,a.workers)
