"""Disk-backed packed molecular training data with exact ragged graph storage.

Instead of retaining M padded Nmax-by-Nmax adjacency matrices, store each
node-vector row once and a sparse list of typed edges. Only the active batch
is expanded into the dense tensors expected by the current exact trainer.
Raw graph conditions remain memory-mapped rows. A manifest is written last,
so an interrupted preparation is not silently treated as a complete dataset.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz

MANIFEST='packed-manifest.json'


class PackedTrainingWriter:
    def __init__(self,out,size,capacity,node_dim,q_dim,signature):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        if (self.out/MANIFEST).exists():raise FileExistsError(f'Complete packed data already exists: {self.out}')
        self.size=int(size);self.capacity=int(capacity);self.node_dim=int(node_dim);self.q_dim=int(q_dim);self.signature=str(signature)
        if min(self.size,self.capacity,self.node_dim,self.q_dim)<1:raise ValueError("Packed dimensions must be positive")
        self.q=np.lib.format.open_memmap(self.out/'q.npy',mode='w+',dtype=np.float32,shape=(size,q_dim))
        self.n=np.lib.format.open_memmap(self.out/'n.npy',mode='w+',dtype=np.int32,shape=(size,))
        self.node_offsets=np.lib.format.open_memmap(self.out/'node_offsets.npy',mode='w+',dtype=np.int64,shape=(size+1,))
        self.edge_offsets=np.lib.format.open_memmap(self.out/'edge_offsets.npy',mode='w+',dtype=np.int64,shape=(size+1,))
        self.node_offsets[0]=self.edge_offsets[0]=0
        self.nodes=open(self.out/'nodes.bin','wb');self.labels=open(self.out/'labels.bin','wb');self.edges=open(self.out/'edges.bin','wb')
        self.index=self.node_count=self.edge_count=0
    def append(self,x,q,labels,adj,n):
        x,q,labels,adj,n=map(np.asarray,(x,q,labels,adj,n));b=len(n);start=self.index;end=start+b
        if end>self.size or x.shape!=(b,self.capacity,self.node_dim) or q.shape!=(b,self.q_dim) or labels.shape!=(b,self.capacity) or adj.shape!=(b,self.capacity,self.capacity):raise ValueError('Invalid packed block shape')
        if np.any(n<1) or np.any(n>self.capacity) or not np.array_equal(q[:,0],n):raise ValueError('Packed graph population mismatch')
        mask=np.arange(self.capacity)[None]<n[:,None];active=x[mask];active_labels=labels[mask]
        counts=[];parts=[]
        for i,k in enumerate(n):
            if np.any(adj[i,k:,:]) or np.any(adj[i,:,k:]):raise ValueError("Nonzero edge outside active population")
            a=adj[i,:k,:k];u,v=np.nonzero(np.triu(a,1));types=a[u,v]
            if not np.array_equal(a,a.T) or np.any(np.diag(a)) or np.any((types<1)|(types>3)):raise ValueError('Packed adjacency is not a simple typed molecular graph')
            if q[i,1]!=2*len(u):raise ValueError('Packed graph edge count disagrees with raw descriptor')
            counts.append(len(u));parts.append(np.column_stack([u,v,types]).astype(np.int32,copy=False))
        packed_edges=np.concatenate(parts,axis=0) if parts else np.empty((0,3),np.int32)
        self.q[start:end]=q;self.n[start:end]=n
        self.node_offsets[start+1:end+1]=self.node_count+np.cumsum(n,dtype=np.int64)
        self.edge_offsets[start+1:end+1]=self.edge_count+np.cumsum(counts,dtype=np.int64)
        self.nodes.write(np.ascontiguousarray(active,dtype=np.float32).tobytes());self.labels.write(np.ascontiguousarray(active_labels,dtype=np.int16).tobytes());self.edges.write(np.ascontiguousarray(packed_edges,dtype=np.int32).tobytes())
        self.node_count+=len(active);self.edge_count+=len(packed_edges);self.index=end
    def close(self):
        for f in (self.nodes,self.labels,self.edges):f.close()
        for a in (self.q,self.n,self.node_offsets,self.edge_offsets):a.flush()
    def finish(self,**extra):
        if self.index!=self.size:raise ValueError('Incomplete packed training dataset')
        self.close();files=['q.npy','n.npy','node_offsets.npy','edge_offsets.npy','nodes.bin','labels.bin','edges.bin'];size_bytes=sum((self.out/x).stat().st_size for x in files)
        m=dict(layout='packed_v1',size=self.size,capacity=self.capacity,node_dim=self.node_dim,q_dim=self.q_dim,signature=self.signature,total_nodes=self.node_count,total_edges=self.edge_count,storage_bytes=size_bytes,**extra)
        p=self.out/MANIFEST;t=p.with_suffix('.tmp');t.write_text(json.dumps(m,indent=2)+'\n');t.replace(p);return m


class PackedMolecularDataset:
    """Mapped immutable training graphs. Only requested graphs become tensors."""
    def __init__(self,path):
        self.path=Path(path);m=json.loads((self.path/MANIFEST).read_text());self.metadata=m
        if m['layout']!='packed_v1':raise ValueError('Unsupported packed layout')
        self.capacity=int(m['capacity']);self.node_dim=int(m['node_dim']);self.q_dim=int(m['q_dim']);self.signature=str(m['signature']);self.size=int(m['size'])
        for name in ('q','n','node_offsets','edge_offsets'):setattr(self,name,np.load(self.path/(name+'.npy'),mmap_mode='r'))
        expected={'nodes.bin':m['total_nodes']*self.node_dim*np.dtype(np.float32).itemsize,'labels.bin':m['total_nodes']*np.dtype(np.int16).itemsize,'edges.bin':m['total_edges']*3*np.dtype(np.int32).itemsize}
        if any((self.path/k).stat().st_size!=v for k,v in expected.items()):raise ValueError('Truncated or misaligned packed binary arrays')
        self.x=np.memmap(self.path/'nodes.bin',mode='r',dtype=np.float32,shape=(m['total_nodes'],self.node_dim));self.labels=np.memmap(self.path/'labels.bin',mode='r',dtype=np.int16,shape=(m['total_nodes'],));self.edges=np.memmap(self.path/'edges.bin',mode='r',dtype=np.int32,shape=(m['total_edges'],3))
        if self.q.shape!=(self.size,self.q_dim) or self.n.shape!=(self.size,) or len(self.node_offsets)!=self.size+1 or len(self.edge_offsets)!=self.size+1:raise ValueError('Invalid packed array shapes')
        if not np.array_equal(np.diff(self.node_offsets),self.n) or self.node_offsets[-1]!=len(self.x) or self.edge_offsets[-1]!=len(self.edges):raise ValueError('Invalid packed row offsets')
    def __len__(self):return self.size
    def graph(self,i):
        a,b=int(self.node_offsets[i]),int(self.node_offsets[i+1]);c,d=int(self.edge_offsets[i]),int(self.edge_offsets[i+1]);return self.x[a:b],self.labels[a:b],self.edges[c:d]
    def inventory_targets(self):
        count=np.empty((self.size,len(ELEMENTS)),np.int16);bond=np.empty((self.size,3),np.int16)
        for i in range(self.size):
            _,l,e=self.graph(i);count[i]=np.bincount(l,minlength=len(ELEMENTS));bond[i]=np.bincount(e[:,2],minlength=4)[1:]
        n=np.asarray(self.n,np.int64);e=np.diff(self.edge_offsets);assert np.array_equal(e,self.q[:,1]/2)
        return np.c_[n,count,bond,e-n+1]
    def prepare_conditions(self,ev,ys,head,chunk_size=1024):
        """Precompute only small goals/inventory arrays; q and node/edge data remain mapped."""
        from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts
        local=ev.raw.node_kernel.local_svd.components_.shape[0];self.goal=np.empty((self.size,self.node_dim-local),np.float32);self.counts=np.empty((self.size,len(ELEMENTS)),np.float32)
        self.qscale=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));self.qscale=np.where(self.qscale>0,self.qscale,1.)
        for start in range(0,self.size,chunk_size):
            sl=slice(start,min(start+chunk_size,self.size));q=np.asarray(self.q[sl]);n=np.asarray(self.n[sl],np.int64)
            self.goal[sl]=(ev.raw.node_kernel.graph_projection(q)-n[:,None]*ev.node_scaler.mean_[local:])/ev.node_scaler.scale_[local:]
            pred=head.predict(q);self.counts[sl]=np.stack([project_integer_counts(r[1:1+len(ELEMENTS)],int(k)) for r,k in zip(pred,n)])
    def batch_arrays(self,indices,crop=True):
        indices=np.asarray(indices,np.int64)
        if indices.ndim!=1 or not len(indices) or np.any(indices<0) or np.any(indices>=self.size):raise ValueError("Invalid packed batch indices")
        n=np.asarray(self.n[indices],np.int64);width=int(n.max()) if crop else self.capacity;b=len(indices)
        x=np.zeros((b,width,self.node_dim),np.float32);labels=np.zeros((b,width),np.int64);adj=np.zeros((b,width,width),np.int64)
        c=self.counts[indices];pos=np.arange(width,dtype=np.int64);mask=pos[None]<n[:,None]
        # Vectorized gathers/scatters retain ragged storage while avoiding 64
        # independent random memmap slices and Python-level edge assignments.
        rows=(self.node_offsets[indices,None]+pos[None])[mask]
        x[mask]=self.x[rows];labels[mask]=self.labels[rows]
        starts=self.edge_offsets[indices];lengths=self.edge_offsets[indices+1]-starts
        ep=np.arange(int(lengths.max()),dtype=np.int64);em=ep[None]<lengths[:,None]
        edge_idx=(starts[:,None]+ep[None])[em];bid=np.broadcast_to(np.arange(b)[:,None],em.shape)[em]
        u,v,t=self.edges[edge_idx].T;adj[bid,u,v]=adj[bid,v,u]=t
        slots=(pos[None,:,None]>=np.cumsum(c.astype(np.int64),axis=1)[:,None,:]).sum(-1).astype(np.int64);slots[~mask]=0
        q=np.asarray(self.q[indices],np.float32)
        return dict(q=(q/self.qscale).astype(np.float32),goal=self.goal[indices].astype(np.float32),n=n,e=(q[:,1]/2).astype(np.float32),counts=c.astype(np.float32),slots=slots,x=x,labels=labels,adj=adj)
    def batch(self,indices,device,crop=True):
        import torch
        return {k:torch.as_tensor(v).to(device) for k,v in self.batch_arrays(indices,crop).items()}


def convert_dense(source,out,block=512):
    t=time.perf_counter();source=Path(source)
    with np.load(source) as d:
        q,n,x,l,a=(d[k] for k in ('q','n','x','labels','adj'));writer=PackedTrainingWriter(out,len(n),x.shape[1],x.shape[2],q.shape[1],str(d['signature']))
        for i in range(0,len(n),block):sl=slice(i,i+block);writer.append(x[sl],q[sl],l[sl],a[sl],n[sl])
        m=writer.finish(dense_source_bytes=source.stat().st_size,seconds=time.perf_counter()-t)
    print(m,flush=True);return m


def prepare_packed(source,cohort,out,size,workers=6,capacity=38):
    from conditional_node_field_graph_generator.experiments.molecular_set_training_data import encode_block
    source,cohort,out=map(Path,(source,cohort,out));m=read_json_gz(cohort);smiles=m['train'][:size];assert size>0 and workers>0 and len(smiles)==size
    sig=hashlib.sha256('\n'.join(smiles).encode()).hexdigest()
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    node_dim=len(ev.node_scaler.scale_);local=ev.raw.node_kernel.local_svd.components_.shape[0]
    writer=None;start=time.perf_counter();maxerr=0.
    try:
        with parallel_config(backend='loky',inner_max_num_threads=1):
            stream=Parallel(n_jobs=workers,return_as='generator',batch_size=1)(delayed(encode_block)(ev.raw.node_kernel,ev.node_scaler,smiles[i:i+64],capacity) for i in range(0,size,64))
            for i,(x,q,labels,adj,n) in enumerate(stream,1):
                if writer is None:writer=PackedTrainingWriter(out,size,capacity,node_dim,q.shape[1],sig)
                goal=(ev.raw.node_kernel.graph_projection(q)-n[:,None]*ev.node_scaler.mean_[local:])/ev.node_scaler.scale_[local:];err=float(np.max(np.abs(goal-x[:,:,local:].sum(1))));maxerr=max(maxerr,err)
                if err>.005:raise ValueError('Inconsistent additive root sum')
                writer.append(x,q,labels,adj,n)
                if i%32==0 or writer.index==size:print(f'Packed {writer.index}/{size} in {time.perf_counter()-start:.1f}s',flush=True)
        result=writer.finish(workers=workers,encoding_seconds=time.perf_counter()-start,root_sum_max_abs_error=maxerr,cohort=str(cohort));print('COMPLETE',result,flush=True);return result
    except BaseException:
        if writer is not None:writer.close()
        raise


def verify_dense(packed_path,dense_path):
    p=PackedMolecularDataset(packed_path)
    with np.load(dense_path) as d:
        x,n,q,l,a=(d[k] for k in ('x','n','q','labels','adj'));mask=np.arange(p.capacity)[None]<n[:,None]
        checks={'signature':p.signature==str(d['signature']),'n':bool(np.array_equal(p.n,n)),'q':bool(np.array_equal(p.q,q)),'x':bool(np.array_equal(p.x,x[mask])),'labels':bool(np.array_equal(p.labels,l[mask]))};ok=True
        for i,k in enumerate(n):
            _,_,edges=p.graph(i);r=np.zeros((k,k),np.int8);u,v,t=edges.T;r[u,v]=r[v,u]=t
            if not np.array_equal(r,a[i,:k,:k]):ok=False;break
        checks['adjacency']=ok
    assert all(checks.values()),checks;print(checks,flush=True);return checks

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    x=sub.add_parser('convert');x.add_argument('--source',type=Path,required=True);x.add_argument('--out',type=Path,required=True)
    x=sub.add_parser('prepare');x.add_argument('--source',type=Path,required=True);x.add_argument('--cohort',type=Path,required=True);x.add_argument('--out',type=Path,required=True);x.add_argument('--size',type=int,required=True);x.add_argument('--workers',type=int,default=6);x.add_argument('--capacity',type=int,default=38)
    x=sub.add_parser('verify');x.add_argument('--packed',type=Path,required=True);x.add_argument('--dense',type=Path,required=True)
    a=p.parse_args()
    if a.action=='convert':convert_dense(a.source,a.out)
    elif a.action=='prepare':prepare_packed(a.source,a.cohort,a.out,a.size,a.workers,a.capacity)
    else:verify_dense(a.packed,a.dense)
