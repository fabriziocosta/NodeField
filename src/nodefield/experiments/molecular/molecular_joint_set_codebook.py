"""Train-only empirical prototype support for learned joint node sets.

Use typed K-means on standardized real root rows, replace centers by actual
observed medoids, and quantize generated rows towards them with a
straight-through gradient. The codebook is fixed and learned from training
graphs only. The same joint generator must still predict all rows and
satisfy the additive raw-condition projection.
"""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import project_root_sum

def prepare(training,out,num_prototypes=1200,seed=914):
    training,out=Path(training),Path(out);out.mkdir(parents=True,exist_ok=True)
    d=np.load(training/'training.npz');n=d['n'];mask=np.arange(d['x'].shape[1])[None]<n[:,None]
    x=d['x'][mask];labels=d['labels'][mask];rng=np.random.default_rng(seed)
    types,counts=np.unique(labels,return_counts=True)
    alloc=np.maximum(1,np.rint(num_prototypes*np.sqrt(counts)/np.sqrt(counts).sum()).astype(int))
    alloc=np.minimum(alloc,counts)
    centers=[];types_out=[];sq=0.;now=time.perf_counter()
    with threadpool_limits(limits=4):
        for label,k in zip(types,alloc):
            a=x[labels==label];k=int(k)
            if len(a)<=k:medoids=a
            else:
                sub=a if len(a)<60000 else a[rng.choice(len(a),60000,replace=False)]
                km=MiniBatchKMeans(n_clusters=k,batch_size=min(2048,len(sub)),n_init=1,max_iter=60,
                                   max_no_improvement=12,random_state=seed+int(label)).fit(sub)
                # Restrict the learned vocabulary to actually observed node
                # representations, rather than arbitrary cluster centroids.
                cs=km.cluster_centers_;dist=(cs**2).sum(1)[:,None]+(sub**2).sum(1)[None,:]-2*cs@sub.T
                medoids=sub[np.argmin(dist,axis=1)]
            for start in range(0,len(a),1024):
                v=a[start:start+1024];dist=(v*v).sum(1)[:,None]+(medoids*medoids).sum(1)[None,:]-2*v@medoids.T
                sq+=float(np.maximum(0,dist.min(1)).sum())
            centers.append(medoids);types_out.extend([int(label)]*len(medoids))
            print(f'Atom type {label}, {len(a)} rows -> {len(medoids)} observed medoids, {time.perf_counter()-now:.1f}s',flush=True)
    p=np.concatenate(centers).astype(np.float32);labels_out=np.array(types_out,np.int64)
    np.savez(out/'prototypes.npz',prototypes=p,labels=labels_out,training_signature=d['signature'],
             quantization_rmse=np.sqrt(sq/(len(x)*x.shape[-1])))
    print(f'COMPLETE {len(p)} medoids; training quantization RMSE {np.sqrt(sq/(len(x)*x.shape[-1])):.4f}',flush=True)

def support_project(z,mask,slots,goal,prototypes,prototype_labels,local_dim=32,blend=.60):
    """Nearest observed same-type roots; straight-through, then exact sum."""
    # No gradient needed in the discrete prototype lookup; the output
    # retains the identity gradient for learning an amortized predictor.
    with torch.no_grad():
        d=z.detach();a=(d*d).sum(-1,keepdim=True);b=(prototypes*prototypes).sum(-1)[None,None]
        distance=a+b-2*d@prototypes.T
        eligible=slots[...,None]==prototype_labels[None,None,:]
        # Handle unseen predicted atom class conservatively (no eligible
        # prototype); the inventory head almost always predicts known types.
        possible=eligible.any(-1,keepdim=True)
        distance=distance.masked_fill(~(eligible|~possible),float('inf'))
        closest=prototypes[distance.argmin(-1)]
    h=z+blend*(closest-z).detach()
    return project_root_sum(h,mask,goal,local_dim)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--num-prototypes',type=int,default=1200);p.add_argument('--seed',type=int,default=914)
    a=p.parse_args();prepare(a.training,a.out,a.num_prototypes,a.seed)
