"""Lazy exhaustive typed-edge neighborhoods with persistent iterator state."""
from __future__ import annotations

from itertools import combinations
import numpy as np
from .reencoding import EdgeMove


def exhaustive_edge_moves(adjacency, rng, *, labels=(1,2,3), variable_edges=False):
    """Enumerate every original mixed edge move once per family.

    Randomize index streams, not adjacency matrices. Interleave families so
    rare topology/bond-type moves are not starved by many relocations.
    A caller can retain the iterator across search rounds.
    """
    a=np.asarray(adjacency)
    i,j=np.triu_indices(len(a),1)
    positive=a[i,j]>0
    edges=list(zip(i[positive].tolist(),j[positive].tolist()))
    missing=list(zip(i[~positive].tolist(),j[~positive].tolist()))
    m,q=len(edges),len(missing)
    labels=tuple(dict.fromkeys(map(int,labels)))
    def relocate():
        for index in rng.permutation(m*q):
            e=edges[int(index)//q]; u,v=missing[int(index)%q]
            yield EdgeMove((e,),((u,v,int(a[e])),))
    pairs=list(combinations(range(m),2))
    def swap():
        for index in rng.permutation(len(pairs)):
            e,f=(edges[k] for k in pairs[int(index)])
            u,v=e;w,z=f;p,r=int(a[e]),int(a[f])
            if len({u,v,w,z})!=4:
                continue
            for g,h in (((u,w),(v,z)),((u,z),(v,w))):
                if a[g]==a[h]==0:
                    yield EdgeMove((e,f),((*g,p),(*h,r)))
                    if p!=r:yield EdgeMove((e,f),((*g,r),(*h,p)))
    def swap_labels():
        for index in rng.permutation(len(pairs)):
            e,f=(edges[k] for k in pairs[int(index)])
            p,r=int(a[e]),int(a[f])
            if p!=r:yield EdgeMove((e,f),((*e,r),(*f,p)))
    def relabel():
        for index in rng.permutation(m*len(labels)):
            e=edges[int(index)//len(labels)];label=labels[int(index)%len(labels)]
            if a[e]!=label:yield EdgeMove((e,),((*e,label),))
    def add():
        for index in rng.permutation(q*len(labels)):
            e=missing[int(index)//len(labels)];label=labels[int(index)%len(labels)]
            yield EdgeMove((),((*e,label),))
    def remove():
        for index in rng.permutation(m):
            yield EdgeMove((edges[int(index)],),())
    streams=[iter(x) for x in (relocate(),swap(),swap_labels(),relabel())]
    if variable_edges:streams.extend([iter(add()),iter(remove())])
    while streams:
        active=[]
        for stream in streams:
            move=next(stream,None)
            if move is not None:
                yield move
                active.append(stream)
        streams=active


def node_edit_states(labels, adjacency, allowed_labels, rng, *, min_nodes, max_nodes,
                     edge_labels=(1,2,3)):
    """Generic typed-node mutations: relabel, leaf add/delete, subdivision/contraction."""
    labels=np.asarray(labels)
    a=np.asarray(adjacency)
    n=len(labels)
    allowed_labels=tuple(map(int,allowed_labels))
    edge_labels=tuple(map(int,edge_labels))
    edges=list(zip(*np.where(np.triu(a,1)>0)))
    degree=np.count_nonzero(a,axis=1)
    def relabel():
        for idx in rng.permutation(n*len(allowed_labels)):
            i=int(idx)//len(allowed_labels);value=allowed_labels[int(idx)%len(allowed_labels)]
            if labels[i]==value:continue
            b=labels.copy();b[i]=value
            yield b,a
    def add_leaf():
        if n>=max_nodes:return
        for idx in rng.permutation(n*len(allowed_labels)*len(edge_labels)):
            i=int(idx)//(len(allowed_labels)*len(edge_labels))
            t=allowed_labels[(int(idx)//len(edge_labels))%len(allowed_labels)]
            e=edge_labels[int(idx)%len(edge_labels)]
            b=np.zeros((n+1,n+1),dtype=a.dtype);b[:n,:n]=a;b[i,n]=b[n,i]=e
            yield np.r_[labels,t],b
    def delete_leaf():
        if n<=min_nodes:return
        for i in rng.permutation(np.flatnonzero(degree==1)):
            keep=np.arange(n)!=i
            yield labels[keep],a[np.ix_(keep,keep)]
    def subdivide():
        if n>=max_nodes:return
        # All two-bond type combinations, not a domain-specific motif rule.
        count=len(edges)*len(allowed_labels)*len(edge_labels)**2
        for idx in rng.permutation(count):
            idx=int(idx);j=idx//(len(allowed_labels)*len(edge_labels)**2)
            u,v=edges[j];t=allowed_labels[(idx//len(edge_labels)**2)%len(allowed_labels)]
            p=edge_labels[(idx//len(edge_labels))%len(edge_labels)]
            r=edge_labels[idx%len(edge_labels)]
            b=np.zeros((n+1,n+1),dtype=a.dtype);b[:n,:n]=a
            b[u,v]=b[v,u]=0;b[u,n]=b[n,u]=p;b[v,n]=b[n,v]=r
            yield np.r_[labels,t],b
    def contract():
        if n<=min_nodes:return
        for i in rng.permutation(np.flatnonzero(degree==2)):
            u,v=np.flatnonzero(a[i])
            if a[u,v]:continue
            keep=np.arange(n)!=i
            for e in rng.permutation(edge_labels):
                b=a.copy();b[u,v]=b[v,u]=e
                yield labels[keep],b[np.ix_(keep,keep)]
    streams=[iter(x) for x in (relabel(),add_leaf(),delete_leaf(),subdivide(),contract())]
    while streams:
        active=[]
        for stream in streams:
            value=next(stream,None)
            if value is not None:
                yield value
                active.append(stream)
        streams=active
