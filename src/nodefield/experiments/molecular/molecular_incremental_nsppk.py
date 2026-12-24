"""Opt-in exact anchored updates for re-embedding local molecular edits.

An additive NSPPK root's feature dependency extends at most
(distance + radius + 1) = 7 edges from the source: a target is at distance
at most 4; its radius-2 rooted code uses extended labels that read one more
neighbor. Connector paths and edge-triplet terms stay inside that bound.
An edge edit cannot alter a root if both old and new bounded neighborhoods
avoid the edited endpoints. Taking a radius-7 multi-source BFS in the union
of old/new topologies is conservative, including potential new shortcut paths.

We reuse only a current known graph's exact features, never the inaccessible
reference molecule. When almost all roots are affected, the full optimized
encoder is used instead. This implementation is deliberately opt-in until
actual local-move benchmarks establish a worthwhile gain.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, vstack
from conditional_node_field_graph_generator.nsppk_features import fast_selected_rows, fast_graph_transform
from conditional_node_field_graph_generator.nsppk_features import fast_root_rows, supports_graph_kernel, supports_local_kernel
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import CombinedRootNodeKernel, StructuralRootKernel
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph


DEPENDENCY_RADIUS = 7


def affected_root_indices(anchor, candidate, radius=DEPENDENCY_RADIUS):
    """Conservative union-topology ball around all changed edge endpoints."""
    a=np.asarray(anchor);b=np.asarray(candidate)
    if (a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=a.shape[1]
            or not np.array_equal(a,a.T) or not np.array_equal(b,b.T)
            or np.diagonal(a).any() or np.diagonal(b).any()):
        raise ValueError('Anchor and candidate must be identical-size symmetric, loop-free matrices.')
    touched=np.any(a!=b,axis=1)
    if not touched.any():return np.empty(0,dtype=np.int64)
    seen=touched.copy();frontier=touched
    union=(a!=0)|(b!=0)
    for _ in range(radius):
        if seen.all():break
        next_frontier=union[frontier].any(axis=0)&~seen
        if not next_frontier.any():break
        seen|=next_frontier
        frontier=next_frontier
    return np.flatnonzero(seen)


class IncrementalMolecularReembedding:
    """Fixed-atom anchor and exact feature rows; process related candidates."""
    def __init__(self, atoms, adjacency, graph_kernel, node_kernel=None,
                 *, threshold=.80):
        self.atoms=np.asarray(atoms,dtype=int).copy();self.anchor=np.asarray(adjacency).copy()
        self.graph_kernel=graph_kernel;self.node_kernel=node_kernel
        self.threshold=float(threshold)
        if self.anchor.shape!=(len(self.atoms),len(self.atoms)) or not 0<=threshold<=1:
            raise ValueError('Invalid anchor shape or threshold.')
        self.supported=supports_graph_kernel(graph_kernel) and (node_kernel is None or (
            type(node_kernel) is CombinedRootNodeKernel
            and type(node_kernel.root_kernel) is StructuralRootKernel
            and supports_local_kernel(node_kernel.local_kernel)))
        self.stats=dict(requests=0,total_roots=0,affected_roots=0,recomputed_roots=0,
                        partial_requests=0,full_requests=0,anchor_hits=0)
        if self.supported:
            g=typed_graph(self.atoms,self.anchor)
            if node_kernel is None:
                self.anchor_roots=fast_root_rows([g])[0]
                self.anchor_nodes=None
            else:
                local,roots=node_kernel.raw_local_and_root_rows([g])
                self.anchor_roots=roots[0]
                self.anchor_nodes=node_kernel.project(local[0],roots[0]).toarray()
            self.anchor_q=csr_matrix(self.anchor_roots.sum(axis=0))

    def _full(self,g):
        if self.node_kernel is None:
            return None,fast_graph_transform([g],self.graph_kernel,aggregate_graph=False)
        if self.supported:
            node,q=self.node_kernel.transform_with_graph([g]);return node[0],q
        return self.node_kernel.transform([g])[0],self.graph_kernel.transform([g])

    def encode_one(self,adjacency):
        a=np.asarray(adjacency)
        n=len(self.atoms)
        if a.shape!=self.anchor.shape:raise ValueError('Invalid candidate shape')
        self.stats['requests']+=1;self.stats['total_roots']+=n
        idx=affected_root_indices(self.anchor,a) if self.supported else np.arange(n)
        self.stats['affected_roots']+=len(idx)
        if self.supported and not len(idx):
            self.stats['anchor_hits']+=1
            return (None if self.anchor_nodes is None else csr_matrix(self.anchor_nodes),self.anchor_q.copy())
        g=typed_graph(self.atoms,a)
        if not self.supported or len(idx)>=self.threshold*n:
            self.stats['full_requests']+=1;self.stats['recomputed_roots']+=n
            return self._full(g)
        self.stats['partial_requests']+=1;self.stats['recomputed_roots']+=len(idx)
        local,roots=fast_selected_rows(g,idx,local=self.node_kernel is not None)
        q=self.anchor_q+csr_matrix(roots.sum(axis=0))-csr_matrix(self.anchor_roots[idx].sum(axis=0))
        if self.node_kernel is None:return None,q
        z=self.anchor_nodes.copy();z[idx]=self.node_kernel.project(local,roots).toarray()
        return csr_matrix(z),q

    def transform(self,adjacencies):
        outputs=[self.encode_one(a) for a in adjacencies]
        return ([p[0] for p in outputs] if self.node_kernel is not None else None,
                vstack([p[1] for p in outputs]).tocsr())
