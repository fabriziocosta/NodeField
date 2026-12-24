"""Retain the absolute NSPPK feature mass in conditioning and graph guidance.

Every added coordinate is a deterministic statistic of the supplied graph
vector. No requested size, inventory or graph structure is added.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.preprocessing import StandardScaler
from conditional_node_field_graph_generator.reencoding import reencode_adjacency
from scripts.molecular_nsppk_features import typed_graph
from scripts.run_molecular_nsppk_conditioning import (
    FittedRepresentations,VectorOnlyGenerator,score_candidate,molecule,
    GRAPH_WEIGHT,FEASIBILITY_WEIGHT,
)


def encode_raw_search_batch(generator, atoms, batch, z_dim, norm, *, graph_only, with_feasibility,
                            optimized=True, feasibility_specialized=None, pair_batch=True, aggregate_graph=True):
    """Compute the exact legacy objective; optimized path shares typed graphs and roots.

    `optimized=False` is the explicit pre-optimization reference used for paired
    scalability/trajectory checks.  No candidate is added, dropped, or ranked
    by a different objective.
    """
    rep = generator.r
    graphs = [typed_graph(atoms, a) for a in batch]
    if not optimized:
        if graph_only:
            node_z = np.zeros((len(batch), len(atoms), z_dim), np.float32)
        elif hasattr(rep.raw.node_kernel, "reference_transform"):
            # Old CombinedRootNodeKernel built local and raw-root matrices
            # separately, before the shared exact extractor.
            raw_nodes = vstack(rep.raw.node_kernel.reference_transform(graphs))
            if rep.node_svd is not None:
                raw_nodes = rep.node_svd.transform(raw_nodes)
            elif hasattr(raw_nodes, "toarray"):
                raw_nodes = raw_nodes.toarray()
            node_z = rep.node_scaler.transform(raw_nodes).astype(np.float32).reshape(len(batch), len(atoms), -1)
        else:
            node_z = rep.encode_batch(atoms, batch, graph=False)[0]
        raw_graph = rep.raw.graph_kernel.transform(graphs)
        if with_feasibility:
            if getattr(generator.violations,"__func__",None) is not VectorOnlyGenerator.violations:
                violations=generator.violations(atoms,batch)
            else:
                violations = (np.zeros(len(graphs)) if generator.feasibility is None else
                              generator.feasibility.number_of_violations(graphs))
    else:
        from scripts.molecular_fast_nsppk import fast_graph_transform, supports_graph_kernel
        from scripts.molecular_fast_feasibility import molecular_violations
        from scripts.molecular_additive_nsppk import CombinedRootNodeKernel, StructuralRootKernel
        if graph_only:
            node_z = np.zeros((len(batch), len(atoms), z_dim), np.float32)
            raw_graph = fast_graph_transform(graphs, rep.raw.graph_kernel, pair_batch=pair_batch, aggregate_graph=aggregate_graph)
        elif (type(rep.raw.node_kernel) is CombinedRootNodeKernel
              and type(rep.raw.node_kernel.root_kernel) is StructuralRootKernel
              and supports_graph_kernel(rep.raw.graph_kernel)):
            # The additive kernel projects exactly the same raw-root rows
            # whose sum supplies the graph descriptor. Encode both once.
            nodes, raw_graph = rep.raw.node_kernel.transform_with_graph(graphs)
            raw_nodes = vstack(nodes)
            if rep.node_svd is not None:
                raw_nodes = rep.node_svd.transform(raw_nodes)
            elif hasattr(raw_nodes, "toarray"):
                raw_nodes = raw_nodes.toarray()
            node_z = rep.node_scaler.transform(raw_nodes).astype(np.float32).reshape(len(batch), len(atoms), -1)
        else:
            node_z = rep.encode_batch(atoms, batch, graph=False)[0]
            raw_graph = fast_graph_transform(graphs, rep.raw.graph_kernel)
        if with_feasibility:
            # Reuse the typed graphs, preserving the learned forbidden-feature
            # masks and all decomposition/hash semantics.
            if getattr(generator.violations,"__func__",None) is not VectorOnlyGenerator.violations:
                violations=generator.violations(atoms,batch)
            else:
                violations = molecular_violations(generator.feasibility, graphs, specialize=feasibility_specialized)
    vectors = raw_graph.toarray() / norm
    if with_feasibility:
        vectors = np.c_[vectors, np.sqrt(np.asarray(violations, dtype=float) / len(atoms))]
    return node_z, vectors


def raw_search_result(generator, atoms, a, z, q, method, budget, seed, *, optimized=True, target_loss=0.0, feasibility_specialized=None, pair_batch=True, aggregate_graph=True):
    """Full bounded raw search result; same candidate moves, budget and score."""
    norm = float(np.linalg.norm(q))
    with_feasibility = method.endswith("feasibility")
    graph_only = method == "graph_raw_only_feasibility"
    def valid(x):
        return molecule(atoms, x, allow_aromatic=True) is not None
    def encode(batch):
        return encode_raw_search_batch(generator, atoms, batch, z.shape[-1], norm,
                                       graph_only=graph_only, with_feasibility=with_feasibility,
                                       optimized=optimized, feasibility_specialized=feasibility_specialized, pair_batch=pair_batch, aggregate_graph=aggregate_graph)
    target = q / norm
    weights = np.full(len(q), .5 * GRAPH_WEIGHT)
    if with_feasibility:
        target = np.r_[target, 0.]
        weights = np.r_[weights, FEASIBILITY_WEIGHT]
    return reencode_adjacency(a, np.zeros_like(z) if graph_only else z, encode, validity=valid,
        condition_target=target, condition_weight=float(weights.sum()), condition_feature_weights=weights,
        allow_node_reassignment=not graph_only, reassignment_groups=atoms, preserve_edge_labels=False,
        edge_label_values=[1,2,3], max_evaluations=budget, max_iterations=20, beam_width=2,
        batch_size=32, neighbors_per_state=32, seed=seed, target_loss=target_loss)


def raw_vector_statistics(matrix):
    """Magnitude and concentration of graph NSPPK; zero-safe, no target graph."""
    x=csr_matrix(matrix)
    result=[]
    for i in range(x.shape[0]):
        values=np.abs(x.data[x.indptr[i]:x.indptr[i+1]]).astype(np.float64)
        values=values[values>0]
        if not len(values):raise ValueError("Empty NSPPK descriptor")
        mass=values.sum();norm=np.linalg.norm(values);p=values/mass
        entropy=-np.sum(p*np.log(p))
        result.append([np.log1p(mass),np.log1p(norm),np.log1p(len(values)),
                       np.log1p(values.max()),entropy,np.log1p(mass*mass/(norm*norm)),
                       np.log1p(np.median(values)),float(np.sort(p)[-min(8,len(p)):].sum())])
    return np.asarray(result,np.float32)


class RawAugmentedRepresentations(FittedRepresentations):
    """Direction SVD plus eight train-scaled raw-vector statistics."""
    def __init__(self,raw,train,seed,workers):
        super().__init__(raw,train,seed,workers)
        magnitudes=raw_vector_statistics(raw.graph_rows(train))
        self.magnitude_scaler=StandardScaler().fit(magnitudes)
        self.magnitude_scaler.scale_=np.maximum(self.magnitude_scaler.scale_,.02)
        self.c_train=np.c_[self.c_train,self.magnitude_scaler.transform(magnitudes)].astype(np.float32)

    def transform_q(self,q):
        q_raw=np.asarray(q,dtype=np.float32)
        _,direction=super().transform_q(q_raw)
        mag=self.magnitude_scaler.transform(raw_vector_statistics(q_raw[None]))[0]
        return q_raw,np.r_[direction,mag].astype(np.float32)


class RawAugmentedGenerator(VectorOnlyGenerator):
    def evaluation_methods(self):
        methods=["node_reembedding","graph_conditioned","graph_raw_conditioned"]
        if self.feasibility is not None:
            methods+=["graph_plus_feasibility","graph_raw_plus_feasibility","graph_raw_only_feasibility"]
        return methods

    def score(self,atoms,a,z,q,target,method,elapsed,evaluated,request):
        norm=float(np.linalg.norm(q))
        rec=score_candidate(self,atoms,a,z,q/norm,target,method,elapsed,evaluated,request)
        rec.update(raw_relative_l2=None,raw_norm_ratio=None)
        if rec["valid"]:
            actual=self.r.raw.graph_kernel.transform([typed_graph(atoms,a)]).toarray()[0]
            rec.update(raw_relative_l2=float(np.linalg.norm(actual-q)/norm),
                       raw_norm_ratio=float(np.linalg.norm(actual)/norm))
        return rec

    def refine(self,atoms,a,z,q,method,budget,seed):
        if not method.startswith("graph_raw"):
            return super().refine(atoms,a,z,q/np.linalg.norm(q),method,budget,seed)
        rep=raw_search_result(self,atoms,a,z,q,method,budget,seed)
        return rep.adjacency,rep.evaluated
