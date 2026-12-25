"""Unlabeled AbstractGraph structural decomposition as actual-graph feedback.

Separate component families (degree, rooted neighborhoods, cycle/block
structure, and unions of shortest paths) supply count vectors. Use either
a known structural reference or a learned q-to-decomposition predictor fitted
on other training classes. Neither scores original node or edge labels.
No grammar rule is used by the search objective.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import time
import hashlib
import networkx as nx
import numpy as np

from abstractgraph.operators import (
    degree_decomposition_function, get_reachable_nodes_bfs,
    cycle_decomposition_function,
)
from nodefield import NodeField, ExperimentalLearningSettings
from nodefield.domains.artificial.grammar import ArtificialCondition
from nodefield.domains.artificial.corpus import training_graph
from nodefield.experiments.shared.reflection_teacher_sweep import (
    DEFAULT_MODEL, EXPECTED_SHA256, CLASS_COUNT, CLASS_SEED, TEACHER_SEED,
    DRAW_COUNT, BATCH_SIZE, exact_grammar_error, training_conditions, write_report,
)
from nodefield.training.experimental_learning import _backbone_digest
from nodefield.training.experimental_learning_teacher import _teacher_examples


FAMILIES=("degree","edge_degree","neighborhood1","neighborhood2",
          "cycle_block","shortest_length","shortest_union","cycle_path_overlap")


def shortest_union_statistics(graph):
    """Vectorized equivalent of AbstractGraph unions of all shortest paths.

    For each unordered pair, include all nodes satisfying the shortest-path
    triangle equality. Returns endpoint degrees, distance, membership mask,
    and the induced edge count. Connected simple graphs only.
    """
    nodes=list(graph)
    adjacency=nx.to_numpy_array(graph,nodelist=nodes,dtype=np.int32)
    D=nx.floyd_warshall_numpy(graph,nodelist=nodes)
    i,j=np.triu_indices(len(nodes),1)
    distance=D[i,j].astype(int)
    masks=(D[i,:]+D[j,:]==D[i,j,None]) & np.isfinite(D[i,j,None])
    edges=((masks.astype(np.int32) @ adjacency)*masks).sum(1)//2
    return nodes,i,j,distance,masks,edges


def structural_decomposition(graph):
    """Label-invariant count multisets, using AbstractGraph primitives.

    Degree selections, ego neighborhoods and single-cycle decompositions
    are actual AbstractGraph low-level operators. Path unions follow its
    union-of-shortest-paths definition, vectorized for a fixed-size graph.
    For multicyclic biconnected blocks represent size and cycle rank without
    selecting an arbitrary cycle basis. A family-normalized comparison keeps
    the many shortest-path objects from drowning out the few cycles.
    """
    g=nx.Graph()
    g.add_nodes_from(graph);g.add_edges_from(graph.edges())
    degree=dict(g.degree())
    f={name:Counter() for name in FAMILIES}
    for d in sorted(set(degree.values())):
        selected=degree_decomposition_function(g,min_degree=d,max_degree=d)[0]
        f["degree"][str(d)]=len(selected)
    for u,v in g.edges():
        f["edge_degree"][str(tuple(sorted((degree[u],degree[v]))))]+=1
    for r in (1,2):
        for u in g:
            selected=get_reachable_nodes_bfs(g,u,cutoff=r)
            ball=g.subgraph(selected)
            # No stored labels or IDs: root degree, induced size, and
            # distribution of full/induced structural degrees.
            key=(degree[u],len(ball),ball.number_of_edges(),
                 tuple(sorted((degree[v],ball.degree(v)) for v in ball)))
            f[f"neighborhood{r}"][str(key)]+=1
    cyclic=set()
    for block in nx.biconnected_components(g):
        h=g.subgraph(block)
        rank=h.number_of_edges()-len(h)+1
        if rank<=0:continue
        cyclic.update(block)
        if rank==1:
            cycles=cycle_decomposition_function(h)
            for cycle in cycles:
                key=(len(cycle),1,tuple(sorted(degree[v] for v in cycle)))
                f["cycle_block"][str(key)]+=1
        else:
            key=(len(h),rank,tuple(sorted(degree[v] for v in h)))
            f["cycle_block"][str(key)]+=1
    if len(g)>1:
        nodes,i,j,d,masks,e=shortest_union_statistics(g)
        degrees=np.array([degree[v] for v in nodes])
        cyclic_mask=np.array([v in cyclic for v in nodes])
        n=masks.sum(1)
        overlap=(masks*cyclic_mask).sum(1)
        for a,b,length,size,edge_count,c in zip(degrees[i],degrees[j],d,n,e,overlap):
            endpoint=tuple(sorted((int(a),int(b))))
            f["shortest_length"][str(int(length))]+=1
            f["shortest_union"][str((int(length),int(size),int(edge_count),endpoint))]+=1
            f["cycle_path_overlap"][str((int(length),int(c)))]+=1
    return f


def structural_distance(actual, target):
    """Mean normalized L1 discrepancy across independent fragment families."""
    errors=[]
    for family in FAMILIES:
        a,b=actual[family],target[family]
        delta=sum(abs(a.get(k,0.)-b.get(k,0.)) for k in a.keys()|b.keys())
        errors.append(delta/max(1.,sum(b.values())))
    return float(np.mean(errors))


class StructuralVerifier:
    def __init__(self,targets):
        self.targets=targets
    def __call__(self,condition,candidates):
        target=self.targets[tuple(condition)]
        return np.array([structural_distance(structural_decomposition(c.graph),target)
                         for c in candidates],dtype=float)


def fit_condition_to_decomposition(classes, references, queries):
    """Learn q→expected counts, without a reference for query classes."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    rows=[structural_decomposition(g) for g in references]
    targets={tuple(q):{} for q in queries}
    for family in FAMILIES:
        vec=DictVectorizer(sparse=False)
        y=vec.fit_transform([r[family] for r in rows])
        reg=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),
                          Ridge(alpha=.1))
        pred=np.maximum(reg.fit(classes,y).predict(queries),0.)
        names=vec.get_feature_names_out()
        for q,values in zip(queries,pred):
            targets[tuple(q)][family]=dict(zip(names,map(float,values)))
    return targets


def run(checkpoint, output, *, budget=96, seed=20261225, count=CLASS_COUNT):
    model=NodeField.load(checkpoint,device="cpu")
    model.backbone.eval();model.head.eval();model.context.eval()
    queries=training_conditions(model,count=count,seed=CLASS_SEED)
    rng=np.random.default_rng(seed)
    refs=[training_graph(ArtificialCondition.from_vector(q),rng) for q in queries]
    exact_targets={tuple(q):structural_decomposition(g) for q,g in zip(queries,refs)}
    excluded=set(map(tuple,queries))
    classes=np.asarray([q for q in model._loaded_provenance["train_classes"]
                        if tuple(q) not in excluded],np.float32)
    train_refs=[training_graph(ArtificialCondition.from_vector(q),rng) for q in classes]
    learned_targets=fit_condition_to_decomposition(classes,train_refs,queries)
    prediction_error=float(np.mean([structural_distance(learned_targets[tuple(q)],exact_targets[tuple(q)])
                      for q in queries]))
    report=dict(checkpoint=Path(checkpoint).parent.name,
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        seed=seed,teacher_seed=TEACHER_SEED,class_seed=CLASS_SEED,query_count=count,
        train_target_classes=len(classes),budget=budget, learned_target_mean_error=prediction_error,
        variants={})
    for name,targets in (("reference_structure",exact_targets),("learned_structure",learned_targets)):
        verifier=StructuralVerifier(targets)
        cfg=ExperimentalLearningSettings(teacher_draws=DRAW_COUNT,teacher_workers=1,
            search_budget=budget,teacher_objective="verifier",teacher_relabel_nodes=True,
            batch_size=BATCH_SIZE,seed=TEACHER_SEED)
        digest=_backbone_digest(model);start=time.perf_counter()
        records=_teacher_examples(model,queries,cfg,1,candidate_filter=None,
                                  verifier=verifier,verbose=1)
        assert digest==_backbone_digest(model)
        rows=[]
        for ref,row in zip(refs,records):
            if row.initial is None:continue
            b,a=map(float,exact_grammar_error(row.condition,[row.initial,row.final]))
            target=exact_targets[tuple(row.condition)]
            structural_before=structural_distance(structural_decomposition(row.initial.graph),target)
            structural_after=structural_distance(structural_decomposition(row.final.graph),target)
            rows.append(dict(q=row.condition.tolist(),grammar_before=b,grammar_after=a,
                             objective_before=row.initial_error,objective_after=row.final_error,
                             structure_before=structural_before,structure_after=structural_after,
                             topology_exact_before=nx.is_isomorphic(row.initial.graph,ref),
                             topology_exact_after=nx.is_isomorphic(row.final.graph,ref),
                             learned_proxy_before=row.initial_score,learned_proxy_after=row.final_score,
                             accepted=row.accepted,attempts=row.teacher_attempts,evals=row.teacher_graph_evaluations))
        def mean(k):return float(np.mean([r[k] for r in rows]))
        report["variants"][name]=dict(rows=rows,summary=dict(n=len(rows),
            grammar_before=mean("grammar_before"),grammar_after=mean("grammar_after"),
            objective_before=mean("objective_before"),objective_after=mean("objective_after"),
            structure_before=mean("structure_before"),structure_after=mean("structure_after"),
            topology_exact_before=sum(r["topology_exact_before"] for r in rows),
            topology_exact_after=sum(r["topology_exact_after"] for r in rows),
            grammar_exact=sum(r["grammar_after"]==0 for r in rows),
            attempts=sum(r["attempts"] for r in rows),evals=sum(r["evals"] for r in rows),
            seconds=time.perf_counter()-start))
        print(name,report["variants"][name]["summary"],flush=True)
        write_report(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--budget",type=int,default=96)
    p.add_argument("--count",type=int,default=CLASS_COUNT)
    args=p.parse_args()
    import torch
    torch.set_num_threads(1)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise ValueError("Use the recorded wide artificial checkpoint")
    run(args.checkpoint,args.output,budget=args.budget,count=args.count)


if __name__=="__main__":
    main()
