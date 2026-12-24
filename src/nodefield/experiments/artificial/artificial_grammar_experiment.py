"""Paired conditional generation for the original labeled cycle/path/star grammar.

No requested reference graph, target adjacency or generator metadata is used
at inference or evaluation. The explicit structural parameters define the
condition; each generated proposal is reused for every decoding arm.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from nodefield.generation.score_field import ConditionalNodeFieldGenerator, GraphConditioningBatch
from nodefield.generation.score_field_graph import ConditionalNodeFieldGraphGenerator
from nodefield.reconstruction.score_field_decoder import ConditionalNodeFieldGraphDecoder
from nodefield.reconstruction.direct_graph_decoder import connected_probability_initialization
from nodefield.reconstruction.graph_reencoding import reencode_graph
from nodefield.reconstruction.reencoding import reencode_adjacency
from nodefield.reconstruction.reencoding_cache import IsomorphicEncoderCache
from nodefield.domains.artificial.datasets import generate_cycle_path_star_graph
from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar, ERROR_NAMES


class ParameterVector:
    """Known parameters on training graphs, not a topology lookup at test time."""
    def fit(self, graphs):
        return self

    def transform(self, graphs):
        return np.asarray([g.graph["training_condition"][:4] for g in graphs],dtype=float)


def conditions(protocol):
    if protocol=="simple":
        classes=[ArtificialCondition(c,2,3,1) for c in range(3,9)]
        held={classes[2]}  # intermediate cycle length five entirely absent
    elif protocol=="grid":
        classes=[ArtificialCondition(c,p,r,l) for c,p,r,l in
                 itertools.product((3,4,5,6),(1,2),(2,3),(1,2))]
        held={c for c in classes if sum(c.vector[:4])%4==0}
        # Keep extrema, and only hold out classes having a training class of
        # the same exact node/edge counts to rule out a size-only shortcut.
        lo=min(c.node_count for c in classes);hi=max(c.node_count for c in classes)
        held={c for c in held if c.node_count not in (lo,hi)}
        held={c for c in held if any(d not in held and d.node_count==c.node_count for d in classes)}
    elif protocol=="wide":
        # Pair-balanced fractional factorial: every coordinate has four
        # levels, every pair of levels occurs exactly four times. The fourth
        # coordinate is a cyclic design column, avoiding a 256-class training
        # grid while testing combinations across all levels.
        classes=[ArtificialCondition(i+3,j+1,k+2,(i+j+k)%4+1)
                 for i,j,k in itertools.product(range(4),repeat=3)]
        held={c for c in classes if ((c.cycle_length-3)-(c.path_length-1))%4==1}
        # Exactly four held-out requests per level, and all held-out classes
        # have a training counterpart with the same number of nodes/edges.
        assert len(held)==16
        assert all(any(d not in held and (d.node_count,d.edge_count)==
                           (c.node_count,c.edge_count) for d in classes) for c in held)
    else:
        raise ValueError(protocol)
    return classes,held


def training_graph(condition, rng):
    g=generate_cycle_path_star_graph(*condition.vector[:4],num_cycles=condition.num_cycles,
        n_iterations=condition.n_iterations,node_alphabet_size=3,edge_alphabet_size=1,
        seed=int(rng.integers(0,2**32-1)))
    # Deliberately remove role, template, node-order and generation metadata.
    order=rng.permutation(list(g)).tolist()
    h=nx.Graph(training_condition=condition.vector)
    index={v:i for i,v in enumerate(order)}
    h.add_nodes_from((i,{"label":int(g.nodes[v]["label"])}) for i,v in enumerate(order))
    h.add_edges_from((index[u],index[v],{"label":int(d["label"])}) for u,v,d in g.edges(data=True))
    return h


def request_batch(requests):
    return GraphConditioningBatch(
        graph_embeddings=np.asarray([c.vector[:4] for c in requests],dtype=float),
        node_counts=np.asarray([c.node_count for c in requests]),
        edge_counts=np.asarray([c.edge_count for c in requests]),
    )


def project_labels(probabilities, classes, condition):
    """Maximum-likelihood allocation of requested motif counts to predicted slots."""
    p=np.asarray(probabilities,dtype=float)
    classes=np.asarray(classes,dtype=int)
    slots=np.repeat(np.arange(3),condition.component_counts)
    if p.shape!=(len(slots),len(classes)) or set(classes)!=set(range(9)):
        raise ValueError("Expected all nine predicted labels on the explicit active slots")
    bests=np.stack([np.flatnonzero(classes//3==m)[np.argmax(p[:,classes//3==m],axis=1)]
                    for m in range(3)],axis=1)
    costs=-np.log(np.clip(p[np.arange(len(p))[:,None],bests],1e-12,1))
    row,col=linear_sum_assignment(costs[:,slots])
    result=np.empty(len(p),dtype=int)
    result[row]=classes[bests[row,slots[col]]]
    return result


def typed_graph(a,labels):
    """Single-unit edge categories are implied by endpoint motif labels.
    
    Any cross-motif edges still need to be placed correctly. No topology is
    supplied here: only the type of a present edge is determined.
    """
    g=nx.Graph()
    g.add_nodes_from((i,{"label":int(v)}) for i,v in enumerate(labels))
    g.add_edges_from((int(u),int(v),{"label":int(max(labels[u]//3,labels[v]//3))})
                     for u,v in zip(*np.where(np.triu(a,1))))
    return g


def component_scaffold(probabilities, labels, condition):
    """Fast learned-edge initializer with motif inventory/connectivity constraints.

    For one cycle/path/star unit, use the highest-likelihood connected graph
    with the proper edge count inside each predicted label group. Connect
    the consecutive groups with their highest-probability interface edge.
    Crucially this does not prescribe where cycles, paths, hubs or individual
    rays are realized; a tree of the right size can still have a wrong shape.
    """
    if condition.num_cycles!=1 or condition.n_iterations!=1 or condition.cycle_length<3 or not condition.num_rays or condition.path_length<1:
        raise ValueError("Component-scaffold decoder is for the three present motifs of one unit")
    p=np.asarray(probabilities,dtype=float);groups=np.asarray(labels,dtype=int)//3
    n=condition.node_count
    if p.shape!=(n,n) or tuple(np.bincount(groups,minlength=3))!=condition.component_counts:
        raise ValueError("Probabilities and projected motif counts must align")
    p=.5*(p+p.T)
    a=np.zeros((n,n),dtype=int)
    indices=[np.flatnonzero(groups==m) for m in range(3)]
    for m,idx in enumerate(indices):
        sub=connected_probability_initialization(p[np.ix_(idx,idx)],len(idx)-(m!=0))
        a[np.ix_(idx,idx)]=sub
    for i,j in ((0,1),(1,2)):
        left,right=indices[i],indices[j]
        k,l=np.unravel_index(np.argmax(p[np.ix_(left,right)]),(len(left),len(right)))
        a[left[k],right[l]]=a[right[l],left[k]]=1
    assert np.count_nonzero(np.triu(a,1))==condition.edge_count
    return typed_graph(a,labels)


def node_encoder(gen,graphs):
    field=gen.conditional_node_generator_model
    raw=gen.node_encode(graphs)
    z=np.asarray(raw,dtype=float)
    return field.x_scaler.transform(z.reshape(-1,z.shape[-1])).reshape(z.shape)


def grammar_refine(gen,initial,target,checker,budget,seed,*,weight,projected,directed=False):
    """Same discrete search, with an optional exact class discrepancy."""
    labels=np.asarray([initial.nodes[v]["label"] for v in initial],dtype=int)
    n=len(labels)
    if projected:
        # Only binary adjacency is searched; edge types are decoded from
        # immutable node labels. This avoids independent erroneous edge types.
        a=nx.to_numpy_array(initial,nodelist=list(initial),dtype=int,weight=None)
        def encode(matrices):
            graphs=[typed_graph(b,labels) for b in matrices]
            z=node_encoder(gen,graphs)
            e=np.asarray([[np.sqrt(checker(g)/n)] for g in graphs])
            return z,e
        cache=IsomorphicEncoderCache(encode,node_groups=labels.tolist(),max_entries=512)
        moves=None
        if directed:
            from nodefield.experiments.artificial.artificial_grammar_moves import GrammarDirectedMoves
            moves=GrammarDirectedMoves(labels,checker,typed_graph)
        rep=reencode_adjacency(a,target,cache,condition_target=[0.],condition_weight=weight,moves=moves,
            allow_node_reassignment=True,reassignment_groups=labels.tolist(),max_evaluations=budget,
            max_iterations=30,batch_size=32,neighbors_per_state=32,seed=seed)
        return typed_graph(rep.adjacency,labels),rep,cache.cache_info().encoded
    # Raw learned labels: graph-space search may change edge types but cannot
    # invent absent nodes or alter their labels.
    g,rep=reencode_graph(initial,target,lambda graphs:node_encoder(gen,graphs),
        condition_target=[0.],encode_conditions=lambda graphs:np.asarray([[np.sqrt(checker(g)/n)] for g in graphs]),
        condition_weight=weight,allow_node_reassignment=True,
        preserve_edge_labels=False,extra_edge_attributes=({"label":0},{"label":1},{"label":2}),
        max_evaluations=budget,max_iterations=30,batch_size=32,neighbors_per_state=32,
        encoder_cache_entries=512,seed=seed)
    return g,rep,rep.encoder_cache_info.encoded


def choose_grammar_initializer(raw, projected, scaffold, checker, *, allow_projected_search=True):
    """Choose an initializer by observable grammar error, before refinement.

    Return exact native/projection/scaffold graphs immediately; otherwise
    choose the lower-error refinable initializer, preferring the degree-aware
    projected graph on ties. No refined outcomes are considered.
    """
    for name,graph in (("initial",raw),("projected_initial",projected),("component_initial",scaffold)):
        if checker.error(graph).valid:
            return name,graph
    choices=[("component_directed",scaffold)]
    if allow_projected_search:choices.insert(0,("projected_directed",projected))
    return min(choices,key=lambda item:checker(item[1]))


def adaptive_grammar_refine(gen, raw, projected, scaffold, target, checker, budget, seed):
    """Use the cheap exact test to avoid refinement when already in class."""
    arm,graph=choose_grammar_initializer(raw,projected,scaffold,checker)
    if arm.endswith("initial") or arm=="initial":
        return graph,None,0,arm
    result,rep,encodes=grammar_refine(gen,graph,target,checker,budget,seed,
        weight=1.,projected=True,directed=True)
    return result,rep,encodes,arm


def measure(gen,g,target,checker,*,method,elapsed,physical,report):
    e=checker.error(g)
    graph_valid=g is not None and len(g)==checker.condition.node_count and g.number_of_edges()==checker.condition.edge_count and nx.is_connected(g)
    mse=None
    if graph_valid:
        z=node_encoder(gen,[g])[0]
        d=((z[:,None,:]-target[None,:,:])**2).mean(-1)
        i,j=linear_sum_assignment(d);mse=float(d[i,j].mean())
    return dict(method=method,exact_class=e.valid,error=e.total,errors=dict(zip(ERROR_NAMES,e.vector)),
                valid_graph=bool(graph_valid),motif_counts_correct=(g is not None and
                   tuple(sum(d.get("label") in range(m*3,(m+1)*3) for _,d in g.nodes(data=True)) for m in range(3))==checker.condition.component_counts),
                node_mse=mse,seconds=float(elapsed),physical_encodes=int(physical),
                evaluated=int(report.evaluated) if report is not None else 0,
                nodes=[] if g is None else [[int(v),int(d["label"])] for v,d in g.nodes(data=True)],
                edges=[] if g is None else [[int(u),int(v),int(d["label"])] for u,v,d in g.edges(data=True)])


def run(seed,protocol,output,*,epochs=24,proposal_steps=1200,head_steps=700,
        train_per_class=48,draws=8,budget=192,methods=None,proposal_kind="whole"):
    from nsppk import NodeNSPPK
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    classes,held=conditions(protocol)
    train=[training_graph(c,rng) for c in classes if c not in held for _ in range(train_per_class)]
    rng.shuffle(train)
    requests=[c for c in classes for _ in range(draws)]
    cond=request_batch(requests)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    field=ConditionalNodeFieldGenerator(
        latent_embedding_dimension=48,number_of_transformer_layers=2,
        transformer_attention_head_count=4,transformer_dropout=0.,
        maximum_epochs=epochs,batch_size=32,enable_early_stopping=False,
        restore_best_checkpoint=False,train_on_all_examples=True,
        artifact_root_dir=str(output/"field"/f"{protocol}-{seed}"),verbose=False)
    gen=ConditionalNodeFieldGraphGenerator(graph_vectorizer=ParameterVector(),
        node_graph_vectorizer=NodeNSPPK(radius=1,distance=2,connector=0,nbits=10,dense=False,parallel=False),
        conditional_node_generator_model=field,
        graph_decoder=ConditionalNodeFieldGraphDecoder(verbose=False,n_jobs=1,edge_count_slack_penalty=None,
            adjacency_time_limit_seconds=5),
        use_embedding_svd=True,node_embedding_svd_dimension=32,
        use_feasibility_filtering=False,verbose=False)
    now=time.perf_counter()
    gen.fit(train)
    fit_seconds=time.perf_counter()-now
    print(f"{protocol} seed={seed} field {fit_seconds:.1f}s",flush=True)
    now=time.perf_counter()
    if proposal_kind=="motif":
        from nodefield.experiments.artificial.motif_mixture_proposal import fit_motif_proposal
        proposal,_=fit_motif_proposal(gen,train,components=48,hidden_dim=64,layers=2,heads=4,
            steps=proposal_steps,batch_size=64,seed=seed+200)
    elif proposal_kind=="whole":
        proposal,_=gen.fit_mixture_proposals(train,components=48,hidden_dim=64,layers=2,heads=4,
            steps=proposal_steps,batch_size=64,seed=seed+200)
    else:raise ValueError(proposal_kind)
    print(f"{protocol} seed={seed} {proposal_kind} proposal fitted in {time.perf_counter()-now:.1f}s",flush=True)
    head,_,_=gen.fit_proposal_reconstruction(train,proposal,hidden_dim=48,layers=2,heads=4,
        steps=head_steps,batch_size=64,seed=seed+300)
    proposal_seconds=time.perf_counter()-now
    print(f"{protocol} seed={seed} proposal and topology head {proposal_seconds:.1f}s",flush=True)
    # Predict once, then decode each sample independently to retain failed
    # initializations in the denominator. No fallback using a template.
    batch=field.predict_with_mixture_proposals(cond,proposal,reconstruction_head=head,
        degree_probability_weight=1.,generator=torch.Generator().manual_seed(seed+500))
    initial=[];decode_failures=[]
    from dataclasses import fields
    from nodefield.generation.score_field import GeneratedNodeBatch
    now=time.perf_counter()
    for j,c in enumerate(requests):
        data={}
        for f in fields(batch):
            v=getattr(batch,f.name)
            if isinstance(v,np.ndarray) or isinstance(v,list):
                data[f.name]=v[j:j+1]
            else:data[f.name]=v
        single=GeneratedNodeBatch(**data)
        try:
            g=gen._decode_generated_nodes(single,graph_conditioning=request_batch([c]),
                feasibility_oracle_candidates_per_attempt=0,use_ilp_decoder=True)[0]
        except RuntimeError as exc:
            if not any(token in str(exc).lower() for token in ("feasible","timeouterror","time budget","timed out")):raise
            decode_failures.append({"sample":j,"error":str(exc)})
            g=None
        initial.append(g)
    init_seconds=time.perf_counter()-now
    print(f"{protocol} seed={seed} decoded {len(initial)} proposals in {init_seconds:.1f}s",flush=True)
    labels_class=field.node_label_classes_
    rows=[]
    checkers={c:ArtificialGrammar(c) for c in classes}
    methods=methods or ("initial","raw_feature","raw_grammar","projected_initial","projected_feature","projected_grammar")
    meta=dict(seed=seed,protocol=protocol,proposal_kind=proposal_kind,train_count=len(train),train_per_class=train_per_class,
         classes=[list(c.vector) for c in classes],heldout=[list(c.vector) for c in sorted(held,key=lambda x:x.vector)],
         epochs=epochs,proposal_steps=proposal_steps,head_steps=head_steps,draws=draws,budget=budget,
         fit_seconds=fit_seconds,proposal_seconds=proposal_seconds,initial_seconds=init_seconds,
         methods=list(methods),grammar_weight=1.0,decode_failures=decode_failures,
         training_examples=[dict(condition=list(c.vector),nodes=[[int(v),int(d["label"])] for v,d in g.nodes(data=True)],
             edges=[[int(u),int(v),int(d["label"])] for u,v,d in g.edges(data=True)])
             for c in classes if c not in held for g in [next(z for z in train if z.graph["training_condition"]==c.vector)]])
    dest=output/f"{protocol}-{seed}.json"
    for j,(c,g) in enumerate(zip(requests,initial)):
        checker=checkers[c]
        active=np.flatnonzero(batch.node_presence_mask[j])
        assert len(active)==c.node_count
        target=field.x_scaler.transform(batch.node_embeddings_list[j])
        probs=np.asarray(batch.node_label_probabilities[j])[active]
        assigned=project_labels(probs,labels_class,c)
        if g is not None and set(g)!=set(active):
            raise AssertionError("Decoded graph does not match active slots")
        # Force consistent slot ordering without using any original metadata.
        if g is not None:
            h=nx.Graph()
            h.add_nodes_from((i,{"label":int(g.nodes[v]["label"])}) for i,v in enumerate(active))
            lookup={v:i for i,v in enumerate(active)}
            h.add_edges_from((lookup[u],lookup[v],{"label":int(d["label"])}) for u,v,d in g.edges(data=True))
            g=h
        # A failure of the original ILP remains a failure in raw arms. For
        # the constrained alternative use only predicted pair probabilities.
        if g is None:
            p=np.asarray(batch.edge_probability_matrices[j])[np.ix_(active,active)]
            a=connected_probability_initialization(p,c.edge_count)
        else:a=nx.to_numpy_array(g,nodelist=list(g),dtype=int,weight=None)
        projected=typed_graph(a,assigned)
        p=np.asarray(batch.edge_probability_matrices[j])[np.ix_(active,active)]
        stamp=time.perf_counter()
        scaffold=component_scaffold(p,assigned,c) if any(name.startswith("component") for name in methods) else None
        scaffold_time=time.perf_counter()-stamp
        variants={"initial":(g,0.,0,None),"projected_initial":(projected,0.,0,None),
                  "component_initial":(scaffold,scaffold_time,0,None)}
        for name in methods:
            if name not in variants:
                component=name.startswith("component")
                pg=name.startswith("projected") or component
                start=scaffold if component else projected if pg else g
                weight=1.0 if name.endswith(("grammar","directed")) else 0.
                now=time.perf_counter()
                if start is None:variants[name]=(None,0.,0,None)
                else:
                    if name.endswith("grammar_only"):
                        from nodefield.experiments.artificial.artificial_grammar_moves import repair_grammar_graph
                        refined,rep=repair_grammar_graph(start,checker,typed_graph,budget=budget,seed=seed*1000+j)
                        physical=0
                    else:
                        refined,rep,physical=grammar_refine(gen,start,target,checker,budget,seed*1000+j,weight=weight,projected=pg,directed=name.endswith("directed"))
                    variants[name]=(refined,time.perf_counter()-now,physical,rep)
            result,elapsed,physical,rep=variants[name]
            row=measure(gen,result,target,checker,method=name,elapsed=elapsed,physical=physical,report=rep)
            row.update(seed=seed,protocol=protocol,condition=list(c.vector),heldout=c in held,draw=j%draws,sample=j)
            rows.append(row)
        if (j+1)%10==0 or j+1==len(requests):
            print(f"{protocol} {seed}: {j+1}/{len(requests)} draws",flush=True)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(metadata=meta,rows=rows),separators=(",",":")))
            tmp.replace(dest)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",choices=["simple","grid","wide"],default="simple")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[41,73])
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--proposal-steps",type=int,default=1200)
    p.add_argument("--head-steps",type=int,default=700)
    p.add_argument("--train-per-class",type=int,default=48)
    p.add_argument("--draws",type=int,default=8)
    p.add_argument("--budget",type=int,default=192)
    p.add_argument("--methods",nargs="+")
    p.add_argument("--proposal-kind",choices=["whole","motif"],default="whole")
    a=p.parse_args();torch.set_num_threads(1)
    for seed in a.seeds:
        run(seed,a.protocol,a.output,epochs=a.epochs,proposal_steps=a.proposal_steps,
            head_steps=a.head_steps,train_per_class=a.train_per_class,draws=a.draws,budget=a.budget,methods=a.methods,proposal_kind=a.proposal_kind)


if __name__=="__main__":
    main()
