"""Graded counterexamples for artificial conditioning experiments."""
from math import floor, isfinite
import networkx as nx
import numpy as np

from nodefield.training.prepare import Corpus
from nodefield.domains.artificial.component_quality import observe_artificial_components


DEFAULT_PERTURBATIONS = ("edge_swap", "node_delete")
RANDOM_PERTURBATIONS = ("edge_relocate", "node_label_swap", "edge_label_change")
_ALLOWED_PERTURBATIONS = frozenset(DEFAULT_PERTURBATIONS + RANDOM_PERTURBATIONS)


def _validate_moves(perturbations, max_swap_distance):
    moves=tuple(perturbations)
    if not moves or not set(moves)<=_ALLOWED_PERTURBATIONS:
        raise ValueError(f"Select perturbations from {sorted(_ALLOWED_PERTURBATIONS)}")
    if type(max_swap_distance) is not int or max_swap_distance<1:
        raise ValueError("max_swap_distance must be a positive integer")
    return moves


def _swap_local_edges(g, rng, max_distance):
    """Exchange endpoints of two disjoint edges, locally and without disconnecting.

    Both new edges must join vertices at distance <= max_distance in the
    graph before the edit. Bond labels travel with their original edges.
    """
    edges=list(g.edges())
    distances=dict(nx.all_pairs_shortest_path_length(g,cutoff=max_distance))
    for i in rng.permutation(len(edges)):
        a,b=edges[i]
        for j in rng.permutation(len(edges)):
            if i==j:
                continue
            c,d=edges[j]
            if len({a,b,c,d})!=4:
                continue
            if rng.integers(2):
                c,d=d,c
            for u,v in ((c,d),(d,c)):
                if v not in distances[a] or b not in distances[u]:
                    continue
                if g.has_edge(a,v) or g.has_edge(u,b):
                    continue
                left,right=dict(g.edges[a,b]),dict(g.edges[c,d])
                g.remove_edges_from(((a,b),(c,d)))
                g.add_edge(a,v,**left);g.add_edge(u,b,**right)
                if nx.is_connected(g):
                    return True
                g.remove_edges_from(((a,v),(u,b)))
                g.add_edge(a,b,**left);g.add_edge(c,d,**right)
    return False


def _delete_connected_node(g,rng):
    """Remove one non-articulation vertex and all of its incident edges."""
    if len(g)<=2:
        return False
    articulation=set(nx.articulation_points(g))
    candidates=[v for v in g if v not in articulation]
    if not candidates:
        return False
    g.remove_node(candidates[int(rng.integers(len(candidates)))])
    return True


def degrade_graph(graph, rng, edits=2, *, perturbations=DEFAULT_PERTURBATIONS,
                  max_swap_distance=4):
    """Apply connected graph perturbations; retain genuine node/edge labels.

    Endpoint exchange preserves node count, edge count and degree sequence.
    Node deletion changes inventory, but never disconnects the graph or
    leaves fewer than two vertices. Each of 1–edits attempts is stochastic.
    """
    moves=_validate_moves(perturbations,max_swap_distance)
    g=graph.copy()
    g.graph.clear()
    for _ in range(edits):
        edges=list(g.edges())
        nodes=list(g)
        if not edges:
            break
        move=moves[int(rng.integers(len(moves)))]
        if move=="edge_swap":
            _swap_local_edges(g,rng,max_swap_distance)
        elif move=="node_delete":
            _delete_connected_node(g,rng)
        elif move=="edge_relocate" and len(edges)>1:
            i=int(rng.integers(len(edges)));u,v=edges[i]
            attrs=dict(g.edges[u,v])
            for _ in range(20):
                w=nodes[int(rng.integers(len(nodes)))]
                if w in (u,v) or g.has_edge(u,w):
                    continue
                g.remove_edge(u,v);g.add_edge(u,w,**attrs)
                if nx.is_connected(g):
                    break
                g.remove_edge(u,w);g.add_edge(u,v,**attrs)
        elif move=="node_label_swap" and len(nodes)>1:
            i,j=rng.choice(len(nodes),2,replace=False);u,v=nodes[i],nodes[j]
            g.nodes[u]["label"],g.nodes[v]["label"]=g.nodes[v]["label"],g.nodes[u]["label"]
        elif move=="edge_label_change" or (move=="edge_relocate" and len(edges)==1
                and "edge_label_change" in moves):
            u,v=edges[int(rng.integers(len(edges)))]
            g.edges[u,v]["label"]=(int(g.edges[u,v]["label"])+int(rng.integers(1,3)))%3
    return g


def _counterexample(g,rng,max_edits,perturbations,max_swap_distance):
    original=observe_artificial_components(g).vector()
    changed=None
    for _ in range(8):
        h=degrade_graph(g,rng,int(rng.integers(1,max_edits+1)),
                        perturbations=perturbations,max_swap_distance=max_swap_distance)
        if not np.allclose(observe_artificial_components(h).vector(),original):
            return h
        # Graph metadata alone is not a structural change.
        if (set(g)!=set(h) or set(map(frozenset,g.edges()))!=set(map(frozenset,h.edges()))
                or dict(g.nodes(data=True))!=dict(h.nodes(data=True))
                or any(g.edges[u,v]!=d for u,v,d in h.edges(data=True) if g.has_edge(u,v))):
            changed=h
    # A label corruption is only permitted when explicitly selected.
    if "edge_label_change" in perturbations:
        for u,v,d in g.edges(data=True):
            if g.nodes[u]["label"]//3==g.nodes[v]["label"]//3:
                h=g.copy();h.graph.clear()
                h.edges[u,v]["label"]=(int(d["label"])+1)%3
                return h
    if changed is not None:
        return changed
    raise ValueError("No selected perturbation could change a training graph; choose another move or distance")


def augmented_artificial_corpus(corpus, *, degraded_to_pristine=None, degraded_fraction=None,
                                max_edits=3, seed=914, perturbations=DEFAULT_PERTURBATIONS,
                                max_swap_distance=4, exclude_heldout_base=True):
    """Return repeatable mixed training stream; leave validation/test real.

    The original corpus is retained separately by callers for positive-support
    fitting. No requested metadata is copied to a degraded graph.
    In a condition-disjoint split, reject perturbations whose measured base
    parameters equal a reserved validation/test combination. This depends
    only on the predefined split, not on held-out graph instances.
    """
    if degraded_to_pristine is not None and degraded_fraction is not None:
        raise ValueError("Specify either the degraded-to-pristine ratio or fraction")
    if degraded_to_pristine is None:
        fraction=.25 if degraded_fraction is None else degraded_fraction
        if not 0<=fraction<1:
            raise ValueError("Invalid degraded fraction")
        ratio=fraction/(1-fraction)
    else:
        ratio=float(degraded_to_pristine)
    if not isfinite(ratio) or ratio<0 or type(max_edits) is not int or max_edits<1:
        raise ValueError("Invalid negative-example schedule")
    if corpus.provenance["condition_width"] not in (4,5):
        raise ValueError("Quality conditioning currently supports one-unit grammars")
    moves=_validate_moves(perturbations,max_swap_distance)
    width=corpus.provenance["condition_width"]
    forbidden=set()
    if exclude_heldout_base and corpus.provenance.get("split")=="condition-disjoint":
        forbidden.update(map(tuple,corpus.provenance.get("validation_classes",())))
        forbidden.update(map(tuple,corpus.provenance.get("heldout_classes",())))
    degraded_fraction=ratio/(1+ratio)
    def train():
        rng=np.random.default_rng(seed)
        n=0;added=0
        for g in corpus.train():
            yield g
            n+=1
            target=floor(n*ratio+1e-9)
            while added<target:
                for _ in range(64):
                    candidate=_counterexample(g,rng,max_edits,moves,max_swap_distance)
                    if not forbidden or tuple(observe_artificial_components(candidate).vector(width)[:width]) not in forbidden:
                        break
                else:
                    raise ValueError("Could not perturb without entering a reserved condition class")
                yield candidate
                added+=1
    count=corpus.provenance["train_count"]
    negative=floor(count*ratio+1e-9)
    provenance=dict(corpus.provenance,train_count=count+negative,real_train_count=count,
                    degraded_train_count=negative,degraded_fraction=degraded_fraction,
                    degraded_to_pristine=ratio,
                    quality_conditioning=True,quality_max_edits=max_edits,
                    quality_perturbations=list(moves),quality_max_swap_distance=max_swap_distance,
                    quality_exclude_heldout_base=bool(exclude_heldout_base and forbidden))
    return Corpus(train,corpus.heldout,provenance,corpus.validation)


def fit_artificial_parameter_condition(provider, *, positive_corpus, max_examples=None, workers=1, verbose=0):
    """Prepare the learning-only condition measurement on pristine examples."""
    from itertools import islice
    from nodefield.domains.artificial.component_quality import artificial_parameter_support
    count=positive_corpus.provenance["train_count"]
    total=count if max_examples is None else min(count,max_examples)
    positive=islice(positive_corpus.train(),total)
    provider.support=artificial_parameter_support(provider.parameter_width,workers=workers).fit(
        positive,verbose=verbose,total=total)
    return provider
