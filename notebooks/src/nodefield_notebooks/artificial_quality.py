"""Graded counterexamples for artificial conditioning experiments."""
from dataclasses import replace
from math import floor, isfinite
import networkx as nx
import numpy as np

from nodefield.training.prepare import Corpus
from nodefield.domains.artificial.component_quality import observe_artificial_components


def degrade_graph(graph, rng, edits=2):
    """Connected graph perturbations with different severities; retain actual labels."""
    g=graph.copy()
    g.graph.clear()
    for _ in range(edits):
        edges=list(g.edges())
        nodes=list(g)
        if not edges:
            break
        move=int(rng.integers(3))
        if move==0 and len(edges)>1:
            # Reassign one bond endpoint while keeping size and edge count.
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
        elif move==1 and len(nodes)>1:
            i,j=rng.choice(len(nodes),2,replace=False);u,v=nodes[i],nodes[j]
            g.nodes[u]["label"],g.nodes[v]["label"]=g.nodes[v]["label"],g.nodes[u]["label"]
        else:
            u,v=edges[int(rng.integers(len(edges)))]
            g.edges[u,v]["label"]=(int(g.edges[u,v]["label"])+int(rng.integers(1,3)))%3
    return g


def _counterexample(g,rng,max_edits):
    original=observe_artificial_components(g).vector()
    for _ in range(8):
        h=degrade_graph(g,rng,int(rng.integers(1,max_edits+1)))
        if not np.allclose(observe_artificial_components(h).vector(),original):
            return h
    # The topology edit may preserve the measured state. An internal wrong
    # edge type is a guaranteed graded corruption of a nontrivial component.
    for u,v,d in g.edges(data=True):
        if g.nodes[u]["label"]//3==g.nodes[v]["label"]//3:
            h=g.copy();h.graph.clear()
            h.edges[u,v]["label"]=(int(d["label"])+1)%3
            return h
    return h


def augmented_artificial_corpus(corpus, *, degraded_to_pristine=None, degraded_fraction=None, max_edits=3, seed=914):
    """Return repeatable mixed training stream; leave validation/test real.

    The original corpus is retained separately by callers for positive-support
    fitting. No requested metadata is copied to a degraded graph.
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
    degraded_fraction=ratio/(1+ratio)
    def train():
        rng=np.random.default_rng(seed)
        n=0;added=0
        for g in corpus.train():
            yield g
            n+=1
            target=floor(n*ratio+1e-9)
            while added<target:
                yield _counterexample(g,rng,max_edits)
                added+=1
    count=corpus.provenance["train_count"]
    negative=floor(count*ratio+1e-9)
    provenance=dict(corpus.provenance,train_count=count+negative,real_train_count=count,
                    degraded_train_count=negative,degraded_fraction=degraded_fraction,
                    degraded_to_pristine=ratio,
                    quality_conditioning=True,quality_max_edits=max_edits)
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
