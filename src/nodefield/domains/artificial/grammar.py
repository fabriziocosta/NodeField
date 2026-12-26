"""Exact, label-aware membership of fixed-parameter cycle/path/star grammars.

The checker never reads graph metadata, role annotations, or node IDs. A
condition specifies one parameter tuple used for every attached unit.
Independent per-unit range draws are not a single fixed tuple.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from numbers import Integral, Real
from math import isfinite

import networkx as nx

MOTIFS = ("cycle", "path", "star")
ERROR_NAMES = ("graph", "node_labels", "edge_labels", "cycle", "path", "star",
               "connections", "exact_topology")


@dataclass(frozen=True)
class ArtificialCondition:
    """Exact parameter class; all structural lengths count added nodes."""
    cycle_length: int
    path_length: int
    num_rays: int
    ray_length: int
    num_cycles: int = 1
    n_iterations: int = 1

    def __post_init__(self):
        for name in ("cycle_length", "path_length", "num_rays", "ray_length", "num_cycles", "n_iterations"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be positive")
        if self.num_cycles and self.cycle_length not in (0,) and self.cycle_length < 3:
            raise ValueError("Cycles require at least three nodes, or zero for an anchor")
        if self.num_cycles > 1 and self.cycle_length == 0:
            raise ValueError("Multiple zero-length cycles are undefined")
        if not (self.num_cycles or self.path_length or self.num_rays):
            raise ValueError("Empty units are not allowed")

    @property
    def vector(self):
        return (self.cycle_length, self.path_length, self.num_rays, self.ray_length,
                self.num_cycles, self.n_iterations)

    @classmethod
    def from_vector(cls, values):
        values = tuple(values)
        if len(values) not in (4, 5, 6) or any(isinstance(v, bool) or not isinstance(v, Real)
                                   or not isfinite(v) or int(v) != v for v in values):
            raise ValueError("Expected four, five or six integer-valued parameters in ArtificialCondition.vector order")
        return cls(*map(int, values))

    @classmethod
    def from_graph_conditioning(cls, conditioning, index=0):
        """Read a NodeField GraphConditioningBatch's explicit parameter row.

        The batch stores node/edge counts separately. Do not pass its
        internally concatenated conditioning array to from_vector, since
        its last two coordinates are counts, not grammar parameters.
        """
        result=cls.from_vector(conditioning.graph_embeddings[index])
        if (conditioning.node_counts[index]!=result.node_count or
                conditioning.edge_counts[index]!=result.edge_count):
            raise ValueError("Requested graph counts disagree with the fixed grammar class")
        return result

    @property
    def units(self):
        return sum(self.num_rays**i for i in range(self.n_iterations))

    @property
    def component_counts(self):
        c = (0 if not self.num_cycles else 1 if self.cycle_length == 0 else
             self.cycle_length + (self.num_cycles - 1) * (self.cycle_length - 2))
        p = self.path_length
        b = (1 + self.num_rays * self.ray_length) if self.num_rays else 0
        return tuple(self.units * x for x in (c, p, b))

    @property
    def node_count(self):
        return sum(self.component_counts)

    @property
    def edge_count(self):
        # Every unit is connected, with one independent cycle per actual ring.
        return self.node_count - 1 + self.units * (self.num_cycles if self.cycle_length else 0)


def _alphabet(size, kind):
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("Alphabet size must be a positive integer")
    if kind not in ("int", "letter") or (kind == "letter" and 3 * size > 26):
        raise ValueError("Unsupported component-specific alphabet")
    return {(i * size + j if kind == "int" else chr(65+i*size+j)): motif
            for i, motif in enumerate(MOTIFS) for j in range(size)}


def _label_motif(value, alphabet):
    if isinstance(value, bool):
        return "unknown"
    try:
        return alphabet.get(value, "unknown")
    except TypeError:
        return "unknown"


def _same_template(a, b):
    return nx.is_isomorphic(a, b,
        node_match=lambda x,y: (x["motif"],x.get("root", False)) == (y["motif"],y.get("root", False)),
        edge_match=lambda x,y: x["motif"] == y["motif"])


def _uniform_unit_templates(condition, limit):
    """Enumerate cycle-fusion choices; anchor 0 is WLOG by ring rotation."""
    c, p, r, l, k, _ = condition.vector
    g = nx.Graph()
    cycles = [(g, [])]
    if k:
        g.add_nodes_from(range(max(1,c)), motif="cycle")
        if c:
            g.add_edges_from(((i,(i+1)%c) for i in range(c)), motif="cycle")
        cycles = [(g,list(range(max(1,c))))]
        for _ in range(1,k):
            nxt = []
            for old, previous in cycles:
                for i in range(c):
                    a,b = previous[i],previous[(i+1)%c]
                    h = old.copy()
                    new = [a,b] + list(range(len(h),len(h)+c-2))
                    h.add_nodes_from(new[2:],motif="cycle")
                    h.add_edges_from(((new[j],new[(j+1)%c]) for j in range(1,c)),motif="cycle")
                    nxt.append((h,new))
                    if len(nxt)>limit:
                        raise ValueError("Fixed grammar fusion enumeration exceeds template limit")
            cycles = nxt
    variants=[]
    for g,_ in cycles:
        current = 0 if k else None
        for _ in range(p):
            node=len(g);g.add_node(node,motif="path")
            if current is not None:g.add_edge(current,node,motif="path")
            current=node
        ends=[]
        if r:
            hub=len(g);g.add_node(hub,motif="star")
            if current is not None:g.add_edge(current,hub,motif="star")
            for _ in range(r):
                current=hub
                for _ in range(l):
                    node=len(g);g.add_node(node,motif="star")
                    g.add_edge(current,node,motif="star");current=node
                ends.append(current)
        g.nodes[0]["root"]=True
        variants.append((g,tuple(ends)))
    return variants


@lru_cache(maxsize=128)
def _templates(condition, limit):
    # A cap protects callers against exponential general grammar enumeration.
    # We never silently approximate the exact zero set.
    if condition.node_count > 512:
        raise ValueError("Exact grammar template supports at most 512 vertices")
    units=_uniform_unit_templates(condition,limit)
    rooted=[]
    for g,_ in units:
        if not any(_same_template(g,h) for h in rooted):rooted.append(g)
    for _ in range(1, condition.n_iterations):
        if not condition.num_rays:break
        result=[]
        attempts=0
        for g,ends in units:
            # Rays are interchangeable, including zero-length rays at the hub.
            for choices in combinations_with_replacement(range(len(rooted)),len(ends)):
                attempts+=1
                if attempts>limit:
                    raise ValueError("Recursive grammar enumeration exceeds template limit")
                h=g.copy()
                for parent,idx in zip(ends,choices):
                    child=rooted[idx]
                    off=len(h)
                    for v,d in child.nodes(data=True):
                        h.add_node(off+v,motif=d["motif"])
                    h.add_edges_from((off+u,off+v,d.copy()) for u,v,d in child.edges(data=True))
                    h.add_edge(parent,off,motif=child.nodes[0]["motif"])
                if not any(_same_template(h,t) for t in result):result.append(h)
        rooted=result
    templates=[]
    for g in rooted:
        g=g.copy()
        for _,d in g.nodes(data=True):d.pop("root",None)
        if not any(_same_template(g,h) for h in templates):templates.append(g)
    return tuple(nx.freeze(g) for g in templates)


def _difference(a,b):
    return sum((a-b).values())+sum((b-a).values())


def _signature(g):
    """Exact-invariant counters provide graded diagnostics before matching."""
    node_counts=Counter(d["motif"] for _,d in g.nodes(data=True))
    edge_counts=Counter((tuple(sorted((g.nodes[u]["motif"],g.nodes[v]["motif"]))),d["motif"])
                        for u,v,d in g.edges(data=True))
    parts={}
    for m in MOTIFS:
        ns=[v for v,d in g.nodes(data=True) if d["motif"]==m]
        sub=g.subgraph(ns)
        degree_hist=Counter(dict(sub.degree()).values())
        components=Counter((len(c),sub.subgraph(c).number_of_edges()-len(c)+1)
                           for c in nx.connected_components(sub))
        # Include interface degree profiles to distinguish attachment at a
        # path endpoint from a spur at an interior node, and hub vs ray.
        interfaces=Counter((sub.degree(v),tuple(sorted(Counter(
            g.nodes[w]["motif"] for w in g.neighbors(v) if g.nodes[w]["motif"]!=m
        ).items()))) for v in ns)
        parts[m]=(degree_hist,components,interfaces)
    cross_counts=Counter()
    for k,v in edge_counts.items():
        if k[0][0]!=k[0][1]:cross_counts[k]=v
    return node_counts, edge_counts, parts, cross_counts


@dataclass(frozen=True)
class GrammarError:
    """Integer discrepancies; zero iff the exact fixed parameter class matches."""
    graph: int
    node_labels: int
    edge_labels: int
    cycle: int
    path: int
    star: int
    connections: int
    exact_topology: int

    @property
    def vector(self):
        return tuple(getattr(self,n) for n in ERROR_NAMES)

    @property
    def total(self):
        return sum(self.vector)

    @property
    def valid(self):
        return self.total==0


class ArtificialGrammar:
    """Check a fixed requested class using component-specific label alphabets.

    Node and edge labels are read, never inferred from generation metadata.
    Every allowable within-motif label is accepted. The type of every edge,
    including a link between motifs, is checked. For fused or recursive
    variants the checker enumerates the distinct possible colored skeletons
    exactly within a stated cap, otherwise raises rather than falsely accepts.
    """
    def __init__(self, condition: ArtificialCondition, *, node_alphabet_size=3,
                 edge_alphabet_size=1, node_alphabet_kind="int", edge_alphabet_kind="int",
                 template_limit=10000):
        if not isinstance(condition,ArtificialCondition):
            raise TypeError("condition must be ArtificialCondition")
        self.condition=condition
        self.node_alphabet=_alphabet(node_alphabet_size,node_alphabet_kind)
        self.edge_alphabet=_alphabet(edge_alphabet_size,edge_alphabet_kind)
        self.templates=_templates(condition,int(template_limit))
        self.signatures=tuple(_signature(g) for g in self.templates)

    def error(self, graph):
        if graph is None or len(graph)==0:
            return GrammarError(self.condition.node_count+self.condition.edge_count+1,0,0,
                                *self.condition.component_counts,0,0)
        if graph.is_directed() or graph.is_multigraph():
            return GrammarError(1,0,0,0,0,0,0,1)
        base=(abs(len(graph)-self.condition.node_count)
              +abs(graph.number_of_edges()-self.condition.edge_count)
              +max(0,nx.number_connected_components(graph)-1)+nx.number_of_selfloops(graph))
        g=nx.Graph()
        g.add_nodes_from((v,{"motif":_label_motif(d.get("label"),self.node_alphabet)})
                         for v,d in graph.nodes(data=True))
        g.add_edges_from((u,v,{"motif":_label_motif(d.get("label"),self.edge_alphabet)})
                         for u,v,d in graph.edges(data=True) if u!=v)
        bad_nodes=sum(d["motif"]=="unknown" for _,d in g.nodes(data=True))
        bad_edges=sum(d["motif"]=="unknown" for _,_,d in g.edges(data=True))
        counts,edges,parts,cross=_signature(g)
        best=None
        for template,(tc,te,tp,tx) in zip(self.templates,self.signatures):
            motif_errors=[]
            for m in MOTIFS:
                mismatch=abs(counts[m]-tc[m])
                mismatch+=sum(_difference(a,b) for a,b in zip(parts[m],tp[m]))
                motif_errors.append(mismatch)
            # Count typed-edge mismatch also for same-motif edges, so a
            # chemically/structurally correct topology with wrong labels fails.
            edge_error=bad_edges+_difference(edges,te)
            connection_error=_difference(cross,tx)
            preliminary=GrammarError(base,bad_nodes,edge_error,*motif_errors,connection_error,0)
            exact=0
            if preliminary.total==0:
                exact=int(not _same_template(g,template))
            result=GrammarError(*preliminary.vector[:-1],exact)
            if best is None or result.total<best.total:best=result
            if best.valid:break
        return best

    def __call__(self, graph):
        return self.error(graph).total
