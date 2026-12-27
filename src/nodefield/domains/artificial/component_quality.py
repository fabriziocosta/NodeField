"""Independent graded observations of cycle/path/branch structures.

The same artificial label families used by the exact grammar identify parts;
no generation metadata, reference graph or requested parameters are read.
The observed parameters and intrinsic shape qualities describe what exists.
A separate request-relative score measures deviations from a desired shape.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .grammar import ArtificialCondition, _alphabet, _label_motif

QUALITY_NAMES = ("cycle_quality", "path_quality", "branch_quality")


def _uniformity(values):
    """One minus Shannon entropy of the empirical length distribution."""
    values = np.asarray(values)
    if len(values) <= 1:
        return 1.
    _, counts = np.unique(values, return_counts=True)
    p = counts/len(values)
    return float(np.clip(1. + np.sum(p*np.log(p))/np.log(len(values)), 0., 1.))


def _mean(values):
    return float(np.mean(values)) if len(values) else 0.


def _path_quality(g):
    if not len(g):
        return 0.
    if len(g)==1:
        return 1.
    excess=sum(max(0,d-2) for _,d in g.degree())
    cycles=g.number_of_edges()-len(g)+nx.number_connected_components(g)
    return 1./(1.+excess+max(0,cycles)+max(0,nx.number_connected_components(g)-1))


def _cycle_component(g):
    # Minimum cycle basis yields the lengths of elementary fused rings, not
    # a DFS-dependent long perimeter. Length multiset is invariant under
    # node renumbering (ties can change which cycles achieve it).
    if len(g)==1:
        return [0],1.
    lengths=[len(c) for c in nx.minimum_cycle_basis(g)]
    if not lengths:
        return [],0.
    bridges=list(nx.bridges(g))
    expected=2+sum(max(0,n-2) for n in lengths)
    # An ordinary chain of edge-fused rings has no bridges and the union
    # contains 2 + sum(cycle_length - 2) nodes.
    deviation=abs(len(g)-expected)
    quality=1./(1.+len(bridges)+deviation)
    return lengths,quality


def _star_component(g, anchors=()):
    if len(g)<2:
        return 0,[],0.
    anchors=set(anchors)
    maximum=max(d for _,d in g.degree())
    best=None
    for hub,degree in g.degree():
        if anchors and hub not in anchors:
            continue
        if not anchors and degree!=maximum:
            continue
        h=g.copy();h.remove_node(hub)
        lengths=[];penalty=float(max(0,len(anchors)-1))
        for vertices in nx.connected_components(h):
            arm=h.subgraph(vertices)
            lengths.append(len(arm))
            attachments=[v for v in vertices if g.has_edge(hub,v)]
            penalty+=abs(len(attachments)-1)
            penalty+=sum(max(0,d-2) for _,d in arm.degree())
            penalty+=max(0,arm.number_of_edges()-len(arm)+1)
            if len(attachments)==1:
                penalty+=max(0,arm.degree(attachments[0])-1)
        # Disconnected rays or non-path arms are not a well-formed star.
        quality=_uniformity(lengths)/(1.+penalty+abs(degree-len(lengths)))
        # Resolve symmetric hubs by observable measurements, not node order.
        key=(quality,-float(np.std(lengths)) if lengths else 0.,tuple(sorted(lengths)))
        if best is None or key>best[0]:
            best=(key,degree,lengths,quality)
    return best[1:]


@dataclass(frozen=True)
class ArtificialComponentObservation:
    cycle_lengths: tuple
    path_lengths: tuple
    branch_counts: tuple
    arm_lengths: tuple
    num_cycles: int
    cycle_quality: float
    path_quality: float
    branch_quality: float

    def vector(self, parameter_width=5):
        if parameter_width not in (4,5):
            raise ValueError("Graded observation supports one-unit four/five-parameter grammars")
        base=(_mean(self.cycle_lengths),_mean(self.path_lengths),
              _mean(self.branch_counts),_mean(self.arm_lengths),float(self.num_cycles))
        return np.asarray((*base[:parameter_width],self.cycle_quality,
                           self.path_quality,self.branch_quality),dtype=np.float32)


def observe_artificial_components(graph):
    """Measure intrinsic component parameters and shape qualities in [0,1]."""
    if graph is None or not len(graph) or graph.is_directed() or graph.is_multigraph():
        return ArtificialComponentObservation((),(),(),(),0,0.,0.,0.)
    alphabet=_alphabet(3,"int")
    role={v:_label_motif(d.get("label"),alphabet) for v,d in graph.nodes(data=True)}
    parts={name:graph.subgraph([v for v in graph if role[v]==name])
           for name in ("cycle","path","star")}
    cycle_lengths=[];cycle_scores=[]
    for nodes in nx.connected_components(parts["cycle"]):
        lengths,score=_cycle_component(parts["cycle"].subgraph(nodes))
        cycle_lengths.extend(lengths);cycle_scores.append(score)
    path_lengths=[];path_scores=[]
    for nodes in nx.connected_components(parts["path"]):
        part=parts["path"].subgraph(nodes)
        path_lengths.append(len(part));path_scores.append(_path_quality(part))
    branch_counts=[];arm_lengths=[];branch_scores=[]
    for nodes in nx.connected_components(parts["star"]):
        anchors=[v for v in nodes if any(role[w]!="star" for w in graph.neighbors(v))]
        count,lengths,score=_star_component(parts["star"].subgraph(nodes),anchors=anchors)
        branch_counts.append(count);arm_lengths.extend(lengths);branch_scores.append(score)
    # In the one-unit grammar each role is one connected component.
    cyq=_mean(cycle_scores)*_uniformity(cycle_lengths)/max(1,len(cycle_scores))
    paq=_mean(path_scores)*_uniformity(path_lengths)/max(1,len(path_scores))
    brq=_mean(branch_scores)*_uniformity(branch_counts)/max(1,len(branch_scores))
    # Avoid rewarding wrong edge types even if the induced topology is good.
    edge_alphabet=_alphabet(1,"int")
    qualities=[cyq,paq,brq]
    for i,name in enumerate(parts):
        internal=list(parts[name].edges(data=True))
        bad=sum(_label_motif(d.get("label"),edge_alphabet)!=name for _,_,d in internal)
        qualities[i]/=1.+bad
    # Check interfaces as part of shape quality, independently of the request.
    # Adjacent existing roles should have a single cross-edge of the later role
    # type. Path interfaces must use endpoints, not internal vertices.
    names=tuple(parts)
    present=[name for name in names if len(parts[name])]
    expected={frozenset(pair) for pair in zip(present,present[1:])}
    seen={}
    for u,v,d in graph.edges(data=True):
        ru,rv=role[u],role[v]
        if ru==rv:
            continue
        pair=frozenset((ru,rv));seen[pair]=seen.get(pair,0)+1
        later=max((ru,rv),key=lambda r:names.index(r) if r in names else -1)
        mismatch=int(pair not in expected or _label_motif(d.get("label"),edge_alphabet)!=later)
        for w,r in ((u,ru),(v,rv)):
            if r in names:
                penalty=mismatch+int(r=="path" and parts["path"].degree(w)>1)
                qualities[names.index(r)]/=1.+penalty
    for pair in expected:
        count=seen.get(pair,0)
        for name in pair:
            qualities[names.index(name)]/=1.+abs(count-1)
    return ArtificialComponentObservation(tuple(cycle_lengths),tuple(path_lengths),tuple(branch_counts),
        tuple(arm_lengths),len(cycle_lengths),*map(float,qualities))


def ideal_artificial_condition(parameters):
    """Append requested perfect component qualities to a standard condition."""
    q=np.asarray(parameters,dtype=np.float32)
    if q.shape not in ((4,),(5,)):
        raise ValueError("Expected four or five one-unit structural parameters")
    c=ArtificialCondition.from_vector(q)
    return np.r_[q,[float(bool(c.num_cycles)),float(bool(c.path_length)),
                     float(bool(c.num_rays))]].astype(np.float32)


def component_quality_against_request(graph, parameters):
    """Target-relative scores: penalize each count and each length deviation.

    Shape quality and entropy are intrinsic. Deviations from a requested
    target are scored separately, so the achieved vector remains a function
    of the graph rather than the requested hypothesis.
    """
    c=ArtificialCondition.from_vector(parameters)
    o=observe_artificial_components(graph)
    def error(values,target):
        return sum(abs(v-target) for v in values)
    cycle_cost=abs(o.num_cycles-c.num_cycles)+error(o.cycle_lengths,c.cycle_length)
    path_cost=error(o.path_lengths,c.path_length)+abs(len(o.path_lengths)-int(bool(c.path_length)))
    branch_cost=error(o.branch_counts,c.num_rays)+error(o.arm_lengths,c.ray_length)
    branch_cost+=abs(len(o.branch_counts)-int(bool(c.num_rays)))
    # Absent requested components are correct iff absent in the actual graph.
    return np.array([
        o.cycle_quality/(1.+cycle_cost) if c.num_cycles else float(not o.cycle_lengths),
        o.path_quality/(1.+path_cost) if c.path_length else float(not o.path_lengths),
        o.branch_quality/(1.+branch_cost) if c.num_rays else float(not o.branch_counts),
    ],dtype=np.float32)


class ArtificialComponentCondition:
    """Observed augmented condition provider; suitable for GraphAdapter."""
    observed=True
    additive_nsppk=False

    def __init__(self, parameter_width=5):
        if parameter_width not in (4,5):
            raise ValueError("Graded artificial conditions support four/five parameters")
        self.parameter_width=parameter_width

    def fit(self, graphs):
        return self

    def feedback_scale(self,q):
        q=np.asarray(q,dtype=float)
        return np.r_[np.maximum(1.,np.abs(q[:self.parameter_width])),np.ones(3)]

    def transform(self, graphs):
        return np.stack([observe_artificial_components(g).vector(self.parameter_width) for g in graphs])


def graded_artificial_error(conditions, graphs):
    """Independent residual between requested and observed graded states."""
    conditions=np.asarray(conditions,dtype=np.float32)
    width=conditions.shape[1]-3
    actual=ArtificialComponentCondition(width).transform(graphs)
    # Relative parameter error and component-quality penalty contribute
    # comparably despite different numerical units.
    param=np.mean(((actual[:,:width]-conditions[:,:width])/
                   np.maximum(1.,conditions[:,:width]))**2,axis=1)
    quality=np.mean((actual[:,width:]-conditions[:,width:])**2,axis=1)
    return param+quality


def artificial_parameter_support(parameter_width=5, *, workers=1):
    """Separate learned support for each structural parameter; no equality test."""
    from abstractgraph.operators import cycle,compose,neighborhood,degree
    from nodefield.representation.graph_support import (
        ParameterQualityEstimator,FeasibilityDecomposition,component_pair_decompositions,
        bridge_stem_decomposition,cycle_system_decomposition,minimum_cycle_decomposition)
    specs=[*component_pair_decompositions(),
           FeasibilityDecomposition("cycle_fragments",minimum_cycle_decomposition,hash_mode="canonical"),
           FeasibilityDecomposition("stem_fragments",bridge_stem_decomposition,hash_mode="canonical"),
           FeasibilityDecomposition("junction_neighborhoods",
                compose(neighborhood(radius=1),degree(value=(3,2**31-1)))),
           FeasibilityDecomposition("cycle_systems",cycle_system_decomposition,hash_mode="canonical")]
    groups={
        "cycle_length":("cycle_fragments","connected_cycle_pairs"),
        "path_length":("stem_fragments",),
        "branch_count":("junction_neighborhoods",),
        "branch_length":("terminal_arm_pairs",),
    }
    if parameter_width==5:
        groups["cycle_count"]=("cycle_systems","connected_cycle_pairs")
    return ParameterQualityEstimator(specs,groups,unlabeled=True,workers=workers)


class ArtificialParameterQualityCondition:
    """Observed parameters plus one learned support quality per coordinate.

    The estimator is fitted explicitly on correct examples before this
    condition provider is fitted on the mixed corpus. Intrinsic shape quality
    optionally gates support, because absence of a fragment is not evidence
    that an absent or malformed component is well formed.
    """
    observed=True
    additive_nsppk=False

    def __init__(self,parameter_width=5,*,support=None,shape_gate=True):
        if parameter_width not in (4,5):
            raise ValueError("Expected four or five parameters")
        self.parameter_width=parameter_width
        self.support=support
        self.shape_gate=shape_gate

    def fit(self,graphs):
        if self.support is None or self.support.estimator is None:
            raise ValueError("Fit parameter support on pristine training graphs before mixing counterexamples")
        return self

    def transform(self,graphs):
        graphs=list(graphs)
        if not graphs:
            return np.empty((0,2*self.parameter_width),dtype=np.float32)
        rows=ArtificialComponentCondition(self.parameter_width).transform(graphs)
        # Compute support for nonempty graphs only; a missing graph has zero quality.
        valid=[i for i,g in enumerate(graphs) if g is not None and len(g)]
        quality=np.zeros((len(graphs),self.parameter_width),dtype=np.float32)
        if valid:
            quality[valid]=self.support.predict([graphs[i] for i in valid])
        if self.shape_gate:
            intrinsic=rows[:,self.parameter_width:]
            # Number and length are distinct: a hub can have the correct
            # number of arms even when their lengths have high entropy.
            gate=np.column_stack([intrinsic[:,0],intrinsic[:,1],
                                  rows[:,2]>0,intrinsic[:,2]]+
                                 ([rows[:,4]>0] if self.parameter_width==5 else []))
            quality*=gate
        return np.column_stack([rows[:,:self.parameter_width],quality]).astype(np.float32)

    def feedback_scale(self,q):
        q=np.asarray(q,dtype=float)
        return np.r_[np.maximum(1.,np.abs(q[:self.parameter_width])),np.ones(self.parameter_width)]

    def error(self,conditions,graphs):
        """Independent measured parameter/support residual for experimental learning."""
        q=np.asarray(conditions,dtype=np.float32)
        actual=self.transform(graphs)
        d=self.parameter_width
        if q.shape!=actual.shape:
            raise ValueError("Requested and measured parameter quality vectors must align")
        return (np.mean(((actual[:,:d]-q[:,:d])/np.maximum(1.,np.abs(q[:,:d])))**2,axis=1)
                +np.mean((actual[:,d:]-q[:,d:])**2,axis=1))


def ideal_parameter_quality(parameters):
    """Request perfect support/shape quality for each present parameter."""
    q=np.asarray(parameters,dtype=np.float32)
    intrinsic=ideal_artificial_condition(q)
    index=[0,1,2,2]+([0] if len(q)==5 else [])
    return np.r_[q,intrinsic[len(q):][index]].astype(np.float32)
