"""Exact reductions for molecular AbstractGraph forbidden-feature counts.

The fitted feature-cannot-exist estimator computes a graph-level CSR row by
building a base-node by feature matrix, summing that matrix over nodes, then
taking its dot product with a fitted forbidden-feature mask.  For scalar
unit-valued attributes (the ordinary typed molecular graphs), distributivity
lets us count the contribution of each interpretation node directly: its
mapped base-node population times the forbidden status of its label.

The decomposition, label hash, learned forbidden masks, and base bias/degree
columns remain unchanged.  Fall back to the installed estimator for any
unknown estimator/decomposition output convention rather than change the
meaning of feasibility.
"""
from __future__ import annotations

from functools import lru_cache
from collections import defaultdict
import numpy as np


def forbidden_count_direct(graph, estimator):
    """One exact scalar forbidden-feature count; None requests the fallback."""
    from abstractgraph.graphs import AbstractGraph, get_mapped_subgraph
    from abstractgraph.labels import graph_hash_label_function_factory

    nbits = int(estimator.nbits)
    forbidden = estimator.cannot_exist_features_vec
    if forbidden is None or np.shape(forbidden) != (2**nbits,):
        return None
    # Match AbstractGraphTransformer._process_graph and vectorize().
    label = graph_hash_label_function_factory(nbits=nbits, hash_mode="fast")
    ag = AbstractGraph(graph=graph, label_function=label)
    ag.create_default_interpretation_node()
    if estimator.decomposition_function is not None:
        ag = estimator.decomposition_function(ag)
    ag.label_function = label
    ag.apply_label_function()
    ag.apply_attribute_function()

    base = set(ag.base_graph)
    count = len(base) * int(forbidden[0])
    if forbidden[1]:
        count += sum(dict(ag.base_graph.degree()).values())
    for _, data in ag.interpretation_graph.nodes(data=True):
        # The old matrix has attribute_dim * 2**nbits columns; fitted
        # molecular estimators use unit scalar attributes.  Other attributes
        # deliberately retain the original general implementation.
        value = data.get("attribute", None)
        attr = np.asarray(1.0 if value is None else value, dtype=float)
        if attr.ndim > 1 or attr.size != 1 or attr.item() not in (0.0, 1.0):
            return None
        bucket = data.get("label")
        mapped = get_mapped_subgraph(data)
        if bucket is None or mapped is None:
            continue
        try:
            bucket = int(bucket)
        except (TypeError, ValueError):
            continue
        # Vectorizer overwrites the first two columns with bias and degree.
        if 2 <= bucket < len(forbidden) and forbidden[bucket] and attr.item():
            count += sum(node in base for node in mapped.nodes())
    return count



@lru_cache(maxsize=65536)
def _cached_value(value):
    from abstractgraph.hashing import hash_value
    return hash_value(value)


def _cached_hash_set(values):
    # Exact multiset semantics of abstractgraph.hashing.hash_set.
    return _cached_value(tuple(sorted(_cached_value(v) for v in values)))


@lru_cache(maxsize=65536)
def _cached_bounded(payload, nbits):
    from abstractgraph.hashing import hash_bounded
    return hash_bounded(payload, nbits=nbits)


def _induced_fast_label(graph, nodes, nbits, neutral=None):
    """The installed fast graph hash, without making an induced Graph copy."""
    labels=graph.nodes
    def label(u):
        return neutral if neutral is not None else labels[u]["label"]
    def edge_label(data):
        return neutral if neutral is not None else data["label"]
    node_signatures=[];edge_signatures=[]
    for u in nodes:
        payloads=[]
        for v,data in graph.adj[u].items():
            if v not in nodes:continue
            el=edge_label(data)
            payloads.append(("undirected",label(v),el))
            if u<v:
                ends=tuple(sorted((label(u),label(v))))
                edge_signatures.append(("undirected_edge",ends,el))
        node_signatures.append((label(u),tuple(sorted(payloads))))
    payload=("graph_hash_fast","undirected",len(nodes),len(edge_signatures),
             _cached_hash_set(node_signatures),_cached_hash_set(edge_signatures))
    return _cached_bounded(payload,nbits)


def _curry_params(func, operator):
    if getattr(func,"func",None) is not getattr(operator,"func",operator) or getattr(func,"args",()):
        return None
    return dict(getattr(func,"keywords",{}))


def _neighborhood_spec(func):
    from abstractgraph import operators as op
    params=_curry_params(func,op.neighborhood)
    if params is None or set(params)-{"radius","direction"} or params.get("direction","out") not in ("out","in","weak","both"):
        return None
    r=params.get("radius",(0,1))
    if isinstance(r,int):lo=hi=r
    elif isinstance(r,(tuple,list)) and len(r)==2 and all(isinstance(x,int) for x in r):lo,hi=min(r),max(r)
    else:return None
    if lo<0:return None
    return (lo,hi)


def _operator_spec(func):
    """Recognize only the fitted demo stack's concrete operator compositions."""
    from abstractgraph import operators as op
    r=_neighborhood_spec(func)
    if r is not None:return ("neighborhood",r,None,False)
    if _curry_params(func,op.cycle)=={}:return ("cycle",None,None,False)
    if getattr(func,"operator_type",None)!="compose" or getattr(func,"params",None)!={"dedup":True}:
        return None
    chain=getattr(func,"chain",None)
    if not isinstance(chain,(tuple,list)):return None
    if len(chain)==2:
        r=_neighborhood_spec(chain[0]);unlabel=_curry_params(chain[1],op.unlabel)
        if r is not None and unlabel is not None and not set(unlabel)-{"label"} and isinstance(unlabel.get("label","-"),str):
            return ("neighborhood",r,unlabel.get("label","-"),True)
    if len(chain)==3:
        comb=_curry_params(chain[0],op.combination);cyc=_curry_params(chain[1],op.cycle);unlabel=_curry_params(chain[2],op.unlabel)
        if comb=={"number_of_elements":(2,3),"distance":0} and cyc=={} and unlabel=={}:
            return ("cycle_composition",None,"-",True)
    if len(chain)==5:
        kinds=(op.connected_component,op.unlabel,op.merge,op.filter_by_edge_label,op.edge)
        wanted=({}, {}, {"use_edges":True}, {"must_have_one_of":["aromatic"]}, {})
        if all(_curry_params(f,oper)==kw for f,oper,kw in zip(chain,kinds,wanted)):
            return ("no_aromatic",None,None,False)
    return None


def _typed_unit_graph(graph):
    # This path never guesses the semantics of attributed/multigraph/custom
    # labels. Unit scalar attributes and simple contiguous molecular node ids
    # are exactly the representation generated by typed_graph().
    return (not graph.is_directed() and not graph.is_multigraph() and
            all(isinstance(u,int) and isinstance(d.get("label"),str) and "attribute" not in d
                for u,d in graph.nodes(data=True)) and set(graph)==set(range(len(graph))) and
            all(u!=v and isinstance(d.get("label"),str) for u,v,d in graph.edges(data=True)))


def _dedup_nodes(sets):
    # Preserve upstream's hash-based (not merely set-based) dedup semantics,
    # including the first item on a theoretical hash collision.
    seen=set()
    for nodes in sets:
        key=_cached_hash_set(tuple(sorted(nodes)))
        if key not in seen:
            seen.add(key);yield nodes


def _cycle_unions(cycles):
    """Only overlapping pairs and triangles; exact distance-0 combinations."""
    by_node=defaultdict(list)
    for i,nodes in enumerate(cycles):
        for u in nodes:by_node[u].append(i)
    adjacent=[set() for _ in cycles]
    for group in by_node.values():
        for i in group:
            adjacent[i].update(group)
            adjacent[i].discard(i)
    # Preserve combinations() lexicographic order and enumerate pairs first.
    for i,left in enumerate(cycles):
        for j in sorted(v for v in adjacent[i] if v>i):
            yield left|cycles[j]
    for i,left in enumerate(cycles):
        for j in sorted(v for v in adjacent[i] if v>i):
            for k in sorted(v for v in adjacent[i]&adjacent[j] if v>j):
                yield left|cycles[j]|cycles[k]



@lru_cache(maxsize=1)
def _hash_schema_verified():
    import networkx as nx
    from abstractgraph.hashing import hash_graph
    g=nx.Graph()
    g.add_nodes_from([(0,{"label":"C"}),(1,{"label":"N"}),(2,{"label":"C"}),(3,{"label":"O"})])
    g.add_edges_from([(0,1,{"label":"double"}),(1,2,{"label":"single"}),(2,0,{"label":"single"}),(2,3,{"label":"triple"})])
    for nodes in ({0,1,2,3},{0,2,3},{1},{0,1}):
        for nbits in (4,19):
            if _induced_fast_label(g,nodes,nbits)!=hash_graph(g.subgraph(nodes).copy(),nbits=nbits):
                return False
    return True


def forbidden_count_specialized(graph, estimator, spec=None):
    """Exact standard molecular operators, avoiding AbstractGraph copies."""
    import networkx as nx
    if spec is None:spec=_operator_spec(estimator.decomposition_function)
    if spec is None or not _hash_schema_verified() or not _typed_unit_graph(graph):return None
    forbidden=estimator.cannot_exist_features_vec;nbits=int(estimator.nbits)
    if forbidden is None or np.shape(forbidden)!=(2**nbits,):return None
    kind,radius,neutral,dedup=spec
    count=len(graph)*int(forbidden[0])+2*graph.number_of_edges()*int(forbidden[1])
    if kind=="no_aromatic":
        # The standard molecular data stores Kekulé single/double/triple
        # bonds. Its aromatic-label filter emits no interpretation nodes.
        return count if all(d["label"]!="aromatic" for _,_,d in graph.edges(data=True)) else None
    if kind=="neighborhood":
        lo,hi=radius
        # One bounded BFS from each node yields all requested radii.
        dist={u:nx.single_source_shortest_path_length(graph,u,cutoff=hi) for u in graph}
        sets=(set(v for v,d in dist[u].items() if d<=r) for r in range(lo,hi+1) for u in graph)
    elif kind=="cycle":
        sets=(set(c) for c in nx.cycle_basis(graph))
    elif kind=="cycle_composition":
        cycles=list(_dedup_nodes(set(c) for c in nx.cycle_basis(graph)))
        sets=_cycle_unions(cycles)
    else:return None
    if dedup:sets=_dedup_nodes(sets)
    for nodes in sets:
        bucket=_induced_fast_label(graph,nodes,nbits,neutral)
        if forbidden[bucket]:count+=len(nodes)
    return count


SPECIALIZED_DEFAULT=True


def molecular_violations(feasibility, graphs, *, specialize=None):
    """Fast exact totals for the known composite stack, generic fallback otherwise."""
    if specialize is None:specialize=SPECIALIZED_DEFAULT
    graphs = list(graphs)
    if feasibility is None:
        return np.zeros(len(graphs), dtype=float)
    try:
        from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist
        from conditional_node_field_graph_generator.extensions.demo.pipeline import FeasibilityEstimator
    except ImportError:
        return np.asarray(feasibility.number_of_violations(graphs), dtype=float)
    if type(feasibility) is not FeasibilityEstimator:
        return np.asarray(feasibility.number_of_violations(graphs), dtype=float)
    totals = np.zeros(len(graphs), dtype=float)
    with feasibility._temporary_child_serial_execution():
        for _, _, est in feasibility._selected_estimators():
            if type(est) is not FeasibilityEstimatorFeatureCannotExist:
                totals += np.asarray(est.number_of_violations(graphs), dtype=float)
                continue
            pending = []
            spec=_operator_spec(est.decomposition_function) if specialize else None
            for i, graph in enumerate(graphs):
                count = forbidden_count_specialized(graph, est, spec) if spec is not None else None
                if count is None:
                    count = forbidden_count_direct(graph, est)
                if count is None:
                    pending.append(i)
                else:
                    totals[i] += count
            if pending:
                totals[pending] += np.asarray(est.number_of_violations([graphs[i] for i in pending]), dtype=float)
    return totals
