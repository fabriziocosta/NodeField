"""Configurable, domain-independent positive structural support estimation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from operator import length_hint
from numbers import Integral

import networkx as nx
import numpy as np

from nodefield.representation.structural_feasibility import StructuralFeasibilityEstimator
from nodefield.utils.graph_hashing import topology_hash


@dataclass(frozen=True)
class FeasibilityDecomposition:
    name: str
    operator: object
    nbits: int = 19
    hash_mode: str = "fast"
    min_support: int = 1

    def __post_init__(self):
        if isinstance(self.min_support,bool) or not isinstance(self.min_support,Integral) or self.min_support<1:
            raise ValueError("min_support must be a positive integer")
        if self.hash_mode not in ("fast","canonical"):
            raise ValueError("Feasibility hash mode must be fast or canonical")


def unlabeled_graph(graph):
    """Keep original node identifiers and insertion order, but ignore labels."""
    result = nx.Graph()
    result.add_nodes_from((u, {"label": "-"}) for u in graph)
    result.add_edges_from((u, v, {"label": "-"}) for u, v in graph.edges())
    return result


def fit_graph_support(graphs, decompositions, *, graph_transform=None,
                      workers=1, batch_size=2048, verbose=0,
                      deduplicate_unlabeled=False, total=None):
    """Merge positive support over bounded batches using caller-supplied operators.

    The decomposition does not see conditions or any independent validity oracle.
    Optional isomorphism caching is limited to unlabeled acyclic/unicyclic
    graphs, as some cycle-basis decompositions depend on node order otherwise.
    Repeated observations are compressed with integer multiplicities, not discarded.
    """
    from abstractgraph_ml.feasibility import FeasibilityEstimatorFeatureCannotExist
    from joblib import parallel_config
    from tqdm.auto import tqdm

    specs = tuple(decompositions)
    if not specs or len({s.name for s in specs}) != len(specs):
        raise ValueError("Supply nonempty uniquely named feasibility decompositions")
    if workers < 1 or batch_size < 1:
        raise ValueError("Feasibility workers and batch size must be positive")
    if deduplicate_unlabeled and graph_transform is not unlabeled_graph:
        raise ValueError("Unlabeled support caching requires the unlabeled graph transform")
    children = []
    for spec in specs:
        hash_mode=getattr(spec,"hash_mode","fast")
        children.append(FeasibilityEstimatorFeatureCannotExist(
            decomposition_function=spec.operator, nbits=spec.nbits, hash_mode=hash_mode,
            min_support=getattr(spec,"min_support",1), parallel=workers>1,backend="loky",n_jobs=workers))
    # Fit on already transformed graphs, then install the identical transform
    # for prediction. This prevents double transformation during accumulation.
    estimator = StructuralFeasibilityEstimator(children, parallel=workers > 1,
                                               estimator_names=[spec.name for spec in specs])
    from abstractgraph_ml.feasibility import label_attribute_is_present
    index = defaultdict(list)
    cached = []
    stream = iter(graphs)
    count = fitted_count = 0

    def accumulate(batch, weights=None):
        nonlocal fitted_count
        if not batch:
            return
        for child in children:
            child.partial_fit(batch, sample_weight=weights)
        fitted_count += len(batch)

    with parallel_config(backend="loky", inner_max_num_threads=1), tqdm(
            total=total if total is not None else length_hint(stream) or None,
            desc="Fit structural feasibility", unit="graph", disable=not verbose) as progress:
        while batch := list(islice(stream, batch_size)):
            selected = []
            for graph in batch:
                graph = graph if graph_transform is None else graph_transform(graph)
                if not label_attribute_is_present(graph):
                    continue
                if deduplicate_unlabeled and graph.number_of_edges()-len(graph)+nx.number_connected_components(graph) <= 1:
                    key = (len(graph), graph.number_of_edges(), topology_hash(graph))
                    bucket = index[key]
                    found = next((entry for entry in bucket if nx.is_isomorphic(graph, entry[0])), None)
                    if found is not None:
                        found[1] += 1
                    else:
                        entry = [graph, 1]
                        bucket.append(entry)
                        cached.append(entry)
                    continue
                selected.append(graph)
            accumulate(selected)
            count += len(batch)
            progress.update(len(batch))
            if verbose:
                progress.set_postfix(structures=fitted_count + len(cached))
        # Cached isomorphic graphs still represent repeated observations. The
        # compressed multiplicities preserve exact graph-level counts.
        with tqdm(total=len(cached), desc="Fit cached structural support", unit="graph",
                  disable=not verbose or not cached, leave=False) as cached_progress:
            for start in range(0,len(cached),batch_size):
                entries = cached[start:start+batch_size]
                accumulate([g for g,_ in entries], [w for _,w in entries])
                cached_progress.update(len(entries))
    if not fitted_count:
        raise ValueError("No labeled training graphs for feasibility")
    for child in children:
        child.n_jobs = 1
        child.backend = "threading"
    estimator.graph_transform = graph_transform
    estimator.set_parallel(False)
    estimator.training_count = count
    estimator.fitted_structure_count = fitted_count
    return estimator


def three_edge_paths(graph):
    """Enumerate every unoriented simple three-edge path by its middle edge."""
    return [[(a, b), (b, c), (c, d)]
            for b, c in graph.edges()
            for a in graph.neighbors(b) if a != c
            for d in graph.neighbors(c) if d != b and d != a]


def labeled_three_edge_paths(abstract_graph):
    """Materialize edge-induced paths, preserving node and edge labels."""
    from abstractgraph.operators import apply_local_edge_decomposition
    return apply_local_edge_decomposition(
        abstract_graph, three_edge_paths, source_operator=labeled_three_edge_paths,
        params={"number_of_edges": 3}, skip_empty=True)




def terminal_arm_pairs(graph):
    """Pairs of complete terminal chains meeting at a junction, with a hub stub.

    Keep a third incident edge to distinguish the shared hub in an unlabeled
    graph. Without this marker, a pair of length 2 and 4 would hash like
    a pair of length 3 and 3. No equality rule is hard coded: the positive
    support estimator learns which fork configurations have been observed.
    """
    from itertools import combinations
    result=[]
    for hub in graph:
        if graph.degree(hub)<3:
            continue
        arms=[]
        for first in graph.neighbors(hub):
            previous,current=hub,first
            edges=[(hub,first)]
            visited={hub}
            while graph.degree(current)==2 and current not in visited:
                visited.add(current)
                following=next(v for v in graph.neighbors(current) if v!=previous)
                edges.append((current,following))
                previous,current=current,following
            if graph.degree(current)==1:
                arms.append((first,edges))
        for (u,first),(v,second) in combinations(arms,2):
            for w in graph.neighbors(hub):
                if w not in (u,v):
                    result.append([*first,*second,(hub,w)])
    return result


def terminal_arm_pair_decomposition(abstract_graph):
    """Materialize edge-induced arm pairs with their degree-three hub marker."""
    from abstractgraph.operators import apply_local_edge_decomposition
    return apply_local_edge_decomposition(abstract_graph,terminal_arm_pairs,
        source_operator=terminal_arm_pair_decomposition,params={},skip_empty=True)


def minimum_cycle_decomposition(abstract_graph):
    """Emit minimum-basis ring node sets rather than a DFS-dependent perimeter."""
    from abstractgraph.operators import apply_local_node_decomposition
    return apply_local_node_decomposition(
        abstract_graph, nx.minimum_cycle_basis, source_operator=minimum_cycle_decomposition, params={})


def component_pair_decompositions():
    """Generic cycle-pair and terminal-arm pair support decompositions."""
    from abstractgraph.operators import compose,combination
    return [
        FeasibilityDecomposition("connected_cycle_pairs",
            compose(combination(number_of_elements=(2,2),distance=0),minimum_cycle_decomposition),hash_mode="canonical"),
        FeasibilityDecomposition("terminal_arm_pairs",terminal_arm_pair_decomposition,hash_mode="canonical"),
    ]


def bridge_stems(graph):
    """Maximal bridge chains connecting two nonterminal junctions."""
    bridges={frozenset((u,v)) for u,v in nx.bridges(graph)}
    seen=set();parts=[]
    for u in graph:
        if graph.degree(u)<3:
            continue
        for v in graph.neighbors(u):
            edge=frozenset((u,v))
            if edge not in bridges or edge in seen:
                continue
            path=[(u,v)];previous,current=u,v
            while graph.degree(current)==2:
                following=next(x for x in graph.neighbors(current) if x!=previous)
                if frozenset((current,following)) not in bridges:
                    break
                path.append((current,following));previous,current=current,following
            seen.update(frozenset(e) for e in path)
            if graph.degree(current)>=3 and current!=u:
                parts.append(path)
    return parts


def bridge_stem_decomposition(abstract_graph):
    from abstractgraph.operators import apply_local_edge_decomposition
    return apply_local_edge_decomposition(abstract_graph,bridge_stems,
        source_operator=bridge_stem_decomposition,params={},skip_empty=True)


def cycle_systems(graph):
    """Connected cyclic edge systems; preserves entire fused-ring groups."""
    h=graph.copy();h.remove_edges_from(list(nx.bridges(h)))
    return [list(h.subgraph(c).edges()) for c in nx.connected_components(h)
            if h.subgraph(c).number_of_edges()>0]


def cycle_system_decomposition(abstract_graph):
    from abstractgraph.operators import apply_local_edge_decomposition
    return apply_local_edge_decomposition(abstract_graph,cycle_systems,
        source_operator=cycle_system_decomposition,params={},skip_empty=True)


class ParameterQualityEstimator:
    """One independent positive-support quality per conditioning coordinate.

    A mapping selects the named support decompositions for each parameter.
    The score is one minus a bounded violation penalty. It is a learned
    plausibility estimate, not an exact measure of the requested property.
    """
    def __init__(self,decompositions,parameter_groups,*,unlabeled=True,workers=1):
        self.decompositions=tuple(decompositions)
        names={d.name for d in self.decompositions}
        self.parameter_groups={key:tuple(value) for key,value in parameter_groups.items()}
        if not self.parameter_groups or any(not group or not set(group)<=names
                                            for group in self.parameter_groups.values()):
            raise ValueError("Each parameter needs named feasibility decompositions")
        self.unlabeled=unlabeled;self.workers=workers;self.estimator=None

    def fit(self,graphs,*,verbose=0,total=None):
        self.estimator=fit_graph_support(graphs,self.decompositions,
            graph_transform=unlabeled_graph if self.unlabeled else None,
            workers=self.workers,deduplicate_unlabeled=self.unlabeled,verbose=verbose,total=total)
        return self

    def violations(self,graphs):
        if self.estimator is None:
            raise ValueError("Fit parameter support on positive examples first")
        graphs=list(graphs)
        if not graphs:
            return np.empty((0,len(self.parameter_groups)))
        if self.workers>1 and len(graphs)>=128:
            from joblib import Parallel,delayed,parallel_config
            with parallel_config(backend="loky",inner_max_num_threads=1):
                counts=np.concatenate(Parallel(n_jobs=self.workers)(
                    delayed(self.estimator.violations)(graphs[i:i+64])
                    for i in range(0,len(graphs),64)))
        else:
            counts=self.estimator.violations(graphs)
        index={name:i for i,name in enumerate(self.estimator.estimator_names)}
        return np.stack([counts[:,[index[name] for name in group]].sum(1)
                         for group in self.parameter_groups.values()],axis=1)

    def predict(self,graphs):
        graphs=list(graphs)
        violations=self.violations(graphs)
        size=np.maximum(1,np.asarray([len(g) for g in graphs]))
        return (1./(1.+violations/size[:,None])).astype(np.float32)
