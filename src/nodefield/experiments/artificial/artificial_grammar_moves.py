"""Grammar-directed proposal ranking for the simple artificial grammar benchmark.

The objective remains the independent exact checker + embedding consistency.
Cheap degree-to-motif profiles rank a larger pool of candidate edge edits;
the expensive encoder only sees candidates selected by this proposal policy.
No reference adjacency is supplied to the optimizer.
"""
from dataclasses import replace

import numpy as np
import networkx as nx

from nodefield.reconstruction.reencoding import RewireMoves


class GrammarDirectedMoves:
    def __init__(self, labels, grammar, graph_builder, *, pool_factor=5, exact_pool=48):
        self.labels=np.asarray(labels,dtype=int)
        self.groups=self.labels//3
        self.grammar=grammar
        self.graph_builder=graph_builder
        self.pool_factor=int(pool_factor)
        self.exact_pool=int(exact_pool)
        self.generic=RewireMoves(pool_multiplier=4,include_label_swaps=False)
        self.onehot=np.eye(3,dtype=int)[self.groups]
        # These degree-to-motif multiset targets are properties of the
        # requested grammar, not an adjacency matched to generated slots.
        self.expect=[]
        for graph in grammar.templates:
            motifs=np.asarray([("cycle","path","star").index(graph.nodes[v]["motif"]) for v in graph])
            a=np.asarray(nx.to_numpy_array(graph,dtype=int,weight=None))
            d=a@np.eye(3,dtype=int)[motifs]
            self.expect.append(tuple(np.sort(d[motifs==m],axis=0) for m in range(3)))
        self.indices=tuple(np.flatnonzero(self.groups==m) for m in range(3))

    def profile_error(self,matrices):
        d=np.asarray(matrices)@self.onehot
        best=None
        for expected in self.expect:
            total=sum(np.abs(np.sort(d[:,idx,:],axis=1)-want[None]).sum(axis=(1,2))
                      for idx,want in zip(self.indices,expected))
            best=total if best is None else np.minimum(best,total)
        return best

    def __call__(self,adjacency,context):
        if len(adjacency)>64 or any(len(idx)!=n for idx,n in zip(self.indices,self.grammar.condition.component_counts)):
            yield from self.generic(adjacency,context);return
        # Broad standard pool, then rank its cheap structural discrepancy.
        broad=replace(context,limit=max(context.limit,self.pool_factor*context.limit))
        moves=list(self.generic(adjacency,broad))
        if not moves:return
        matrices=np.stack([m.apply(adjacency) for m in moves])
        cost=self.profile_error(matrices)
        # Preserve the stock embedding-oriented order when tied.
        rank=np.argsort(cost,kind="stable")
        count=min(len(rank),self.exact_pool,max(8,context.limit//2))
        shortlist=rank[:count]
        # Evaluate cheap topology/grammar checks before invoking NSPPK.
        exact=[self.grammar(self.graph_builder(matrices[i],self.labels)) for i in shortlist]
        first=shortlist[np.argsort(exact,kind="stable")]
        ordered=list(first)+list(rank[count:])
        used=set()
        ptr=0; generic_ptr=0
        for k in range(min(context.limit,len(moves))):
            if k%4==3:
                while generic_ptr<len(moves) and generic_ptr in used:generic_ptr+=1
                if generic_ptr<len(moves):i=generic_ptr
                else:break
            else:
                while ptr<len(ordered) and ordered[ptr] in used:ptr+=1
                if ptr==len(ordered):break
                i=int(ordered[ptr])
            used.add(i)
            yield moves[i]


def repair_grammar_graph(initial, checker, graph_builder, *, budget=192, seed=0):
    """Grammar-only feasibility repair without calling the expensive node encoder.

    Use a constrained candidate graph (e.g. the component scaffold) and
    stop as soon as its independent grammar error is exactly zero. This
    is an explicit rule-based repair, not evidence that embeddings alone
    learned the class, and it does not control embedding consistency.
    """
    from nodefield.reconstruction.reencoding import FunctionalObjective, GraphReencoder, SearchConfig
    labels=np.asarray([initial.nodes[v]["label"] for v in initial],dtype=int)
    a=nx.to_numpy_array(initial,nodelist=list(initial),dtype=int,weight=None)
    moves=GrammarDirectedMoves(labels,checker,graph_builder)
    objective=FunctionalObjective(lambda matrices: np.asarray(
        [checker(graph_builder(b,labels)) for b in matrices],dtype=float))
    rep=GraphReencoder(objective,moves=moves,config=SearchConfig(
        max_evaluations=budget,max_iterations=30,beam_width=2,batch_size=32,
        neighbors_per_state=32,proposal_attempt_factor=5,seed=seed,target_loss=0.
    )).search(a)
    return graph_builder(rep.adjacency,labels),rep


def balance_ray_lengths(graph, checker):
    """Repair unequal linear rays in an otherwise well-formed single-unit star.

    Transfer a terminal vertex from an overlong ray to an underlong ray.
    This preserves node labels, the edge type inventory, connectivity and
    edge count; the independent grammar checker must certify improvement.
    It does not use generated embeddings or impose unrelated edge changes.
    """
    c=checker.condition
    if (graph is None or checker.error(graph).valid or c.n_iterations!=1 or
            c.num_cycles!=1 or c.path_length<1 or c.ray_length<1 or c.num_rays<2):
        return graph,0
    motif=checker.node_alphabet
    star={v for v,d in graph.nodes(data=True) if motif.get(d.get("label"))=="star"}
    path={v for v,d in graph.nodes(data=True) if motif.get(d.get("label"))=="path"}
    links=[(u,v) if u in path else (v,u) for u,v in graph.edges()
           if (u in path and v in star) or (v in path and u in star)]
    if len(links)!=1 or len(star)!=c.component_counts[2]:return graph,0
    hub=links[0][1]
    sub=graph.subgraph(star)
    if not nx.is_tree(sub) or sub.degree(hub)!=c.num_rays:return graph,0
    branches=[]
    for neighbor in sub.neighbors(hub):
        branch=[neighbor];previous=hub;current=neighbor
        while True:
            following=[v for v in sub.neighbors(current) if v!=previous]
            if len(following)>1:return graph,0
            if not following:break
            previous,current=current,following[0]
            branch.append(current)
        branches.append(branch)
    if sum(map(len,branches))!=len(star)-1:return graph,0
    h=graph.copy();moves=0
    while True:
        proportions=[len(b) for b in branches]
        long=int(np.argmax(proportions));short=int(np.argmin(proportions))
        if proportions[long]<=c.ray_length or proportions[short]>=c.ray_length:break
        # All current branches have at least one vertex; transfer the
        # terminal node from the longest ray to the shortest endpoint.
        leaf=branches[long].pop()
        previous=branches[long][-1]
        endpoint=branches[short][-1]
        attrs=h.edges[previous,leaf].copy()
        h.remove_edge(previous,leaf);h.add_edge(endpoint,leaf,**attrs)
        branches[short].append(leaf);moves+=1
    if not moves or checker(h)>=checker(graph):return graph,0
    return h,moves
