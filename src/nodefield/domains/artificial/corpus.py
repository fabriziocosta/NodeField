"""Labeled synthetic graphs and class-disjoint condition splits."""
import itertools
import networkx as nx
import numpy as np
from .datasets import generate_cycle_path_star_graph
from .grammar import ArtificialCondition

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
