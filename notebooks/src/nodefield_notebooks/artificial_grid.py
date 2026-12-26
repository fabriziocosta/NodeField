"""Labeled synthetic graphs and class-disjoint condition splits."""
import itertools
from numbers import Integral
from collections import Counter
import networkx as nx
import numpy as np
from .artificial_graphs import generate_cycle_path_star_graph
from nodefield.domains.artificial.grammar import ArtificialCondition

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


def training_graph(condition, rng, *, condition_width=None):
    g=generate_cycle_path_star_graph(*condition.vector[:4],num_cycles=condition.num_cycles,
        n_iterations=condition.n_iterations,node_alphabet_size=3,edge_alphabet_size=1,
        seed=int(rng.integers(0,2**32-1)))
    # Deliberately remove role, template, node-order and generation metadata.
    order=rng.permutation(list(g)).tolist()
    h=nx.Graph(training_condition=condition.vector)
    if condition_width is not None:
        if condition_width not in (4, 5, 6) or ArtificialCondition.from_vector(
                condition.vector[:condition_width]) != condition:
            raise ValueError("Condition width must preserve all active structural parameters")
        h.graph["condition_width"] = condition_width
    index={v:i for i,v in enumerate(order)}
    h.add_nodes_from((i,{"label":int(g.nodes[v]["label"])}) for i,v in enumerate(order))
    h.add_edges_from((index[u],index[v],{"label":int(d["label"])}) for u,v,d in g.edges(data=True))
    return h



def parameter_grid(cycle_sizes, path_lengths, branching_factors, branch_lengths, *, num_cycles=None):
    """Cartesian product of independently selected integer structural levels.

    Any axis may be a single integer or an iterable (list, tuple, range).
    Repeated levels are removed; every distinct combination occurs once.
    An explicit num_cycles axis adds a fifth conditioning coordinate.
    """
    def levels(values):
        if isinstance(values, Integral):
            values = [values]
        values = list(values)
        if not values or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
            raise ValueError("Each structural axis must contain at least one integer")
        return sorted(set(map(int, values)))

    parameters = dict(cycle_sizes=levels(cycle_sizes), path_lengths=levels(path_lengths),
                      branching_factors=levels(branching_factors), branch_lengths=levels(branch_lengths))
    if num_cycles is not None:
        parameters["num_cycles"] = levels(num_cycles)
    classes = [ArtificialCondition(*v) for v in itertools.product(*parameters.values())]
    if min(c.node_count for c in classes) < 2:
        raise ValueError("All selected conditions must contain at least two nodes")
    return classes, parameters


def split_parameter_grid(classes, *, seed, validation=True):
    """Seeded, disjoint class partitions for an arbitrary custom grid.

    Prefer test classes with a train class of identical size and retain those
    counterparts during validation selection when possible. Small custom
    grids may not admit size-matched partitions; record that fact explicitly.
    """
    minimum = 3 if validation else 2
    if len(classes) < minimum:
        raise ValueError(f"Select at least {minimum} distinct parameter combinations for disjoint partitions")
    rng = np.random.default_rng(seed)
    order = [classes[i] for i in rng.permutation(len(classes))]
    keep = set(classes)
    test, val = [], []
    n_test = min(max(1, round(.2 * len(classes))), len(classes) - minimum + 1)
    n_val = min(max(1, round(.2 * len(classes))), len(classes) - n_test - 1) if validation else 0

    sizes = {c: (c.node_count, c.edge_count) for c in classes}
    counts = Counter(sizes.values())

    def take(destination, count, *, prefer_match):
        while len(destination) < count:
            # First preserve all currently available test-size counterparts.
            protected = {sizes[c] for c in test if counts[sizes[c]] > 0}
            preferred = [
                c for c in order if c in keep and
                (not prefer_match or counts[sizes[c]] > 1) and
                (sizes[c] not in protected or counts[sizes[c]] > 1)
            ]
            # A custom grid may consist entirely of unique graph sizes.
            # Preserve the class split rather than silently dropping requests.
            candidate = preferred[0] if preferred else next(c for c in order if c in keep)
            keep.remove(candidate)
            counts[sizes[candidate]] -= 1
            destination.append(candidate)

    take(test, n_test, prefer_match=True)
    take(val, n_val, prefer_match=False)
    train = [c for c in classes if c in keep]
    return train, val, test
