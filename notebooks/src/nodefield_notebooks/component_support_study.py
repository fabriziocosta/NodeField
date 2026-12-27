"""Does positive fragment support identify unequal cycle and branch pairs?"""
from pathlib import Path
import networkx as nx
import pandas as pd
import numpy as np
from itertools import combinations_with_replacement
from nodefield.representation.graph_support import (
    fit_graph_support,component_pair_decompositions,unlabeled_graph)


def fused_cycles(a,b):
    g=nx.Graph()
    for ring in ([0,1,*range(2,a)],[0,1,*range(a,a+b-2)]):
        g.add_edges_from(zip(ring,ring[1:]+ring[:1]))
    return g


def star(lengths):
    g=nx.Graph();g.add_node(0)
    for n in lengths:
        previous=0
        for _ in range(n):
            v=len(g);g.add_edge(previous,v);previous=v
    return g


def study(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    cycles=[fused_cycles(n,n) for n in range(3,8)]
    stars=[star([n]*r) for n in range(1,6) for r in range(3,6)]
    estimator=fit_graph_support(cycles+stars,component_pair_decompositions(),
                                graph_transform=unlabeled_graph,workers=1)
    records=[]
    variants=[("cycle",a,b,fused_cycles(a,b)) for a,b in combinations_with_replacement(range(3,8),2)]
    variants += [("branch",a,b,star([a,a,b])) for a,b in combinations_with_replacement(range(1,6),2)]
    graphs=[g for _,_,_,g in variants]
    errors=estimator.violations(graphs)
    for (kind,a,b,g),row in zip(variants,errors):
        records.append(dict(component=kind,length_a=a,length_b=b,uniform=a==b,
                            cycle_violations=int(row[0]),arm_violations=int(row[1])))
    frame=pd.DataFrame(records)
    frame.to_csv(out/"controlled_support.csv",index=False)
    print(frame.to_string(index=False))
    return frame
