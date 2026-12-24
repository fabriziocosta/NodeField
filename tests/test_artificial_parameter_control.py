"""Parameter measurements use visible generated topology, not the target class."""
import networkx as nx
import pandas as pd
import pytest

from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import (
    realized_parameters, measure_rows, parameter_summary,
)
from conditional_node_field_graph_generator.extensions.synthetic.datasets import generate_cycle_path_star_graph


def example(cycle=5,path=2,arms=3,length=2):
    g=generate_cycle_path_star_graph(cycle,path,arms,length,num_cycles=1,n_iterations=1,
        node_alphabet_size=3,edge_alphabet_size=1,seed=17)
    return nx.relabel_nodes(g,{v:10+5*v for v in g})


def motifs(g,index):
    return {v for v,d in g.nodes(data=True) if d["label"]//3==index}


@pytest.mark.parametrize("params",[(3,1,2,1),(6,2,3,2),(5,1,2,2),(4,2,1,3)])
def test_measure_realized_topology(params):
    graph=example(*params)
    r=realized_parameters(graph)
    assert tuple(r[k] for k in ("cycle_length","path_length","num_rays","ray_length"))==params
    assert r["arm_lengths"]==(params[3],)*params[2]


def test_broken_cycle_does_not_hide_other_parameters():
    graph=example()
    graph.remove_edge(*next(iter(graph.subgraph(motifs(graph,0)).edges())))
    result=realized_parameters(graph)
    assert result["cycle_length"] is None
    assert result["path_length"]==2
    assert result["num_rays"]==3
    assert result["ray_length"]==2


def test_unattached_two_arm_hub_is_ambiguous():
    graph=example(5,2,2,2)
    star=motifs(graph,2)
    graph.remove_edges_from([(u,v) for u,v in graph.edges() if (u in star)!=(v in star)])
    result=realized_parameters(graph)
    assert result["num_rays"] is None
    assert result["ray_length"] is None
    assert result["cycle_length"]==5
    assert result["path_length"]==2


def test_equal_mean_unequal_arms_are_not_exact():
    graph=example()
    star=motifs(graph,2)
    sub=graph.subgraph(star)
    hub=next(v for v,d in sub.degree() if d==3)
    branches=list(nx.connected_components(sub.subgraph(star-{hub})))
    short=next(v for v in branches[0] if sub.degree(v)==1)
    long=next(v for v in branches[1] if sub.degree(v)==1)
    graph.remove_edge(short,next(iter(sub.neighbors(short))))
    graph.add_edge(short,long,label=2)
    result=realized_parameters(graph)
    assert result["num_rays"]==3
    assert result["arm_lengths"]==(1,2,3)
    assert result["ray_length"]==2
    rows=pd.DataFrame([dict(condition=[5,2,3,2,1,1],nodes=[(v,d["label"]) for v,d in graph.nodes(data=True)],
                            edges=[(u,v,d["label"]) for u,v,d in graph.edges(data=True)],
                            study="test",seed=1,method="initial",heldout=False,sample=0,exact_class=False)])
    measured=measure_rows(rows,"test")
    arm=measured[measured.parameter=="ray_length"].iloc[0]
    assert arm.measurable and not arm.exact
    assert arm.absolute_error==pytest.approx(2/3)


def test_summary_coverage_counts_unmeasurable_as_inexact():
    table=pd.DataFrame([dict(archive="test",study="test",method="initial",parameter="cycle_length",
        heldout=False,requested=r,realized=a,measurable=a is not None,
        absolute_error=abs(r-a) if a is not None else None,exact=r==a)
        for r,a in [(3,3),(4,4),(5,None)]])
    s=parameter_summary(table).query("split=='all'").iloc[0]
    assert s.coverage==pytest.approx(2/3)
    assert s.exact_rate==pytest.approx(2/3)
    assert s.exact_given_measurable==1
    assert s.pearson==pytest.approx(1)
    assert s.spearman==pytest.approx(1)
    assert s.mean_absolute_error==0
