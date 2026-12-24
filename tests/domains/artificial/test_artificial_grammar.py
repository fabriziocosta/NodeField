import itertools
import networkx as nx
import pytest

from conditional_node_field_graph_generator.extensions.synthetic.datasets import generate_cycle_path_star_graph
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition, ArtificialGrammar


def sample(c,seed=1,**kwargs):
    g=generate_cycle_path_star_graph(*c.vector[:4],num_cycles=c.num_cycles,
        n_iterations=c.n_iterations,node_alphabet_size=3,edge_alphabet_size=1,seed=seed,**kwargs)
    # Only visible labels are admissible checker evidence.
    h=nx.Graph()
    h.add_nodes_from((100+3*v,{"label":d["label"]}) for v,d in reversed(list(g.nodes(data=True))))
    h.add_edges_from((100+3*u,100+3*v,{"label":d["label"]}) for u,v,d in g.edges(data=True))
    return h


@pytest.mark.parametrize("c",[
    ArtificialCondition(3,2,3,1),ArtificialCondition(8,2,3,1),
    ArtificialCondition(4,1,2,2,2),ArtificialCondition(4,2,2,1,3),
    ArtificialCondition(3,1,2,1,1,3),ArtificialCondition(3,0,2,0,1,2),
    ArtificialCondition(0,3,0,0,0,3),ArtificialCondition(0,0,2,2,0,2),
    ArtificialCondition(0,1,0,1,1,1),ArtificialCondition(4,0,0,0,1,2),
])
def test_constructor_outputs_are_exact_members(c):
    checker=ArtificialGrammar(c)
    for seed in range(12):
        g=sample(c,seed)
        assert len(g)==c.node_count and g.number_of_edges()==c.edge_count
        assert checker.error(g).valid,checker.error(g)


def test_invalid_changes():
    c=ArtificialCondition(5,2,3,1)
    checker=ArtificialGrammar(c);g=sample(c)
    assert checker(g)==0
    edited=g.copy(); edited.remove_edge(*next(iter(edited.edges())))
    assert checker(edited)>0
    edited=g.copy(); edited.nodes[next(iter(edited))]['label']=99
    assert checker.error(edited).node_labels>0
    edited=g.copy(); edited.edges[next(iter(edited.edges()))]['label']=99
    assert checker.error(edited).edge_labels>0
    edited=g.copy(); u,v=next(iter(edited.edges())); edited.edges[u,v]['label']=(edited.edges[u,v]['label']+1)%3
    assert checker(edited)>0
    edited=g.copy(); edited.add_edge(next(iter(edited)),next(iter(edited)),label=0)
    assert checker(edited)>0
    assert checker(None)>0
    assert checker(nx.Graph())>0
    # Wrong parameter tuple, same total nodes and edges.
    other=ArtificialCondition(4,3,3,1)
    assert c.node_count==other.node_count and c.edge_count==other.edge_count
    assert checker(sample(other))>0


def test_interface_not_merely_motif_counts():
    c=ArtificialCondition(5,3,3,1)
    checker=ArtificialGrammar(c);g=sample(c)
    path=[v for v,d in g.nodes(data=True) if 3<=d["label"]<6]
    mid=next(v for v in path if g.subgraph(path).degree(v)==2)
    edge=next((u,v) if g.nodes[u]["label"]<3 else (v,u) for u,v in g.edges()
              if (g.nodes[u]["label"]<3 and v in path) or (g.nodes[v]["label"]<3 and u in path))
    data=g.edges[edge].copy();g.remove_edge(*edge);g.add_edge(edge[0],mid,**data)
    assert nx.is_connected(g) and len(g)==c.node_count
    assert checker(g)>0


def test_parameter_classes_same_counts():
    # Distinguish all pairs in a small same-size family grid.
    conditions=[ArtificialCondition(c,p,r,l) for c,p,r,l in itertools.product(range(3,7),range(1,4),(2,3),(1,2))]
    for c in conditions:
        checker=ArtificialGrammar(c)
        for d in conditions:
            if c.node_count==d.node_count:
                assert checker(sample(d))==0 if c==d else checker(sample(d))>0


def test_letters_and_type_validation():
    c=ArtificialCondition(3,2,3,1)
    g=sample(c,node_alphabet_kind="letter",edge_alphabet_kind="letter")
    assert ArtificialGrammar(c,node_alphabet_kind="letter",edge_alphabet_kind="letter")(g)==0
    with pytest.raises(ValueError):ArtificialCondition(2,2,2,1)
    with pytest.raises(ValueError):ArtificialCondition(0,0,0,0,0)


def _independent_single_unit_predicate(g,c):
    # Deliberately independent of the template enumeration/error function.
    motifs=[{v for v,d in g.nodes(data=True) if d["label"]//3==m} for m in range(3)]
    if tuple(map(len,motifs))!=c.component_counts or not nx.is_connected(g):
        return False
    cyc,path,star=map(g.subgraph,motifs)
    if not nx.is_connected(cyc) or any(d!=2 for _,d in cyc.degree()):return False
    if not nx.is_connected(path) or path.number_of_edges()!=len(path)-1 or any(d>2 for _,d in path.degree()):return False
    cross=[(u,v) for u,v in g.edges() if g.nodes[u]["label"]//3!=g.nodes[v]["label"]//3]
    if len(cross)!=2:return False
    cp=[(u,v) if u in motifs[0] else (v,u) for u,v in cross if {g.nodes[u]["label"]//3,g.nodes[v]["label"]//3}=={0,1}]
    ps=[(u,v) if u in motifs[1] else (v,u) for u,v in cross if {g.nodes[u]["label"]//3,g.nodes[v]["label"]//3}=={1,2}]
    if len(cp)!=1 or len(ps)!=1:return False
    if len(path)>1 and (cp[0][1]==ps[0][0] or path.degree(cp[0][1])!=1 or path.degree(ps[0][0])!=1):return False
    hub=ps[0][1]
    if not nx.is_tree(star) or star.degree(hub)!=c.num_rays:return False
    for component in nx.connected_components(star.subgraph(set(star)-{hub})):
        branch=star.subgraph(component)
        if len(branch)!=c.ray_length or any(d>2 for _,d in branch.degree()):return False
        ns=set(star.neighbors(hub)) & component
        if len(ns)!=1 or branch.degree(next(iter(ns)))>1:return False
    return True


def test_exact_checker_against_independent_small_graph_oracle():
    c=ArtificialCondition(3,1,1,1)
    checker=ArtificialGrammar(c)
    shapes=[g for g in nx.graph_atlas_g() if len(g)==c.node_count and g.number_of_edges()==c.edge_count and nx.is_connected(g)]
    assignments=set(itertools.permutations([0]*3+[1]+[2]*2))
    positive=negative=0
    for graph in shapes:
        for motifs in assignments:
            g=graph.copy()
            nx.set_node_attributes(g,{i:m*3 for i,m in enumerate(motifs)},"label")
            nx.set_edge_attributes(g,{(u,v):max(motifs[u],motifs[v]) for u,v in g.edges()},"label")
            want=_independent_single_unit_predicate(g,c)
            assert checker.error(g).valid==want
            positive+=want;negative+=not want
    assert positive and negative
