import numpy as np
import networkx as nx
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph,graph_from_arrays,flatten_parameter_records
from conditional_node_field_graph_generator.extensions.synthetic import ArtificialCondition,generate_cycle_path_star_graph


def test_per_parameter_errors_independent_from_condition_and_full_grammar():
    q=[5,2,3,1];g=generate_cycle_path_star_graph(*q,node_alphabet_size=3,edge_alphabet_size=1,seed=17)
    s=score_graph(q,g);assert s['exact_class'] and s['grammar_error']==0
    assert all(v['exact'] and v['measurable'] for v in s['parameters'].values())
    # Score a valid different condition: measured parameters should not copy the request.
    wrong=score_graph([6,2,3,1],g);assert not wrong['exact_class']
    assert wrong['parameters']['cycle_length']['realized']==5
    assert wrong['parameters']['cycle_length']['absolute_error']==1
    cycle=[v for v,d in g.nodes(data=True) if d['label']<3]
    h=g.copy();h.remove_edge(*next(iter(h.subgraph(cycle).edges())))
    broken=score_graph(q,h);assert not broken['exact_class'];assert not broken['parameters']['cycle_length']['measurable']
    assert broken['parameters']['cycle_length']['absolute_error'] is None
    none=score_graph(q,None);assert not none['exact_class'];assert not any(p['measurable'] for p in none['parameters'].values())
    records=[dict(s,method='test',heldout=True,condition=q),dict(broken,method='test',heldout=True,condition=q)]
    frame,summary=flatten_parameter_records(records)
    r=summary[(summary.parameter=='cycle_length')&(summary.split=='held out')].iloc[0]
    assert r.draws==2 and r.coverage==.5 and r.exact_rate==.5


def test_typed_graph_reconstruction_preserves_raw_edge_labels():
    labels=[0,3,6];a=np.array([[0,1,0],[1,0,1],[0,1,0]])
    g=graph_from_arrays(labels,a);assert g[0][1]['label']==1 and g[1][2]['label']==2
    types=np.array([[0,1,0],[1,0,2],[0,2,0]])
    h=graph_from_arrays(labels,a,types);assert h[0][1]['label']==0 and h[1][2]['label']==1
