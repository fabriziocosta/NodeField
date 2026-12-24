import numpy as np
from scipy.sparse import csr_matrix
from conditional_node_field_graph_generator.experiments.replay_molecular_root_optimization import optimize,raw_residual

def test_globalized_root_search_never_worsens_and_keeps_counts():
    B=csr_matrix([[1,1,3,0],[1,2,0,2],[1,1,0,4],[1,2,3,0]],dtype=float)
    bank_labels=np.array([0,0,1,1]);labels=np.array([0,1])
    initial=np.array([0,2]);q=np.array([2,4,3,2],float)
    sel,d=optimize(B,q,bank_labels,labels,initial,17,rounds=4)
    np.testing.assert_array_equal(bank_labels[sel],labels)
    assert d["root_sum_l2"] <= d["initial_root_l2"]
    assert d["relaxation_lower_bound"]<=d["root_sum_l2"]+1e-6
    assert np.linalg.norm(raw_residual(B,sel,q))<1e-8


def test_restricted_integer_root_selection_finds_exact_small_solution():
    B=csr_matrix([[1,1,3,0],[1,2,0,2],[1,1,0,4],[1,2,3,0]],dtype=float)
    bank_labels=np.array([0,0,1,1]);labels=np.array([0,1]);q=np.array([2,4,3,2],float)
    sel,d=optimize(B,q,bank_labels,labels,np.array([0,2]),17,rounds=4,use_milp=True)
    assert d["milp_feasible"] and d["root_sum_l2"]<1e-8
    np.testing.assert_array_equal(bank_labels[sel],labels)
