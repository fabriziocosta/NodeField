import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
import torch
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import GRAPH_KERNEL
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import StructuralRootKernel,exact_graph_counts
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import match_root_sum
from conditional_node_field_graph_generator.experiments.molecular_residual_proposal import ResidualMixtureProposal

def test_structural_root_rows_sum_to_actual_graph_descriptor():
    gs=[nx.path_graph(7),nx.cycle_graph(8),nx.complete_graph(4)]
    for g in gs:
        nx.set_node_attributes(g,"C","label");nx.set_edge_attributes(g,"single","label")
    graph=NSPPK(**GRAPH_KERNEL).fit(gs[:1]);q=graph.transform(gs)
    rows=StructuralRootKernel().transform(gs)
    for i,x in enumerate(rows):np.testing.assert_array_equal(np.asarray(x.sum(0)).ravel(),q[i].toarray().ravel())
    n,e,r=exact_graph_counts(q)
    np.testing.assert_array_equal(n,[7,8,4])
    np.testing.assert_array_equal(e,[6,8,6])
    np.testing.assert_array_equal(r,[0,1,3])

def test_root_sum_exchange_reduces_residual_with_exact_degree_sum():
    bank=csr_matrix([[1,1,2,0],[1,2,0,3],[1,2,4,0],[1,1,0,1]],dtype=float)
    labels=np.array([0,0,1,1]);quota=np.array([1,1])
    target=np.array([2,3,6,0],float)
    selected,atoms,initial,final,degree_exact=match_root_sum(target,bank,labels,quota,12,exact_degree_sum=3)
    assert degree_exact and final <= initial+1e-8
    np.testing.assert_array_equal(atoms,[0,1])
    assert bank[selected,1].sum()==3

def test_residual_proposal_only_uses_visible_nodes():
    model=ResidualMixtureProposal(3,2,components=4,hidden_dim=8,layers=1,heads=2,
        additive_indices=[0,2],condition_to_sum=[[2.,0.],[0.,1.]],bias=[0.,0.],mean_weight=.5)
    x=torch.tensor([[[1.,5.,2.],[99.,99.,99.],[3.,7.,4.]]])
    q=torch.tensor([[3.,6.]]);mask=torch.ones(1,3,dtype=torch.bool);visible=torch.tensor([[True,False,True]])
    torch.testing.assert_close(model.remaining_mean(x,q,visible,mask),torch.tensor([[2.,0.]]))
    y=x.clone();y[:,1]=1000
    torch.testing.assert_close(model.remaining_mean(x,q,visible,mask),model.remaining_mean(y,q,visible,mask))
    assert torch.isfinite(model.loss(x,q,mask,visible=visible))


def test_tangent_projection_keeps_nonadditive_coordinates_unchanged():
    from conditional_node_field_graph_generator.experiments.molecular_proposal_refinement import project_sum_tangent
    x=torch.randn(2,4,5);m=torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.bool)
    p=project_sum_tangent(x,m,[2,4])
    torch.testing.assert_close(p[:,:,[2,4]].sum(1),torch.zeros(2,2),atol=1e-6,rtol=0)
    torch.testing.assert_close(p[:,:,[0,1,3]][m],x[:,:,[0,1,3]][m])
    assert torch.count_nonzero(p[~m])==0


def test_typed_root_stubs_have_exact_handshake_balance():
    from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import root_handshake_metadata,handshake_violation
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case
    from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory
    from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS
    c=parse_case("CC1=CC=CC=C1O")
    neighbors,balance,same,stubs=root_handshake_metadata([c])
    assert np.count_nonzero(balance.sum(0))==0
    assert np.count_nonzero(same.sum(0)%2)==0
    bonds=inventory(c)[1+len(ELEMENTS):]
    assert handshake_violation(balance.sum(0),same.sum(0),stubs.sum(0),bonds)==0
