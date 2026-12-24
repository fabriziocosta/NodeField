import numpy as np
import torch
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import assignment
from conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling import numpy_cost,device_cost,solve_dense,solve_sparse_union,apply_orders


def test_batched_device_cost_and_production_matching_reference():
    torch.manual_seed(4);B,N,D=5,12,8
    b=dict(p=torch.randn(B,N,D),x=torch.randn(B,N,D),labels=torch.randint(0,4,(B,N)),slots=torch.randint(0,4,(B,N)),n=torch.full((B,),N),adj=torch.randint(0,4,(B,N,N)))
    ref=numpy_cost(b);gpu_style=device_cost(b)
    for a,c in zip(ref,gpu_style):np.testing.assert_allclose(a,c,atol=1e-6,rtol=1e-6)
    orders=[solve_dense(d)[0] for d in ref]
    expected=assignment(b['p'],b['x'],b['labels'],b['adj'],b['slots'],b['n'])
    actual=apply_orders(b,orders)
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,atol=0,rtol=0)


def test_dot_cost_cancels_row_and_column_norm_constants():
    torch.manual_seed(2);B,N,D=4,16,12
    b=dict(p=torch.randn(B,N,D),x=torch.randn(B,N,D),labels=torch.randint(0,4,(B,N)),slots=torch.randint(0,4,(B,N)),n=torch.full((B,),N))
    squared=numpy_cost(b);dot=numpy_cost(b,dot_only=True)
    for i,(a,d) in enumerate(zip(squared,dot)):
        norm=b['p'][i].square().sum(1).numpy()[:,None]/D+b['x'][i].square().sum(1).numpy()[None,:]/D
        np.testing.assert_allclose(a,d+norm,atol=2e-6,rtol=2e-6)
        ya=solve_dense(a)[0];yd=solve_dense(d)[0]
        np.testing.assert_allclose(a[np.arange(N),ya].sum(),a[np.arange(N),yd].sum(),atol=1e-6,rtol=1e-6)


def test_sparse_union_deduplicates_and_falls_back_when_infeasible():
    diag=np.full((5,5),3.);np.fill_diagonal(diag,0.)
    p,fb,edges=solve_sparse_union(diag,1);np.testing.assert_array_equal(p,np.arange(5));assert not fb and edges==5
    bad=np.array([[0.,10.,10.],[.1,10.,10.],[10.,0.,0.]])
    p,fb,edges=solve_sparse_union(bad,1);assert fb and edges<9
    q=solve_dense(bad)[0];np.testing.assert_allclose(bad[np.arange(3),p].sum(),bad[np.arange(3),q].sum())
