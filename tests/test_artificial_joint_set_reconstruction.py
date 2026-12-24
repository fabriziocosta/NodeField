"""Generic artificial reconstruction doesn’t require any motif-specific moves."""
import numpy as np
import networkx as nx
from conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction import solve_generic,graph_from_typed,CriticRankedMoves
from conditional_node_field_graph_generator.reencoding import MoveContext

def test_generic_typed_solver_exact_connected_counts():
    n=8;e=9
    rng=np.random.default_rng(42);p=rng.dirichlet(np.ones(4),size=(n,n));p=.5*(p+p.transpose(1,0,2))
    a,diag=solve_generic(p,np.full(n,2.25),e)
    g=graph_from_typed(a,np.arange(n)%9)
    assert len(g)==n and g.number_of_edges()==e and nx.is_connected(g)
    assert set(a.ravel())<={0,1,2,3}

def test_critic_screen_ranks_a_bounded_generic_move_pool():
    n=8;a=np.zeros((n,n),np.int8)
    for i in range(n-1):a[i,i+1]=a[i+1,i]=1
    class FakeCritic:
        def predict(self,labels,adjacencies,q,edge_types):
            # Generic deterministic preference for less long-range displacement.
            return np.asarray([(b*np.abs(np.arange(n)[:,None]-np.arange(n)[None])).sum() for b in adjacencies])
    moves=CriticRankedMoves(FakeCritic(),np.zeros(n,int),np.ones(4),factor=4)
    ctx=MoveContext(np.ones(n),np.random.default_rng(1),16)
    candidates=list(moves(a,ctx))
    assert len(candidates)<=16 and moves.scored>=len(candidates)
    assert moves.generated>=moves.scored
    for move in candidates:
        b=move.apply(a)
        assert nx.is_connected(nx.from_numpy_array(b>0))
        assert np.count_nonzero(np.triu(b,1))==n-1
