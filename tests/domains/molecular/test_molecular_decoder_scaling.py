"""Sparse typed constraints and exact optimized raw-search objective."""
import numpy as np
import pytest
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph, molecule, _incident_pair_indices, _screen_typed_pairs
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS


def test_sparse_candidate_graph_includes_every_node_and_is_connected():
    from scipy.sparse.csgraph import connected_components
    n=60
    i,j=np.triu_indices(n,1)
    odds=np.random.default_rng(230).normal(size=(len(i),3))
    atoms=np.random.default_rng(231).choice([0,0,0,1,2,3],n)
    keep=_screen_typed_pairs(i,j,odds,atoms,4)
    a=np.zeros((n,n),bool);a[i[keep],j[keep]]=True;a|=a.T
    assert connected_components(a,directed=False)[0]==1
    assert keep.sum()<=4*n+n-1
    groups=_incident_pair_indices(i,j,n)
    assert len(groups)==n
    for k,g in enumerate(groups):
        np.testing.assert_array_equal(g,np.flatnonzero((i==k)|(j==k)))


@pytest.mark.parametrize("candidate_limit",[None,1,3,6])
def test_decoder_respects_hard_counts_chemistry_and_degrees(candidate_limit):
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case
    # Include a monovalent halogen, for which higher order bond variables
    # must be fixed to zero without changing feasibility.
    c=parse_case("ClCC1CCCC1")
    n=len(c.atoms);i,j=np.triu_indices(n,1)
    e=np.count_nonzero(c.adjacency[i,j])
    degrees=(c.adjacency>0).sum(1)
    p=np.full((len(i),4),.001)
    p[:,0]=.95;p[c.adjacency[i,j]>0,0]=.01
    p[np.arange(len(i)),c.adjacency[i,j]]= .95
    atoms,a=solve_typed_graph(c.atoms,p,degrees,e,required_edge_count=e,
        required_degrees=degrees,bond_count_prior=[e,0,0],candidate_limit=candidate_limit,time_limit=5.)
    assert a is not None and molecule(atoms,a) is not None
    assert np.count_nonzero(np.triu(a,1))==e
    np.testing.assert_array_equal((a>0).sum(1),degrees)
    assert np.max(a[atoms==ELEMENTS.index("Cl")])==1


def test_constructive_decoder_valid_exact_edge_count_and_deterministic():
    from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import construct_typed_graph
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case
    c=parse_case("CC1CCC(Cl)CC1")
    n=len(c.atoms);i,j=np.triu_indices(n,1)
    e=np.count_nonzero(c.adjacency[i,j])
    prob=np.random.default_rng(27).dirichlet([5,1,1,1],len(i))
    kwargs=dict(required_edge_count=e,bond_count_prior=[e,0,0],restarts=6,seed=914)
    atoms,a=construct_typed_graph(c.atoms,prob,(c.adjacency>0).sum(1),e,**kwargs)
    _,b=construct_typed_graph(c.atoms,prob,(c.adjacency>0).sum(1),e,**kwargs)
    assert a is not None and molecule(atoms,a) is not None
    assert np.count_nonzero(np.triu(a,1))==e
    np.testing.assert_array_equal(a,b)


def test_constructive_decoder_never_relaxes_impossible_edge_count():
    from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import construct_typed_graph
    atoms=np.full(6,ELEMENTS.index("F"),int)
    prob=np.ones((15,4))/4
    _,a=construct_typed_graph(atoms,prob,np.ones(6),5,required_edge_count=5)
    assert a is None


def test_optimized_raw_search_preserves_exact_trajectory_without_artifacts():
    from scipy.sparse import vstack
    from sklearn.preprocessing import StandardScaler
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import parse_case
    from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import AdditiveRawFeatures
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result, encode_raw_search_batch
    from conditional_node_field_graph_generator.experiments.run_molecular_nodefield_conditioning import FieldEvaluation
    train=list(map(parse_case,["CCCCCC","CCCCC(C)C","CCOC(=O)C","CC1CCCC1","C1CCCCC1","CC(C)CC(C)C"]))
    assert all(c is not None for c in train)
    raw=AdditiveRawFeatures(train,1,local_dim=4,root_dim=4)
    scaler=StandardScaler().fit(vstack(raw.node_rows(train)).toarray())
    ev=FieldEvaluation(raw,None,scaler,None,set())
    target=train[4];initial=train[3]
    np.testing.assert_array_equal(target.atoms,initial.atoms)
    z=scaler.transform(raw.node_rows([target])[0].toarray()).astype(np.float32)
    q=raw.graph_rows([target]).toarray()[0].astype(np.float32)
    norm=float(np.linalg.norm(q))
    for graph_only in (False,True):
        batch=[target.adjacency,initial.adjacency]
        a,c=encode_raw_search_batch(ev,initial.atoms,batch,z.shape[-1],norm,graph_only=graph_only,
                                    with_feasibility=True,optimized=False)
        b,d=encode_raw_search_batch(ev,initial.atoms,batch,z.shape[-1],norm,graph_only=graph_only,
                                    with_feasibility=True,optimized=True)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(c,d)
        method="graph_raw_only_feasibility" if graph_only else "graph_raw_plus_feasibility"
        args=(ev,initial.atoms,initial.adjacency,z,q,method,16,914)
        old=raw_search_result(*args,optimized=False,target_loss=None)
        new=raw_search_result(*args,optimized=True,target_loss=None)
        np.testing.assert_array_equal(old.adjacency,new.adjacency)
        assert old.evaluated==new.evaluated
        assert old.final_loss==new.final_loss
        assert old.trace==new.trace


def test_explicit_candidate_mask_never_uses_omitted_edges_or_hidden_fallback():
    n=7;i,j=np.triu_indices(n,1);atoms=np.zeros(n,int)
    prob=np.tile([.2,.7,.05,.05],(len(i),1))
    mask=(j==i+1)
    diagnostics={}
    _,a=solve_typed_graph(atoms,prob,np.full(n,2.),n-1,required_edge_count=n-1,
                         candidate_mask=mask,diagnostics=diagnostics,time_limit=4.)
    assert a is not None and molecule(atoms,a) is not None
    assert not np.any(a[i[~mask],j[~mask]])
    assert diagnostics["restricted"] and not diagnostics["fallback_used"]
    mask[0]=False
    _,a=solve_typed_graph(atoms,prob,np.full(n,2.),n-1,required_edge_count=n-1,
                         candidate_mask=mask,diagnostics=diagnostics,time_limit=4.)
    assert a is None and not diagnostics["fallback_used"]


@pytest.mark.parametrize("n",[6,22])
def test_adaptive_keeps_milp_valid_outcome_and_records_mode(monkeypatch,n):
    from conditional_node_field_graph_generator.experiments import run_molecular_nsppk_conditioning as molecular
    from conditional_node_field_graph_generator.experiments import molecular_constructive_decoder as decoder
    atoms=np.zeros(n,int);i,j=np.triu_indices(n,1);p=np.full((len(i),4),.25)
    a=np.zeros((n,n),np.int8);a[np.arange(n-1),np.arange(1,n)]=1;a+=a.T
    calls=[]
    def milp(*args,**kw):
        calls.append(kw);kw["diagnostics"].update(candidate_pairs=len(i),total_pairs=len(i),milp_calls=1)
        return atoms,a
    def unexpected(*args,**kw):
        raise AssertionError("Constructive fallback must not replace a valid solver result")
    monkeypatch.setattr(molecular,"solve_typed_graph",milp)
    monkeypatch.setattr(decoder,"construct_typed_graph",unexpected)
    info={}
    _,result=decoder.solve_adaptive_typed_graph(atoms,p,np.full(n,2),n-1,required_edge_count=n-1,diagnostics=info)
    np.testing.assert_array_equal(result,a)
    assert info["solver_mode"]==("all_pairs" if n<=20 else "screened")
    assert calls[0].get("candidate_limit")==(None if n<=20 else 8)
    assert info["constructive_called"] is False and info["final_valid"]


def test_adaptive_only_falls_back_on_solver_failure(monkeypatch):
    from conditional_node_field_graph_generator.experiments import run_molecular_nsppk_conditioning as molecular
    from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import solve_adaptive_typed_graph
    n=22;atoms=np.zeros(n,int);i,j=np.triu_indices(n,1)
    p=np.random.default_rng(8).dirichlet([5,1,1,1],len(i))
    def fail(*args,**kw):
        kw["diagnostics"].update(fallback_used=True,milp_calls=2)
        return atoms,None
    monkeypatch.setattr(molecular,"solve_typed_graph",fail)
    info={}
    _,a=solve_adaptive_typed_graph(atoms,p,np.full(n,2),n-1,required_edge_count=n-1,diagnostics=info)
    assert a is not None and molecule(atoms,a) is not None
    assert np.count_nonzero(np.triu(a,1))==n-1
    assert info["screened_full_fallback"] and info["constructive_called"] and info["final_valid"]
    assert info["constructive_reason"]=="no_valid_milp_incumbent"
