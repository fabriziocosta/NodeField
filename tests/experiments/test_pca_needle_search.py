import numpy as np
import pytest
from types import SimpleNamespace

from nodefield.experiments.shared.continuous_search import PCAChart,CMAES,GaussianSearch
from nodefield.experiments.molecular.pca_needle_search import (
    PCASearchSettings,molecular_conditions,pca_search_needle,
)
from nodefield.experiments.molecular.needle_search import SearchSettings,prepare_needle
from nodefield.pipeline import PopulationSampleResult
from test_needle_search import fixture


def test_pca_chart_preserves_orthogonal_residual_and_whitens_coordinates():
    rng=np.random.default_rng(123)
    x=rng.normal(size=(100,9))*np.arange(1,10)
    pca=PCAChart.fit(x,4)
    a=rng.normal(size=9)
    z=rng.normal(size=(5,4))
    np.testing.assert_allclose(pca.decode(a,np.zeros(4)),a)
    np.testing.assert_allclose(pca.encode(a,pca.decode(a,z),4),z,atol=1e-5)
    delta=pca.decode(a,z)-a
    np.testing.assert_allclose(delta-(delta@pca.components.T)@pca.components,0,atol=3e-5)
    assert pca.training_count==100


def test_cma_es_learns_ellipsoidal_function_and_is_reproducible():
    n=5
    target=np.array([1.,-2.,.5,-.2,1.])
    transform=np.eye(n)
    transform[0,1]=3.
    def solve():
        opt=CMAES(n,16,.6,seed=31)
        best=np.inf
        for _ in range(150):
            x=opt.ask()
            f=np.sum(((x-target)@transform)**2,axis=1)
            best=min(best,f.min())
            assert opt.tell(f)
        return best,opt
    best,opt=solve()
    assert best<1e-5
    assert np.linalg.norm(opt.covariance-np.eye(n))>1e-3
    assert np.linalg.eigvalsh(opt.covariance).min()>0
    _,other=solve()
    np.testing.assert_array_equal(opt.mean,other.mean)


def test_cma_handles_failed_slots_without_fake_fitness():
    opt=CMAES(3,6)
    x=opt.ask()
    with pytest.raises(RuntimeError):
        opt.ask()
    assert not opt.tell([np.inf,np.inf,3.,np.nan,np.inf,np.inf])
    np.testing.assert_array_equal(opt.mean,np.zeros(3))
    assert opt.updates==0
    opt.ask()
    assert opt.tell([0,1,2,3,np.inf,np.nan])
    assert opt.updates==1


def test_greedy_moves_only_when_ranked_candidate_improves():
    opt=GaussianSearch(2,4,greedy=True)
    x=opt.ask()
    assert opt.tell([3.,2.,1.,4.])
    np.testing.assert_equal(opt.mean,x[2])
    previous=opt.mean.copy()
    opt.ask()
    assert not opt.tell([9.,8.,4.,5.])
    np.testing.assert_equal(opt.mean,previous)


def test_molecular_boundary_repair_keeps_valid_count_prefix():
    pca=PCAChart(np.eye(3),np.ones(3),np.ones(3)/3,3,np.array([3,4,0]),np.array([8,20,20]))
    q=molecular_conditions(pca,[5,8,3],[[100,-100,-100],[-100,100,0]])
    assert q.tolist()==[[8.,14.,0.],[3.,6.,3.]]


def test_pca_search_scores_only_unique_real_graphs_and_respects_budget():
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=4,rounds=2,elite_size=1,attempts_per_sample=3,
                       use_feasibility=False,distance="relative_l2")
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    chart=PCAChart.fit([[2,2,1],[3,4,0],[4,6,6],[5,10,3],[6,12,5],[7,14,10]],2)
    class Model:
        domain_adapter=domain
        def __init__(self):self.calls=0
        def generate_population_samples(self,q,*,deduplicator,**kwargs):
            assert q.shape==(4,3)
            self.calls+=1
            g=graphs[5+self.calls]
            deduplicator.fit([])
            kept=deduplicator.filter([g,g])
            assert len(kept)==1
            return PopulationSampleResult((SimpleNamespace(graph=g),None,None,None),
                                          np.array([1,3,3,3]),1,1,0)
    observed=[]
    def oracle(q):
        observed.extend(q.tolist())
        return problem.oracle(q)
    result=pca_search_needle(Model(),problem.available,oracle,cfg,chart,PCASearchSettings(2),
                            strategy="cma",verbose=0)
    assert len(observed)==2
    assert result.rounds[-1].oracle_calls==2
    assert result.rounds[-1].proposals==20
    assert result.rounds[-1].sampling["updates"]==0
    np.testing.assert_equal(np.stack(observed),domain.conditions(cases[6:]))


def test_budget_curve_matches_all_strategies_at_each_prefix():
    import pandas as pd
    from nodefield.experiments.molecular.pca_needle_search import recorded_budget_curves
    summary=pd.DataFrame([
        dict(trial=1,strategy="a",oracle_calls=2,closest_removed=.3),
        dict(trial=1,strategy="b",oracle_calls=3,closest_removed=.3),
        dict(trial=2,strategy="a",oracle_calls=1,closest_removed=.3),
        dict(trial=2,strategy="b",oracle_calls=2,closest_removed=.3)])
    candidates=pd.DataFrame([
        dict(trial=t,strategy=s,oracle_query=i+1,distance=d)
        for t,s,ds in [(1,"a",[.4,.2]),(1,"b",[.4,.5,.1]),(2,"a",[.2]),(2,"b",[.5,.1])]
        for i,d in enumerate(ds)])
    curves=recorded_budget_curves(summary,candidates)
    assert curves.needles.tolist()==[2,2,1,1]
    assert curves.strict_wins.tolist()==[1,0,1,0]


def test_rank_mean_search_averages_elites_without_covariance_adaptation():
    opt=GaussianSearch(2,4,rank_mean=True,seed=17)
    x=opt.ask()
    assert opt.tell([3.,2.,1.,4.])
    assert np.all(opt.mean >= np.minimum(x[1],x[2]))
    assert np.all(opt.mean <= np.maximum(x[1],x[2]))
    np.testing.assert_equal(opt.covariance,np.eye(2))


def test_replicates_spend_actual_graph_queries_not_virtual_point_queries():
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=8,rounds=1,elite_size=1,attempts_per_sample=1,
                       use_feasibility=False,distance="relative_l2")
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    chart=PCAChart.fit([[2,2,1],[3,4,0],[4,6,6],[5,10,3],[6,12,5],[7,14,10]],2)
    class Model:
        domain_adapter=domain
        def generate_population_samples(self,q,**kwargs):
            np.testing.assert_equal(q[::2],q[1::2])
            return PopulationSampleResult(tuple(SimpleNamespace(graph=g) if g is not None else None
                for g in [graphs[6],graphs[7],None,None,None,None,None,None]),np.ones(8,dtype=int),2,2,0)
    result=pca_search_needle(Model(),problem.available,problem.oracle,cfg,chart,
                            PCASearchSettings(2,samples_per_point=2),strategy="cma",verbose=0)
    r=result.rounds[0]
    assert r.oracle_calls==2 and r.proposals==8
    assert r.sampling["points"]==4
    assert r.sampling["point_scores"][0]==min(p.distance for p in r.generated)
    assert r.sampling["point_scores"][1:]==[None,None,None]


def test_pca_rejects_degenerate_training_directions():
    x=np.arange(1,10,dtype=float)[:,None]*np.array([[1,2,3]])
    with pytest.raises(ValueError,match="nonzero variance"):
        PCAChart.fit(x,2)


def test_audited_panel_rejects_duplicates_and_matches_query_prefix():
    from nodefield.experiments.molecular.needle_reporting import audited_panel,paired_oracle_comparison
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=4,rounds=1,elite_size=1,use_feasibility=False,
                       distance="relative_l2")
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    goal=problem.removed[0].distance
    def record(strategy,ids,distances):
        best=min(distances)
        return dict(trial=1,summary=dict(strategy=strategy,target_index=0,target_smiles=problem.target_smiles,
            closest_removed=goal,closest_available=problem.available[0].distance,
            best_generated=best,oracle_calls=len(ids),proposals=len(ids),beats_removed=best<goal-1e-9,
            beats_available=best<problem.available[0].distance-1e-9,crossing_round=1,
            exact_recovery=False,seconds=.1),
            generated=[dict(round=1,smiles=cases[i].smiles,distance=d) for i,d in zip(ids,distances)],
            rounds=[dict(round=1,oracle_calls=len(ids),proposals=len(ids),best_distance=best)])
    a=record("a",[6],[goal*.8])
    b=record("b",[7,6],[goal*1.2,goal*.4])
    tables=audited_panel([a,b],["a","b"],{1:problem},expected_trials=1)
    assert tables["matched"].oracle_budget.tolist()==[1,1]
    assert tables["matched"].beats_removed.tolist()==[True,False]
    pairs=paired_oracle_comparison(tables["summary"],tables["candidates"],"b")
    assert pairs.exclusive_wins.tolist()==[1]
    broken=record("b",[7,7],[goal*1.2,goal*.4])
    with pytest.raises(ValueError,match="Duplicate"):
        audited_panel([a,broken],["a","b"],{1:problem})


def test_visible_covariance_shrinkage_is_positive_and_trace_matched():
    from nodefield.experiments.molecular.pca_needle_search import visible_covariance
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=4,rounds=1,elite_size=1,use_feasibility=False)
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    chart=PCAChart.fit([[2,2,1],[3,4,0],[4,6,6],[5,10,3],[6,12,5],[7,14,10]],2)
    C=visible_covariance(chart,problem.available[0].descriptor,problem.available,2,.5)
    assert np.trace(C)==pytest.approx(2)
    assert np.linalg.eigvalsh(C).min()>=.5-1e-12
    opt=CMAES(2,6,covariance=C)
    np.testing.assert_equal(opt.covariance,C)
    with pytest.raises(ValueError,match="positive definite"):
        CMAES(2,6,covariance=np.zeros((2,2)))


def test_pca_geometry_is_posthoc_and_virtual_affine_optimum_not_worse_than_anchor():
    from nodefield.experiments.molecular.pca_needle_search import pca_geometry_diagnostics
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=4,rounds=1,elite_size=1,use_feasibility=False)
    chart=PCAChart.fit([[2,2,1],[3,4,0],[4,6,6],[5,10,3],[6,12,5],[7,14,10]],2)
    out=pca_geometry_diagnostics(domain,cases[:6],cfg,chart,dimensions=(1,2),target_indices=[0,1])
    assert len(out)==4
    assert np.all(out.ideal_affine_virtual_distance <= out.initial_virtual_distance+1e-6)
    assert np.all(out.target_displacement_energy_fraction.between(0,1))


def test_nelder_mead_regular_simplex_converges_on_quadratic():
    from nodefield.experiments.shared.continuous_search import NelderMead
    opt=NelderMead(4,.6,seed=17)
    np.testing.assert_allclose(opt.vertices.mean(0),0,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(opt.vertices,axis=1),1.2,atol=1e-12)
    t=np.array([.7,-.5,1.,.3])
    for _ in range(400):
        x=opt.ask()
        opt.tell(np.sum((x-t)**2,axis=1))
    assert opt.values.min()<1e-7
    assert opt.moves>10


def test_nelder_mead_failed_scores_can_be_replaced():
    from nodefield.experiments.shared.continuous_search import NelderMead
    opt=NelderMead(2,sigma=.5)
    opt.ask()
    opt.tell([np.inf,np.inf,np.inf])
    opt.ask()
    opt.tell([.4])
    opt.ask()
    opt.tell([.2])
    assert opt.values.min()==pytest.approx(.2)


def test_simplex_search_counts_only_actual_graph_queries_and_caps_slots():
    from nodefield.experiments.molecular.simplex_needle_search import simplex_search_needle
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=4,rounds=2,elite_size=1,attempts_per_sample=2,use_feasibility=False)
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    chart=PCAChart.fit([[2,2,1],[3,4,0],[4,6,6],[5,10,3],[6,12,5],[7,14,10]],2)
    class Model:
        domain_adapter=domain
        def __init__(self):self.calls=0
        def generate_population_samples(self,q,**kwargs):
            out=[None]*len(q)
            if self.calls<2:
                out[0]=SimpleNamespace(graph=graphs[6+self.calls])
            self.calls+=1
            return PopulationSampleResult(tuple(out),np.full(len(q),2),sum(x is not None for x in out),sum(x is not None for x in out),0)
    m=Model()
    result=simplex_search_needle(m,problem.available,problem.oracle,cfg,chart,PCASearchSettings(2),verbose=0)
    assert result.rounds[-1].oracle_calls==2
    assert result.rounds[-1].proposals==16
    assert len(result.rounds)==2
    assert len({p.smiles for r in result.rounds for p in r.generated})==2


def test_cma_hybrid_uses_local_edits_only_after_two_neural_blocks(monkeypatch):
    from nodefield.experiments.molecular import pca_needle_search as search
    cases,graphs,domain=fixture()
    cfg=SearchSettings(k=4,m=1,samples=4,rounds=3,elite_size=1,attempts_per_sample=1,use_feasibility=False)
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    chart=PCAChart.fit([[2,2,1],[3,4,0],[4,6,6],[5,10,3],[6,12,5],[7,14,10]],2)
    class Model:
        domain_adapter=domain
        def __init__(self):self.calls=0
        def generate_population_samples(self,q,**kwargs):
            g=graphs[6+self.calls]
            self.calls+=1
            return PopulationSampleResult((SimpleNamespace(graph=g),None,None,None),np.ones(4,dtype=int),1,1,0)
    local_calls=[]
    def fake_local(parents,occupied,**kwargs):
        local_calls.append(set(occupied))
        return [],4
    monkeypatch.setattr(search,'sample_local_neighbors',fake_local)
    m=Model()
    result=search.pca_search_needle(m,problem.available,problem.oracle,cfg,chart,
        PCASearchSettings(2),strategy='cma_hybrid',verbose=0)
    assert m.calls==2 and len(local_calls)==1
    assert cases[6].smiles in local_calls[0] and cases[7].smiles in local_calls[0]
    assert result.rounds[-1].proposals==12
    assert result.rounds[-1].oracle_calls==2
