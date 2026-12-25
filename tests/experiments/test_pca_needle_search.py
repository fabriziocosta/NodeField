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
    np.testing.assert_allclose(delta-(delta@pca.components.T)@pca.components,0,atol=1e-5)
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
    assert opt.tell([0,1,2,3,np.inf,np.nan]) if (opt.ask() is not None) else False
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
    chart=PCAChart.fit(domain.conditions(cases[:6]),2)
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
