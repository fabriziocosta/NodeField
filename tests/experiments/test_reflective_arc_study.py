import numpy as np
import pytest

from nodefield.experiments.molecular.reflective_arc_study import nearby_arcs


def test_nearby_arcs_preserve_counts_and_distinct_pairs():
    q = np.asarray([[8, 16, 2, 7, 0], [8, 16, 7, 0, 2],
                    [8, 16, 0, 2, 7], [9, 18, 2, 7, 0],
                    [9, 18, 7, 0, 2]], dtype=np.float32)
    a = nearby_arcs(q, 4, 123, min_cosine=.4, max_cosine=.999)
    b = nearby_arcs(q, 4, 123, min_cosine=.4, max_cosine=.999)
    assert len(a) == 4
    assert len({tuple(sorted((i,j))) for i,j,_,_ in a}) == len(a)
    for (i,j,t,v), (i2,j2,t2,v2) in zip(a,b):
        assert (i,j,t) == (i2,j2,t2)
        assert i != j and 0 < t < 1
        np.testing.assert_array_equal(q[i,:2], q[j,:2])
        np.testing.assert_array_equal(v[:2], q[i,:2])
        np.testing.assert_allclose(v, (1-t)*q[i]+t*q[j])
        np.testing.assert_array_equal(v,v2)


def test_nearby_arcs_requires_compatible_endpoints():
    q = np.array([[8,16,2],[9,18,5]], dtype=np.float32)
    with pytest.raises(ValueError, match="equal-inventory"):
        nearby_arcs(q, 1, 3)


def test_arc_summary_keeps_failed_queries_in_primary_metric():
    from nodefield.experiments.molecular.reflective_arc_study import arc_summary
    result = arc_summary({"rows":[
        {"valid":True,"cosine":.8,"relative_l2":.3},
        {"valid":False,"cosine":None,"relative_l2":None},
    ],"seconds":.5})
    assert result["requested"] == 2 and result["valid"] == 1
    assert result["all_cosine"] == pytest.approx(.4)
    assert result["valid_cosine"] == pytest.approx(.8)


def test_paired_repeated_seeds_are_aggregated_by_condition():
    from nodefield.experiments.molecular.reflective_arc_study import paired_arc_change
    def evaluation(x,y):
        return {"rows":[{"endpoint_a":i,"endpoint_b":2,"alpha":.5,
                         "valid":True,"cosine":v,"relative_l2":1-v}
                        for i,v in enumerate([x,y])]}
    result=paired_arc_change([evaluation(.9,.6),evaluation(.7,.8)],
                             [evaluation(.5,.5),evaluation(.5,.5)],
                             bootstrap_samples=100)
    assert result["cosine"]["conditions"] == 2
    assert result["cosine"]["mean"] == pytest.approx(.25)


def test_portfolio_splits_the_draw_budget_and_restores_settings():
    from types import SimpleNamespace
    from nodefield.pipeline import PipelineSettings, GenerationSettings
    from nodefield.experiments.molecular.reflective_arc_study import evaluate_arc_portfolio
    class Fake:
        def __init__(self,value):
            self.value=value
            self.settings=PipelineSettings(generation=GenerationSettings(draws=8))
            self.calls=[]
            self.domain_adapter=SimpleNamespace(evaluate=lambda q,c: {"value":c})
        def generate(self,q,seed,use_feasibility):
            self.calls.append((len(q),self.settings.generation.draws,seed,use_feasibility))
            return [self.value]*len(q)
        def _score(self,q,pool): return np.array(pool)
    a,b=Fake(4),Fake(1)
    records=[(0,1,.5,np.array([8,16]))]
    result=evaluate_arc_portfolio(a,b,records,seed=50,draws=4,use_feasibility=False)
    assert a.calls==[(1,2,50,False)] and b.calls==[(1,2,52,False)]
    assert a.settings.generation.draws==b.settings.generation.draws==8
    assert result["rows"][0]["value"]==1
