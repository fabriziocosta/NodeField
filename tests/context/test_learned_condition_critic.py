import numpy as np
from nodefield.experiments.shared.learned_condition_critic import LearnedConditionCritic

class Adapter:
    def transform(self,x):return np.asarray(x)[:,None]
class Estimator:
    def predict(self,x):return x[:,0]-1

def test_generic_backend_accepts_any_adapter_signature():
    c=LearnedConditionCritic(Adapter(),Estimator())
    np.testing.assert_array_equal(c.predict([0,1,3]),[0,0,2])


def test_domain_neutral_candidate_names_and_extra_kwargs():
    class GraphAdapter:
        def transform(self,l,a,c,actual_q=None):
            assert actual_q=='preencoded'
            return np.asarray(c)[:,None]
    model=LearnedConditionCritic(GraphAdapter(),Estimator())
    expected=np.array([1.,2.])
    np.testing.assert_array_equal(model.score_candidates(None,None,[2,3],actual_q='preencoded'),expected)
    np.testing.assert_array_equal(model.predict(labels=None,adjacencies=None,condition=[2,3],actual_q='preencoded'),expected)
    # Callable adapters need not implement a transform method.
    np.testing.assert_array_equal(LearnedConditionCritic(lambda x:np.asarray(x)[:,None],Estimator()).predict([1,3]),[0,2])
