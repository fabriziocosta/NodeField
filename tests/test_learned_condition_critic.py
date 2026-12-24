import numpy as np
from conditional_node_field_graph_generator.experiments.learned_condition_critic import LearnedConditionCritic
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import MolecularFeatures,profile,structure_error

class Adapter:
    def transform(self,x):return np.asarray(x)[:,None]
class Estimator:
    def predict(self,x):return x[:,0]-1

def test_generic_backend_accepts_any_adapter_signature():
    c=LearnedConditionCritic(Adapter(),Estimator())
    np.testing.assert_array_equal(c.predict([0,1,3]),[0,0,2])

def test_structural_target_node_permutation_invariant():
    l=np.array([0,1,2,0]);a=np.array([[0,1,0,1],[1,0,1,0],[0,1,0,0],[1,0,0,0]])
    p=profile(l,a);ix=[3,1,0,2];p2=profile(l[ix],a[np.ix_(ix,ix)])
    assert structure_error(p,p2)==0
    other=a.copy();other[0,1]=other[1,0]=2
    assert structure_error(p,profile(l,other))>0

def test_preencoded_graph_vectors_used_without_encoder():
    class ForbiddenKernel:
        def transform(self,g):raise AssertionError('should use supplied exact raw descriptor')
    adapter=MolecularFeatures(ForbiddenKernel(),np.zeros((64,2048)))
    l=np.array([0,1]);a=np.array([[0,1],[1,0]]);q=np.zeros(2048);q[:2]=2
    x=adapter.transform(l,np.stack([a,a]),q,actual_q=np.stack([q,q]))
    assert x.shape==(2,521);np.testing.assert_array_equal(x[0],x[1])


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
