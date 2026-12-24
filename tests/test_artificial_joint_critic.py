import numpy as np
from conditional_node_field_graph_generator.experiments.artificial_joint_critic import ArtificialCritic,features,_perturb
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialGrammar

class DummyModel:
    def predict(self,x):return x[:,0]*0+1.


def test_critic_inference_never_calls_grammar_checker(monkeypatch):
    def prohibited(*a,**k):raise AssertionError('checker used at inference')
    monkeypatch.setattr(ArtificialGrammar,'error',prohibited)
    c=ArtificialCritic(DummyModel());l=np.array([0,3,6]);a=np.array([[0,1,0],[1,0,1],[0,1,0]])
    p=c.predict(l,np.stack([a,a]),[3,1,2,1]);np.testing.assert_array_equal(p,[1.,1.])
    assert len(features(l,a,[3,1,2,1]))==210


def test_generic_corruptions_preserve_node_and_edge_count():
    a=np.array([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]],np.int8);l=np.array([0,3,6,8]);t=np.where(a,1+np.maximum(l[:,None]//3,l[None,:]//3),0)
    for kind in ['rewire','labels','mixed','edge_types']:
        ll,b,tt=_perturb(l,a,t,np.random.default_rng(1),kind,3)
        assert len(ll)==len(l) and b.sum()==a.sum() and np.array_equal(b,b.T)
        assert np.array_equal(b>0,tt>0)
