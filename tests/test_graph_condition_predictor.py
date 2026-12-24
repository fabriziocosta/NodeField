import numpy as np
import networkx as nx
from nsppk import NSPPK
from conditional_node_field_graph_generator.nsppk_graph_embedding import GraphConditionPredictor,NSPPKGraphEmbedding
from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,ConditionFeedback

class ArbitraryEmbedding:
    def transform(self,graphs):return np.array([[len(g),g.number_of_edges()] for g in graphs],float)
class ArbitraryConditionModel:
    def predict(self,x):return np.c_[x[:,0]*.5,x[:,1]+1,x[:,0]-x[:,1]]


def test_generic_reverse_vector_scalar_protocol_equivalence():
    gs=[nx.path_graph(5),nx.cycle_graph(5)];q=np.array([2.5,5.,1.]);p=GraphConditionPredictor(ArbitraryEmbedding(),ArbitraryConditionModel(),[2.,4.,1.]);x=p.embed(gs)
    actual=p.predict_graphs(gs);np.testing.assert_array_equal(actual,p.predict_embeddings(x))
    mse=p.score_candidates(gs,q);b=CandidateFeedbackBatch(condition=q,graphs=gs,actual_descriptor=x)
    scalar=ConditionFeedback([p.feedback_term(q,weight=3.,use_preencoded=True)])
    vector=ConditionFeedback([p.vector_feedback_term(q,weight=3.,use_preencoded=True)])
    np.testing.assert_allclose(scalar.discrepancies(b)['learned_reverse_condition'],3*mse)
    np.testing.assert_allclose(vector.discrepancies(b)['learned_reverse_vector'],3*mse)


def test_integer_label_graph_hash_path_exact():
    gs=[nx.path_graph(5),nx.cycle_graph(7),nx.complete_graph(4)]
    for g in gs:
        nx.set_node_attributes(g,{u:int(u%3) for u in g},'label');nx.set_edge_attributes(g,2,'label')
    kernel=NSPPK(radius=2,distance=4,connector=1,nbits=11,dense=False,parallel=False).fit(gs)
    x=NSPPKGraphEmbedding(kernel).transform(gs)
    np.testing.assert_array_equal(x.toarray(),kernel.transform(gs).toarray())
    assert all(isinstance(d['label'],int) for g in gs for _,d in g.nodes(data=True))


def test_scalar_reverse_condition_retains_batch_axis():
    class ScalarModel:
        def predict(self,x):return x[:,0]
    p=GraphConditionPredictor(ArbitraryEmbedding(),ScalarModel(),[1.])
    a=p.predict_graphs([nx.path_graph(3),nx.path_graph(4)])
    assert a.shape==(2,1)
    np.testing.assert_array_equal(p.score_candidates([nx.path_graph(3),nx.path_graph(4)],[3.]),[0,1])
