"""Neural graph observer with shared decomposition and no metadata leakage."""
import networkx as nx
import numpy as np
import pytest

from nodefield import GraphConditionRegressor, ResidualMLPRegressor, GraphAdapter, MetadataCondition, NodeField, TrainingSettings
from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches


def test_graph_regressor_uses_shared_decomposition_and_ignores_metadata():
    pytest.importorskip("abstractgraph_ml")
    from abstractgraph_ml.estimators import GraphEstimator
    import torch
    torch.set_num_threads(1)
    from abstractgraph.operators import neighborhood, cycle, add
    decomposition=add(neighborhood(radius=1),cycle(),dedup=False)
    node_transformer=AbstractStructureNodeEncoder(decomposition_function=decomposition)
    observer=GraphConditionRegressor.from_node_transformer(node_transformer,workers=1,
        estimator=ResidualMLPRegressor(width=32,epochs=150,device="cpu",dropout=.0))
    graphs=[nx.path_graph(n) for n in range(3,8)]+[nx.cycle_graph(n) for n in range(3,8)]
    q=np.array([[len(g),g.number_of_edges()-len(g)+1] for g in graphs])
    observer.fit(graphs,q)
    assert isinstance(observer.model,GraphEstimator)
    assert isinstance(observer.model.estimator_,ResidualMLPRegressor)
    assert observer.decomposition_function is decomposition
    assert observer.unlabeled
    pred=observer.predict(graphs)
    from scipy.sparse import vstack,csr_matrix
    direct=observer.model.transformer_.transform(observer._graphs(graphs))
    summed=vstack([csr_matrix(x.sum(0)) for x in node_transformer.transform(graphs)])
    np.testing.assert_allclose(direct.toarray(),summed.toarray())
    for g in graphs:
        g.graph["training_condition"]=[1000,1000]
    np.testing.assert_array_equal(observer.predict(graphs),pred)
    np.testing.assert_array_equal(observer.predict([nx.relabel_nodes(g,{u:u+100 for u in g}) for g in graphs]),pred)
    assert pred.shape==q.shape
    assert np.abs(pred-q).mean()<.7
    assert observer.error(q,graphs).shape==(len(q),)


def test_graph_observer_is_used_by_matching_pipeline(tmp_path):
    pytest.importorskip("abstractgraph_ml")
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield.domains.artificial.study import artificial_condition, artificial_measurements
    import torch
    torch.set_num_threads(1)
    corpus=artificial_corpus("custom",train_per_class=4,evaluation_target=2,
        split="instance-disjoint",cycle_sizes=[3,4],path_lengths=[1],
        branching_factors=[2],branch_lengths=[1],num_cycles=[1])
    transformer=AbstractStructureNodeEncoder()
    observer=GraphConditionRegressor.from_node_transformer(transformer,estimator=ResidualMLPRegressor(width=16,epochs=10,device="cpu"))
    adapter=GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
        node_labels=range(9),edge_labels=range(3),node_representation="abstract",
        node_transformer=transformer,feedback="graph",graph_condition_regressor=observer,
        graph_condition_fit_limit=6,evaluator=artificial_measurements)
    cfg=ExperimentConfig("graph-observer",capacity=10,embedding_dim=3,width=16,heads=2,
        layers=1,batch_size=2,representation_examples=4,reverse_steps=2,context_mode="nonlinear",
        training=TrainingSettings(head_steps=2,node_steps=2),cache_encoded=True)
    model,batches=prepare_experiment(adapter,corpus,cfg)
    validation=prepare_validation_batches(adapter,corpus,cfg)
    model.fit(batches,validation_batches=validation)
    assert observer.training_count==6
    assert model.scorer.embeddings is None and model.scorer.descriptor is None
    assert model.scorer.graph_prediction is not None
    q=adapter.conditions(list(corpus.heldout())[:1])
    candidate=model.generate(q,seed=1,use_feasibility=False)[0]
    expected=model.predict_graph_condition([candidate.graph])
    assert expected.shape==q.shape
    np.testing.assert_allclose(model._score(q[0],[candidate]),observer.error(q,[candidate.graph]),rtol=1e-6)
    restored=NodeField.load(model.save(tmp_path/"model.pkl"))
    np.testing.assert_array_equal(restored.predict_graph_condition([candidate.graph]),expected)
    # Measured outcomes can refit the observer; no neural component changes.
    train=list(corpus.train())
    state={k:v.clone() for k,v in model.backbone.state_dict().items()}
    model.fit_graph_condition(train,adapter.conditions(train))
    assert model.graph_condition_regressor.training_count==len(train)
    assert all(torch.equal(v,model.backbone.state_dict()[k]) for k,v in state.items())


def test_graph_moment_pooling_uses_actual_same_decomposition():
    pytest.importorskip("abstractgraph_ml")
    from nodefield_notebooks.graph_condition_study import node_moment_features
    graphs=[nx.path_graph(n) for n in range(3,8)]
    q=np.array([[len(g),g.number_of_edges()] for g in graphs])
    transformer=AbstractStructureNodeEncoder()
    expected=node_moment_features(transformer,graphs)
    observer=GraphConditionRegressor.from_node_transformer(transformer,
        pooling="moments",workers=1,estimator=ResidualMLPRegressor(width=16,epochs=10,device="cpu")).fit(graphs,q)
    got=observer.model.transformer_.transform(observer._graphs(graphs))
    np.testing.assert_allclose(got.toarray(),expected.toarray())
    assert observer.predict(graphs).shape==q.shape
