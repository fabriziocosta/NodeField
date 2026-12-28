import networkx as nx
import numpy as np
import pytest
from nodefield import GraphAugmentationSettings, augment_graphs

def labeled_path(n):
    g=nx.path_graph(n)
    nx.set_node_attributes(g,"C","label")
    nx.set_edge_attributes(g,"single","label")
    return g

class Observer:
    observed=True
    def transform(self, graphs):
        return [[len(g),g.number_of_edges()] for g in graphs]

class Support:
    def predict(self, graphs):
        return [len(g)!=4 for g in graphs]

class StubGenerator:
    def __init__(self,**kwargs):
        self.calls=0
    def fit(self, graphs):
        self.calls+=1
        assert len(graphs)==1
    def generate(self,n_samples,**kwargs):
        self.calls+=1
        # Supply one original, one unsupported candidate, one accepted one.
        return [labeled_path(2),labeled_path(4),labeled_path(3)][:n_samples]

def test_augmentation_budget_measurement_and_filtering():
    real=[labeled_path(2)]
    result=augment_graphs(real,decomposition_function=lambda x:x,
          condition_provider=Observer(),feasibility_estimator=Support(),
          settings=GraphAugmentationSettings(augmentation_factor=3,max_nodes=5,batch_size=3,
                      max_total_attempts=3),
          generator_factory=StubGenerator)
    assert result.requested==3 and result.accepted==1 and result.attempts_reserved==3
    assert result.rejected_duplicate==1 and result.rejected_support==1
    assert result.conditions.tolist()==[[3.,2.]] and len(real[0])==2

def test_opaque_condition_rejected_and_factor_zero_noop():
    real=[labeled_path(2)]
    with pytest.raises(ValueError,match="real graph-to-condition"):
        augment_graphs(real,decomposition_function=None,condition_provider=object(),
                       feasibility_estimator=None,settings=GraphAugmentationSettings(augmentation_factor=1))
    r=augment_graphs(real,decomposition_function=None,condition_provider=None,
                     feasibility_estimator=None,settings=GraphAugmentationSettings())
    assert r.accepted==r.requested==0

def test_invalid_settings():
    with pytest.raises(ValueError): GraphAugmentationSettings(augmentation_factor=-1)
    with pytest.raises(ValueError): GraphAugmentationSettings(augmentation_factor=float("inf"))
    with pytest.raises(ValueError): GraphAugmentationSettings(max_total_attempts=0)
