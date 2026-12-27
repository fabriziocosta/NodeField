import networkx as nx
import numpy as np

from nodefield.domains.artificial.component_quality import (
    observe_artificial_components, ideal_artificial_condition,
    component_quality_against_request, ArtificialComponentCondition, graded_artificial_error)
from nodefield.domains.artificial.grammar import ArtificialCondition
from nodefield_notebooks.artificial_grid import training_graph
from nodefield_notebooks.artificial_data import artificial_corpus
from nodefield_notebooks.artificial_quality import augmented_artificial_corpus


def test_perfect_component_measurement_and_label_invariance():
    rng=np.random.default_rng(18)
    for k in (1,2,3):
        q=[4,3,3,2,k]
        g=training_graph(ArtificialCondition(*q),rng,condition_width=5)
        expected=ideal_artificial_condition(q)
        np.testing.assert_allclose(observe_artificial_components(g).vector(),expected)
        g.graph.clear()
        h=nx.relabel_nodes(g,{u:str(u) for u in g})
        np.testing.assert_allclose(ArtificialComponentCondition().transform([h])[0],expected)
        np.testing.assert_allclose(component_quality_against_request(h,q),np.ones(3))
        assert graded_artificial_error(expected[None],[h])[0]==0


def test_unequal_branch_lengths_have_entropy_penalty():
    q=[4,3,3,2,1]
    # Same mean (2) and branch count (3): irregular lengths 1,2,3.
    g=nx.Graph()
    g.add_node(0,label=6)
    i=1
    for length in (1,2,3):
        last=0
        for _ in range(length):
            g.add_node(i,label=6);g.add_edge(last,i,label=2)
            last=i;i+=1
    obs=observe_artificial_components(g)
    assert obs.branch_counts==(3,)
    assert np.mean(obs.arm_lengths)==2
    assert obs.branch_quality<.01
    assert component_quality_against_request(g,q)[2]<.01


def test_distinct_degraded_examples_and_real_validation():
    corpus=artificial_corpus("custom",train_per_class=4,evaluation_target=2,split="instance-disjoint",
        cycle_sizes=[3,4],path_lengths=[2],branching_factors=[3],branch_lengths=[2],num_cycles=[1])
    mixed=augmented_artificial_corpus(corpus,degraded_fraction=.5,seed=19)
    real=list(corpus.train());both=list(mixed.train())
    assert len(both)==2*len(real)==mixed.provenance["train_count"]
    assert all(g.graph.get("training_condition") is None for g in both[1::2])
    provider=ArtificialComponentCondition()
    q=provider.transform(both)
    assert np.allclose(q[::2,-3:],1)
    assert (q[1::2,-3:]<1).any()
    np.testing.assert_array_equal(q,provider.transform(list(mixed.train())))
    assert len(list(mixed.validation()))==len(list(corpus.validation()))


def test_parameter_support_detects_unequal_components_and_localizes():
    from nodefield_notebooks.component_support_study import fused_cycles,star
    from nodefield.representation.graph_support import ParameterQualityEstimator,component_pair_decompositions
    specs=component_pair_decompositions()
    support=ParameterQualityEstimator(specs,{"cycle_length":("connected_cycle_pairs",),
        "branch_length":("terminal_arm_pairs",)},workers=1)
    positive=[fused_cycles(n,n) for n in range(3,7)]+[star([n]*3) for n in range(1,5)]
    support.fit(positive)
    graphs=[fused_cycles(4,4),fused_cycles(3,5),star([2,2,2]),star([1,1,3])]
    quality=support.predict(graphs)
    assert quality[0,0]==1 and quality[1,0]<1
    assert quality[2,1]==1 and quality[3,1]<1
    counts=support.estimator.violations(graphs)
    local=support.estimator.node_violations(graphs)
    np.testing.assert_allclose(np.stack([v.sum(0) for v in local]),counts)
    np.testing.assert_array_equal(support.estimator.predict(graphs),[True,False,True,False])


def test_three_degraded_per_pristine():
    corpus=artificial_corpus("custom",train_per_class=4,evaluation_target=2,split="instance-disjoint",
        cycle_sizes=[3,4],path_lengths=[2],branching_factors=[3],branch_lengths=[2],num_cycles=[1])
    mixed=augmented_artificial_corpus(corpus,degraded_to_pristine=3,seed=19)
    real=list(corpus.train());both=list(mixed.train())
    assert len(both)==4*len(real)==mixed.provenance["train_count"]
    assert mixed.provenance["degraded_train_count"]==3*len(real)
    assert mixed.provenance["degraded_to_pristine"]==3
    assert sum("training_condition" in g.graph for g in both)==len(real)
    assert len(list(mixed.validation()))==len(list(corpus.validation()))
