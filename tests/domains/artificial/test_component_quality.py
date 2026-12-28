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
    # This structural-discrimination exercise supplies each positive pattern once.
    # Explicitly select the historical threshold-one policy.
    from dataclasses import replace
    specs=[replace(spec,min_support=1) for spec in component_pair_decompositions()]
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


def test_local_endpoint_swap_preserves_degree_labels_and_connectivity():
    from nodefield_notebooks.artificial_quality import degrade_graph
    from collections import Counter
    graph=nx.cycle_graph(12)
    nx.set_node_attributes(graph,{i:i%3 for i in graph},"label")
    nx.set_edge_attributes(graph,{edge:i%3 for i,edge in enumerate(graph.edges)},"label")
    original=set(map(frozenset,graph.edges))
    rng=np.random.default_rng(412)
    changed=0
    for _ in range(20):
        edited=degrade_graph(graph,rng,1,perturbations=("edge_swap",),max_swap_distance=4)
        assert nx.is_connected(edited)
        assert dict(edited.degree())==dict(graph.degree())
        assert dict(edited.nodes(data=True))==dict(graph.nodes(data=True))
        assert Counter(nx.get_edge_attributes(edited,"label").values())==Counter(nx.get_edge_attributes(graph,"label").values())
        added=set(map(frozenset,edited.edges))-original
        if added:
            changed+=1
            assert len(added)==2
            assert all(nx.shortest_path_length(graph,*edge)<=4 for edge in added)
    assert changed==20
    # With distance one, no non-existing original edge is eligible.
    impossible=degrade_graph(graph,rng,1,perturbations=("edge_swap",),max_swap_distance=1)
    assert set(map(frozenset,impossible.edges))==original


def test_node_deletion_preserves_connectivity_and_labels():
    from nodefield_notebooks.artificial_quality import degrade_graph
    graph=nx.path_graph(7)
    nx.set_node_attributes(graph,{i:i%3 for i in graph},"label")
    nx.set_edge_attributes(graph,0,"label")
    rng=np.random.default_rng(8)
    for _ in range(15):
        edited=degrade_graph(graph,rng,1,perturbations=("node_delete",))
        assert len(edited)==6 and nx.is_connected(edited)
        assert set(graph)-set(edited) in ({0},{6})
        assert all(edited.nodes[v]==graph.nodes[v] for v in edited)
    tiny=degrade_graph(nx.path_graph(2),rng,4,perturbations=("node_delete",))
    assert len(tiny)==2


def test_quality_split_audit_counts_realized_heldout_classes(tmp_path,monkeypatch):
    import json
    from nodefield_notebooks import quality_split_audit as audit
    q=[4,3,3,2,1]
    g=training_graph(ArtificialCondition(*q),np.random.default_rng(5),condition_width=5)
    # A counterexample deliberately realizes a held-out base class.
    changed=training_graph(ArtificialCondition(4,3,3,1,1),np.random.default_rng(6),condition_width=5)
    changed.graph.clear()
    from nodefield.training.prepare import Corpus
    monkeypatch.setattr(audit,"saved_split",lambda *a,**kw:[g])
    monkeypatch.setattr(audit,"augmented_artificial_corpus",
        lambda *a,**kw:Corpus(lambda:iter([g,changed]),lambda:iter(()),{"train_count":2}))
    protocol=dict(mixed_pristine=1,degraded_to_pristine=1,seed=1,split=dict(
        train_classes=[q],validation_classes=[[4,3,3,1,1]],heldout_classes=[[3,3,3,2,1]],
        train_count=1,condition_width=5,split="condition-disjoint"))
    path=tmp_path/"protocol.json";path.write_text(json.dumps(protocol))
    r=audit.audit_heldout_overlap(path,tmp_path/"result.json",perturbations=("node_delete",))
    assert r["validation"]["base_overlap_count"]==1
    assert r["validation"]["potentially_ideal_classes"]==1
    assert r["validation"]["strict_unseen_classes"]==0
    assert r["heldout"]["strict_unseen_classes"]==1


def test_condition_disjoint_augmentation_rejects_reserved_base(monkeypatch):
    from nodefield_notebooks import artificial_quality as quality
    from nodefield.training.prepare import Corpus
    rng=np.random.default_rng(5)
    q=[4,3,3,2,1];reserved=[4,3,3,1,1]
    real=training_graph(ArtificialCondition(*q),rng,condition_width=5)
    forbidden=training_graph(ArtificialCondition(*reserved),rng,condition_width=5)
    allowed=training_graph(ArtificialCondition(5,3,3,2,1),rng,condition_width=5)
    forbidden.graph.clear();allowed.graph.clear()
    candidates=iter([forbidden,allowed])
    monkeypatch.setattr(quality,"_counterexample",lambda *args:next(candidates))
    corpus=Corpus(lambda:iter([real]),lambda:iter(()),dict(train_count=1,condition_width=5,
                  split="condition-disjoint",heldout_classes=[reserved],validation_classes=[]))
    mixed=quality.augmented_artificial_corpus(corpus,degraded_to_pristine=1,exclude_heldout_base=True)
    assert list(mixed.train())[1] is allowed
    assert mixed.provenance["quality_exclude_heldout_base"]
