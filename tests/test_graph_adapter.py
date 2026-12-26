"""Domain-neutral GraphAdapter works with independent representation choices."""
from pathlib import Path
import numpy as np
import pytest
import torch

from nodefield import GraphAdapter, NSPPKCondition, MetadataCondition, NodeField, FeasibilityDecomposition
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches, write_run_metadata
from nodefield.pipeline import TrainingSettings, GenerationSettings
from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder, labeled_abstract_node_transformer
from nodefield.domains.molecular.study import molecular_graph, molecular_measurements
from nodefield.domains.artificial.study import artificial_condition, artificial_measurements


@pytest.mark.parametrize("domain,representation,context_mode", [
    ("molecular", "nsppk", "sum"),
    ("molecular", "abstract", "linear"),
    ("artificial", "abstract", "nonlinear"),
    ("artificial", "nsppk", "linear"),
])
def test_shared_study_cross_domain_and_representation(tmp_path, domain, representation, context_mode):
    from abstractgraph.operators import neighborhood, cycle
    pytest.importorskip("rdkit")
    pytest.importorskip("nsppk")
    from rdkit import Chem
    from nodefield.domains.molecular.features import ELEMENTS, BONDS
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield.domains.molecular.representation import exact_graph_counts
    from nodefield_notebooks.artificial_data import artificial_corpus
    torch.set_num_threads(1)

    if domain == "molecular":
        examples = [case_from_mol(Chem.MolFromSmiles(s), min_size=3) for s in
                    ("CCCC", "CCCO", "CCCN", "CCCCO", "C1CCCCC1", "CCCCCC")]
        corpus = Corpus(lambda: iter(examples), lambda: iter(examples[:2]),
                         {"train_count": len(examples)}, lambda: iter(examples[:2]))
        to_graph, provider = molecular_graph, NSPPKCondition()
        nlabels, elabels = ELEMENTS, tuple(BONDS.values())
        transformer = labeled_abstract_node_transformer(workers=1) if representation == "abstract" else None
        kwargs = dict(supplied_counts=exact_graph_counts, evaluator=molecular_measurements,
                      node_inventory="enforce", edge_inventory="learn")
    else:
        corpus = artificial_corpus("custom", train_per_class=4, evaluation_target=2,
            split="instance-disjoint", cycle_sizes=[3,4], path_lengths=[1],
            branching_factors=[2], branch_lengths=[1], num_cycles=[1])
        to_graph, provider = lambda g: g, MetadataCondition(artificial_condition)
        nlabels, elabels = range(9), range(3)
        transformer = AbstractStructureNodeEncoder() if representation=="abstract" else None
        kwargs = dict(evaluator=artificial_measurements, feasibility_unlabeled=True)
    study = GraphAdapter(to_graph=to_graph, condition_provider=provider, node_labels=nlabels,
        edge_labels=elabels, node_representation=representation, node_transformer=transformer,
        feasibility_decompositions=(FeasibilityDecomposition("local", neighborhood(radius=1)),
                                    FeasibilityDecomposition("rings", cycle())),
        **kwargs)
    config = ExperimentConfig("shared",capacity=10,embedding_dim=3,width=16,heads=2,layers=1,
        batch_size=3,representation_examples=4,reverse_steps=2,context_mode=context_mode,
        training=TrainingSettings(head_steps=2,node_steps=2),generation=GenerationSettings())
    model,batches=prepare_experiment(study,corpus,config)
    validation=prepare_validation_batches(study,corpus,config)
    history=model.fit(batches,validation_batches=validation,feasibility_examples=corpus.train())
    assert history and type(model.decoder) is GenericTypedDecoder
    assert model.feasibility_estimator.estimator_names==["local","rings"]
    assert model.feasibility_estimator.training_count==corpus.provenance["train_count"]
    if context_mode == "sum":
        batch=next(iter(batches()))
        np.testing.assert_allclose((batch.nodes[:,:,study.local_dim:]*batch.mask[...,None]).sum(1),
                                   batch.goal,atol=1e-4)
    model.save(tmp_path/"model.pkl")
    write_run_metadata(tmp_path,config,history,corpus.provenance,0.)
    loaded=NodeField.load(tmp_path)
    q=loaded.domain_adapter.conditions(list(corpus.heldout()))
    candidates=loaded.generate(q,seed=1,use_feasibility=False)
    assert len(candidates)==len(q)
    assert all(c is not None for c in candidates)
    assert all(set(d["label"] for _,d in c.graph.nodes(data=True)) <= set(nlabels) for c in candidates)


def test_opaque_condition_cannot_assume_additive_identity():
    from nodefield_notebooks.artificial_data import artificial_corpus
    corpus=artificial_corpus("custom",train_per_class=2,split="instance-disjoint",
        cycle_sizes=[3],path_lengths=[1],branching_factors=[2],branch_lengths=[1],num_cycles=[1])
    study=GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
        node_labels=range(9),edge_labels=range(3),node_representation="nsppk")
    with pytest.raises(ValueError,match="Exact sum"):
        study.fit(list(corpus.train()),ExperimentConfig("invalid",context_mode="sum"))


@pytest.mark.parametrize("policy,learn,enforce", [
    ("off", False, False), ("learn", True, False),
    ("enforce", True, True), ("auto", True, None),
])
def test_inventory_policy(policy, learn, enforce):
    study = GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
                       node_labels=range(9), edge_labels=(0,),
                       node_inventory=policy, edge_inventory=policy)
    assert study.learn_node_inventory == study.learn_edge_inventory == learn
    assert study.enforce_node_inventory == study.enforce_edge_inventory == enforce


def test_invalid_inventory_policy():
    with pytest.raises(ValueError, match="Inventory policy"):
        GraphAdapter(condition_provider=MetadataCondition(artificial_condition),
                   node_labels=range(9), edge_labels=(0,), node_inventory="wrong")
