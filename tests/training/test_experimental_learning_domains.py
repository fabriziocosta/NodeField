from dataclasses import replace

import networkx as nx
import numpy as np
import pytest

from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment
from nodefield.pipeline import GenerationSettings, TrainingSettings


def config(mode):
    return ExperimentConfig(
        "reflect-smoke", capacity=24, embedding_dim=6, width=16, layers=1, heads=2,
        batch_size=4, representation_examples=8, reverse_steps=2, context_mode=mode,
        training=TrainingSettings(head_steps=2, node_steps=2, reverse_weight=.005 if mode!="sum" else 0.),
        generation=GenerationSettings(draws=1), cache_encoded=True,
    )


def test_artificial_generated_encoding_uses_actual_graph_without_training_metadata():
    pytest.importorskip("nsppk")
    from nodefield_notebooks.artificial_data import artificial_corpus
    from tests._study_fixtures import artificial_study
    corpus = artificial_corpus("simple", train_per_class=2, heldout_per_class=1)
    model, batches = prepare_experiment(artificial_study(), corpus, config("nonlinear"))
    domain = model.domain_adapter
    model.fit(batches)
    original = next(corpus.train())
    record, = domain.encode([original])
    q = record.condition.copy()
    # Deliberately inconsistent graph metadata and noncontiguous node IDs.
    new = nx.relabel_nodes(original, {u: f"renamed-{u}" for u in original})
    new.graph.clear()
    encoded, = domain.encode_generated([new], [q])
    np.testing.assert_allclose(encoded.nodes, record.nodes)
    np.testing.assert_array_equal(encoded.labels, record.labels)
    np.testing.assert_array_equal(encoded.adjacency, record.adjacency)
    np.testing.assert_array_equal(encoded.condition, q)


def test_molecular_generated_encoding_preserves_actual_labels_and_original_q():
    pytest.importorskip("nsppk")
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from tests._study_fixtures import molecular_study
    from nodefield.domains.molecular.features import typed_graph
    train = [case_from_mol(Chem.MolFromSmiles(s)) for s in
             ("CCCCCC", "CCCCCO", "CCCCCN", "CCCCCCl", "CCOCNC", "CCCOCC", "CCCC(=O)O", "CCNCCC")]
    corpus = Corpus(lambda: iter(train), lambda: iter(()), {"domain": "molecular"})
    model, _ = prepare_experiment(molecular_study(), corpus, config("sum"))
    domain = model.domain_adapter
    example = train[4]
    record, = domain.encode([example])
    g = typed_graph(example.atoms, example.adjacency)
    # The actual raw descriptor of the generated graph is deliberately not
    # the original requested q; the training pair must keep the latter.
    q = record.condition.copy()
    q[-1] += 2
    encoded, = domain.encode_generated([g], [q])
    np.testing.assert_allclose(encoded.nodes, record.nodes, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(encoded.labels, record.labels)
    np.testing.assert_array_equal(encoded.adjacency, record.adjacency)
    np.testing.assert_array_equal(encoded.condition, q)
