"""Matched NodeField ablation on ambiguous synthetic graph conditions."""
from collections import Counter
from pathlib import Path
import random
import time

import networkx as nx
import numpy as np
import pandas as pd
import torch

from ...conditional_node_field_generator import ConditionalNodeFieldGenerator
from ...conditional_node_field_graph_decoder import ConditionalNodeFieldGraphDecoder
from ...conditional_node_field_graph_generator import ConditionalNodeFieldGraphGenerator


class SizeOnlyCondition:
    """No information about the target cycle mode enters the condition."""

    def fit(self, graphs):
        return self

    def transform(self, graphs):
        return np.ones((len(graphs), 1))


class LocalStructureEmbedding:
    """Fixed rooted structural feature map (linear kernel), no learned encoder."""

    def fit(self, graphs):
        return self

    def transform(self, graphs):
        output = []
        for graph in graphs:
            core = nx.k_core(graph, k=2)
            rows = []
            for node in graph:
                distances = nx.single_source_shortest_path_length(graph, node)
                rows.append([
                    graph.degree(node),
                    nx.triangles(graph, node),
                    float(node in core),
                    sum(graph.degree(v) == 1 for v in graph[node]),
                    sum(graph.degree(v) >= 3 for v in graph[node]),
                    *[sum(d == k for d in distances.values()) for k in range(1, 8)],
                ])
            output.append(np.asarray(rows, dtype=float))
        return output


def graph_pool(n_graphs: int, seed: int):
    """Generate balanced 3/7-cycle families, each with eight nodes and edges.

    Args:
        n_graphs: Even number of graphs to generate.
        seed: Independent random seed for attachment and node ordering.

    Returns:
        Randomly ordered graphs with deliberately ambiguous equal conditions.
    """
    if n_graphs < 2 or n_graphs % 2:
        raise ValueError("n_graphs must be positive and even")
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(n_graphs):
        cycle = (3, 7)[i % 2]
        graph = nx.cycle_graph(cycle)
        for node in range(cycle, 8):
            graph.add_edge(node, int(rng.integers(node)))
        # Random iteration order without introducing node identifiers as features.
        perm = rng.permutation(8).tolist()
        reordered = nx.Graph()
        reordered.add_nodes_from(perm)
        reordered.add_edges_from(graph.edges(), label="edge")
        nx.set_node_attributes(reordered, "node", "label")
        graphs.append(reordered)
    rng.shuffle(graphs)
    return graphs


def category(graph):
    """Classify decoded graphs into the two valid modes or a failure category."""
    if graph is None:
        return "missing"
    if graph.number_of_nodes() != 8 or graph.number_of_edges() != 8:
        return "wrong_size"
    if not nx.is_connected(graph) or nx.number_of_selfloops(graph):
        return "invalid"
    length = len(nx.cycle_basis(graph)[0])
    return {3: "cycle3", 7: "cycle7"}.get(length, "other_cycle")


CATEGORIES = ("cycle3", "cycle7", "other_cycle", "wrong_size", "invalid", "missing")


def summarize(graphs, requested):
    """Evaluate all requested samples, counting failures rather than hiding them."""
    counts = Counter(map(category, graphs))
    counts["missing"] += max(0, requested - len(graphs))
    fractions = {k: counts[k] / requested for k in CATEGORIES}
    desired = {"cycle3": 0.5, "cycle7": 0.5}
    unique = []
    for graph in graphs:
        if category(graph) in desired and not any(nx.is_isomorphic(graph, g) for g in unique):
            unique.append(graph)
    return {
        **fractions,
        "support_rate": fractions["cycle3"] + fractions["cycle7"],
        "condition_connected_rate": fractions["cycle3"] + fractions["cycle7"] + fractions["other_cycle"],
        "tv_distance": 0.5 * sum(abs(fractions[k] - desired.get(k, 0.0)) for k in CATEGORIES),
        "unique_in_support": len(unique),
    }


def run_comparison(
    seeds=(11, 29, 47), n_train=200, n_samples=80, epochs=30,
    mixture_weight=1.0, components=16, concentration=16.0,
    sampling_steps=100, artifact_dir=".artifacts/embedding_mixture",
):
    """Train paired models using identical graph pools, budget and sampling seeds.

    Args:
        seeds: Independent training/data seeds, paired across arms.
        n_train: Even number of training graphs per seed.
        n_samples: Requested decoded graphs per arm.
        epochs: Equal fixed training budget, no arm-specific early stopping.
        mixture_weight: Weight of the optional directional mixture objective.
        components: Number of learned prototype directions.
        concentration: Fixed angular concentration.
        sampling_steps: Equal score-field relaxation steps.
        artifact_dir: Root for checkpoints and training artifacts.

    Returns:
        One pandas DataFrame row per seed and arm (no claims of significance).
    """
    records = []
    for seed in seeds:
        graphs = graph_pool(n_train, seed)
        for name, weight in (("baseline", 0.0), ("mixture", mixture_weight)):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = ConditionalNodeFieldGenerator(
                latent_embedding_dimension=32,
                number_of_transformer_layers=2,
                transformer_attention_head_count=4,
                transformer_dropout=0.0,
                maximum_epochs=epochs,
                batch_size=32,
                enable_early_stopping=False,
                restore_best_checkpoint=False,
                train_on_all_examples=True,
                sampling_steps=sampling_steps,
                sampling_step_size=0.025,
                langevin_noise_scale=0.1,
                lambda_embedding_mixture_importance=weight,
                embedding_mixture_components=components,
                embedding_mixture_concentration=concentration,
                artifact_root_dir=str(Path(artifact_dir) / str(seed) / name),
            )
            generator = ConditionalNodeFieldGraphGenerator(
                graph_vectorizer=SizeOnlyCondition(),
                node_graph_vectorizer=LocalStructureEmbedding(),
                conditional_node_generator_model=model,
                graph_decoder=ConditionalNodeFieldGraphDecoder(
                    verbose=False, n_jobs=1, adjacency_time_limit_seconds=5,
                ),
                use_embedding_svd=False,
                use_feasibility_filtering=False,
                verbose=False,
            )
            started = time.perf_counter()
            generator.fit(graphs)
            fit_seconds = time.perf_counter() - started
            # Reset after training so the different parameter counts do not
            # give the ablation an unrelated set of sampling noise draws.
            sample_seed = seed + 100000
            random.seed(sample_seed)
            np.random.seed(sample_seed)
            torch.manual_seed(sample_seed)
            started = time.perf_counter()
            generated = generator.sample(n_samples=n_samples, use_ilp_decoder=True)
            records.append({
                "seed": seed, "arm": name, "weight": weight,
                "fit_seconds": fit_seconds, "sample_seconds": time.perf_counter() - started,
                **summarize(generated, n_samples),
            })
            print(records[-1], flush=True)
    return pd.DataFrame(records)
