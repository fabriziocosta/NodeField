"""Extra cycle-family check using the real NodeField encoder, heads and ILP."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import time

import networkx as nx
import numpy as np
import torch

from nodefield.experiments.artificial.embedding_mixture_experiment import (
    LocalStructureEmbedding,
    SizeOnlyCondition,
    graph_pool,
    summarize,
)
from nodefield.generation.score_field import ConditionalNodeFieldGenerator, GeneratedNodeBatch
from nodefield.reconstruction.score_field_decoder import ConditionalNodeFieldGraphDecoder
from nodefield.generation.score_field_graph import ConditionalNodeFieldGraphGenerator


def embedding_signature(embeddings_list, requested):
    """Predecoder motif probes, not proof of a realizable graph.

    Require near-integer degree/core/triangle coordinates and both core and
    triangle sums to agree. Other coordinates are deliberately not checked.
    """
    counts = Counter()
    for x in embeddings_list:
        x = np.asarray(x)
        if x.shape != (8, 12) or not np.isfinite(x).all():
            counts["wrong_shape"] += 1
            continue
        values = x[:, :3]
        rounded = np.rint(values)
        close = np.max(np.abs(values - rounded)) <= .25
        d, t, k = rounded.T
        if not close or np.any((d < 1) | (d > 7)) or np.any((t < 0) | (t > 1)) or np.any((k < 0) | (k > 1)):
            counts["off_support"] += 1
        elif d.sum() != 16:
            counts["wrong_degree_sum"] += 1
        elif k.sum() == 3 and t.sum() == 3 and np.array_equal(t, k):
            counts["cycle3"] += 1
        elif k.sum() == 7 and t.sum() == 0:
            counts["cycle7"] += 1
        else:
            counts["other"] += 1
    counts["missing"] += max(0, requested - len(embeddings_list))
    fractions = {k: counts[k] / requested for k in (
        "cycle3", "cycle7", "wrong_shape", "off_support", "wrong_degree_sum", "other", "missing"
    )}
    tv = 0.5 * sum(abs(fractions[k] - (0.5 if k in ("cycle3", "cycle7") else 0.0))
                   for k in fractions)
    return {"signature_" + k: v for k, v in fractions.items()} | {
        "signature_support": fractions["cycle3"] + fractions["cycle7"],
        "signature_tv": tv,
    }


def adjacency_oracle(generator, graphs):
    """True embeddings + exact degree + true adjacency wiring control."""
    x, conditioning = generator.encode(graphs)
    adjacency = [nx.to_numpy_array(g, nodelist=list(g.nodes()), dtype=float) for g in graphs]
    batch = GeneratedNodeBatch(
        node_embeddings_list=x, node_presence_mask=np.ones((len(graphs), 8), dtype=bool),
        node_degree_predictions=np.stack([a.sum(1).astype(int) for a in adjacency]),
        edge_probability_matrices=adjacency, edge_existence_probabilities=adjacency,
        node_existence_probabilities=np.ones((len(graphs), 8)),
    )
    decoded = generator._decode_generated_nodes(batch, graph_conditioning=conditioning,
                                                feasibility_oracle_candidates_per_attempt=0,
                                                use_ilp_decoder=True)
    return summarize(decoded, len(graphs))


def run_graph_diagnostic(output, *, seeds=(11, 29, 47), n_train=200, n_samples=120,
                         epochs=30, proposal_steps=1500, gentle_only=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        graphs = graph_pool(n_train, seed)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = ConditionalNodeFieldGenerator(
            latent_embedding_dimension=32, number_of_transformer_layers=2,
            transformer_attention_head_count=4, transformer_dropout=0.,
            maximum_epochs=epochs, batch_size=32, enable_early_stopping=False,
            restore_best_checkpoint=False, train_on_all_examples=True,
            sampling_steps=100, sampling_step_size=.025, langevin_noise_scale=.1,
            artifact_root_dir=str(output / "field" / str(seed)),
        )
        g = ConditionalNodeFieldGraphGenerator(
            graph_vectorizer=SizeOnlyCondition(), node_graph_vectorizer=LocalStructureEmbedding(),
            conditional_node_generator_model=model,
            graph_decoder=ConditionalNodeFieldGraphDecoder(verbose=False, n_jobs=1,
                                                           adjacency_time_limit_seconds=5),
            use_embedding_svd=False, use_feasibility_filtering=False, verbose=False,
        )
        fitted_at = time.monotonic()
        g.fit(graphs)
        fit_seconds = time.monotonic() - fitted_at
        start = time.monotonic()
        proposal, history = g.fit_mixture_proposals(
            graphs, components=48, hidden_dim=48, layers=2, heads=4,
            min_scale=.005, max_scale=.5, steps=proposal_steps, batch_size=64, seed=seed + 400,
        )
        proposal_seconds = time.monotonic() - start
        test_graphs = graph_pool(n_samples, seed + 200000)
        conditioning = g.graph_encode(test_graphs)
        clean = LocalStructureEmbedding().transform(test_graphs)
        oracle = adjacency_oracle(g, test_graphs[:20])
        print("adjacency oracle", seed, oracle, flush=True)
        rows.append({"seed": seed, "method": "adjacency_oracle", "n_samples": 20,
                     **embedding_signature(clean[:20],20), **oracle})
        rows.append({"seed": seed, "method": "real_embeddings", "n_samples": n_samples,
                     **embedding_signature(clean,n_samples)})
        variants = ([("proposal",0), ("proposal_gentle2",2), ("proposal_gentle10",10)]
                    if gentle_only else [("score",100), ("proposal",0),
                                         ("proposal_refine10",10), ("proposal_refine60",60)])
        for name, nsteps in variants:
            torch.manual_seed(seed + 100000)
            if name == "score":
                batch = model.predict(conditioning)
                decoded = g._decode_generated_nodes(batch, graph_conditioning=conditioning,
                                                    feasibility_oracle_candidates_per_attempt=0,
                                                    use_ilp_decoder=True)
            else:
                rng = torch.Generator().manual_seed(seed+100000)
                overrides = (dict(refinement_step_size=.001, refinement_noise_scale=0.)
                             if name.startswith("proposal_gentle") else {})
                decoded, batch = g.decode_with_mixture_proposals(
                    conditioning, proposal, refinement_steps=nsteps, generator=rng,
                    return_generated_nodes=True, **overrides,
                )
            row = {"seed": seed, "method": name, "n_samples": n_samples,
                   "field_fit_seconds": fit_seconds, "proposal_fit_seconds": proposal_seconds,
                   "proposal_nll": float(np.mean(history[-50:])),
                   **embedding_signature(batch.node_embeddings_list,n_samples),
                   **summarize(decoded,n_samples)}
            print(row,flush=True)
            rows.append(row)
            (output/"graph_results.json").write_text(json.dumps(rows,indent=2))
    return rows


def unicyclic_catalogue(n=8):
    """Exhaustive connected unicyclic graphs up to isomorphism, for tiny n only."""
    if not 3 <= n <= 8:
        raise ValueError("Exhaustive diagnostic is restricted to 3 <= n <= 8.")
    buckets = {}
    def add(g):
        key = nx.weisfeiler_lehman_graph_hash(g)
        other = buckets.setdefault(key, [])
        if not any(nx.is_isomorphic(g, h) for h in other):
            other.append(g.copy())
    def attach(g):
        if len(g) == n:
            add(g)
            return
        node = len(g)
        for parent in list(g.nodes()):
            g.add_edge(node, parent)
            attach(g)
            g.remove_node(node)
    for cycle in range(3, n + 1):
        attach(nx.cycle_graph(cycle))
    return [g for bucket in buckets.values() for g in bucket]


def nearest_embedding_graph(embeddings, catalogue, features, scaler):
    """Oracle diagnostic: score all graph shapes by optimal node assignment.

    No restriction to the target 3/7 cycle families. Uses the known n and
    edge count of a connected unicyclic graph, so this is deliberately not
    a scalable or production decoder. The purpose is to check information
    recoverability from the proposed node embeddings.
    """
    from scipy.optimize import linear_sum_assignment

    x = np.asarray(embeddings)
    if x.shape != features.shape[1:] or not np.isfinite(x).all():
        return None
    z = scaler.transform(x)
    cost = ((features[:, :, None, :] - z[None, None, :, :]) ** 2).sum(-1)
    scores = []
    for matrix in cost:
        i, j = linear_sum_assignment(matrix)
        scores.append(matrix[i, j].sum())
    return catalogue[int(np.argmin(scores))]


def run_embedding_oracle(output, *, seeds=(11, 29, 47), n_train=200, n_samples=120,
                         proposal_steps=1500):
    """Separate graph-feature experiment: independent vs sequential, same oracle."""
    from sklearn.preprocessing import MinMaxScaler
    from nodefield.generation.conditional_mixture_proposal import (
        ConditionalMixtureProposal,
        fit_mixture_proposal,
    )

    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    catalogue = unicyclic_catalogue()
    print("Catalogue size:", len(catalogue), "cycle counts:",
          dict(Counter(len(nx.cycle_basis(g)[0]) for g in catalogue)), flush=True)
    rows = []
    vectorizer = LocalStructureEmbedding()
    catalogue_raw = np.stack(vectorizer.transform(catalogue))
    for seed in seeds:
        train = np.stack(vectorizer.transform(graph_pool(n_train, seed)))
        test = np.stack(vectorizer.transform(graph_pool(n_samples, seed+200000)))
        scaler = MinMaxScaler().fit(train.reshape(-1, train.shape[-1]))
        scaled = scaler.transform(train.reshape(-1, train.shape[-1])).reshape(train.shape)
        catalogue_features = scaler.transform(
            catalogue_raw.reshape(-1, catalogue_raw.shape[-1])
        ).reshape(catalogue_raw.shape)
        x = torch.as_tensor(scaled, dtype=torch.float32)
        c = torch.ones(len(x), 1)
        p = torch.ones(x.shape[:2], dtype=torch.bool)
        for name in ("true", "independent", "sequential"):
            if name == "true":
                candidates = test
            else:
                # Same model capacity, dictionary initialization, and budget.
                torch.manual_seed(seed+400)
                model = ConditionalMixtureProposal(x.shape[-1], 1, components=48, hidden_dim=48,
                                                   layers=2, heads=4, min_scale=.005, max_scale=.5)
                fit_mixture_proposal(model, x, c, p, steps=proposal_steps,
                                     independent=name == "independent", seed=seed+400)
                generated = model.sample(torch.ones(n_samples, 1), [8]*n_samples,
                                          generator=torch.Generator().manual_seed(seed+100000),
                                          independent=name == "independent").embeddings.numpy()
                candidates = scaler.inverse_transform(generated.reshape(-1, x.shape[-1])).reshape(generated.shape)
            decoded = [nearest_embedding_graph(a, catalogue, catalogue_features, scaler)
                       for a in candidates]
            row = {"seed": seed, "method": name, "n_samples": n_samples,
                   "catalogue_size": len(catalogue), **embedding_signature(candidates,n_samples),
                   **summarize(decoded,n_samples)}
            print("embedding oracle", row, flush=True)
            rows.append(row)
            (out/"embedding_oracle_results.json").write_text(json.dumps(rows,indent=2))
    return rows
