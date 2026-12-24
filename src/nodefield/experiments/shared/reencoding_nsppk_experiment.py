"""Actual NSPPK + fitted NodeField re-encoding experiment on the Graph Atlas.

The graph atlas is the exhaustive evaluation catalogue, not a retrieval index
for the model. All graphs have seven vertices and 7--10 edges. Split by
(non-isomorphic) atlas graph before fitting. Conditions are only triangle
count, node count and edge count. Generated samples never receive an atlas
graph identity. The exhaustive oracle is for evaluation at this tiny size.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from nodefield.generation.score_field import (
    ConditionalNodeFieldGenerator,
    GeneratedNodeBatch,
    GraphConditioningBatch,
)
from nodefield.generation.score_field_graph import ConditionalNodeFieldGraphGenerator
from nodefield.reconstruction.score_field_decoder import ConditionalNodeFieldGraphDecoder


def triangles(g):
    return sum(nx.triangles(g).values()) // 3


class TriangleCondition:
    """Explicit interpretable scalar condition, separate from NSPPK node features."""
    def fit(self, graphs):
        return self

    def transform(self, graphs):
        return np.asarray([[triangles(g)] for g in graphs], dtype=float)


def graph_atlas():
    pool = {}
    for i, g in enumerate(nx.graph_atlas_g()):
        if len(g) == 7 and nx.is_connected(g) and 7 <= g.number_of_edges() <= 10:
            g = g.copy()
            nx.set_node_attributes(g, "n", "label")
            nx.set_edge_attributes(g, "e", "label")
            pool[i] = g
    return pool


def split_catalogue(pool, seed):
    groups = defaultdict(list)
    for i, g in pool.items():
        groups[g.number_of_edges(), triangles(g)].append(i)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for ids in groups.values():
        ids = rng.permutation(ids)
        n_test = max(1, round(len(ids) * .25))
        test.extend(map(int, ids[:n_test]))
        train.extend(map(int, ids[n_test:]))
    return train, test


def condition_batch(edge_counts, target_triangles):
    n = len(edge_counts)
    return GraphConditioningBatch(
        graph_embeddings=np.asarray(target_triangles, dtype=float).reshape(n, 1),
        node_counts=np.full(n, 7),
        edge_counts=np.asarray(edge_counts),
    )


def graph_from_edges(edges):
    g = nx.Graph()
    g.add_nodes_from(range(7), label="n")
    g.add_edges_from(edges, label="e")
    return g


def graph_loss(gen, x, g, target_condition, weight):
    field = gen.conditional_node_generator_model
    y = field.x_scaler.transform(gen.node_encode([g])[0])
    c = field._transform_condition_array(field._compose_condition_array(gen.graph_encode([g])))[0]
    return float(np.mean((x - y) ** 2) + weight * np.mean((c - target_condition) ** 2))


def catalogue_oracle(xs, c, edge_counts, pool, gen, weight=0.):
    """Exhaustive post-hoc oracle; never access during initialization or search."""
    field = gen.conditional_node_generator_model
    keys = list(pool)
    all_x = np.stack(gen.node_encode(list(pool.values())))
    all_x = field.x_scaler.transform(all_x.reshape(-1, all_x.shape[-1])).reshape(all_x.shape)
    all_c = field._transform_condition_array(field._compose_condition_array(gen.graph_encode(list(pool.values()))))
    all_m = np.asarray([g.number_of_edges() for g in pool.values()])
    result = []
    for x, tc, m in zip(xs, c, edge_counts):
        chosen, best = None, float("inf")
        for i in np.flatnonzero(all_m == m):
            distance = ((all_x[i, :, None, :] - x[None, :, :]) ** 2).mean(-1)
            row, col = linear_sum_assignment(distance)
            loss = distance[row, col].mean() + weight * np.mean((all_c[i] - tc) ** 2)
            if loss < best:
                chosen, best = keys[i], float(loss)
        result.append((chosen, best))
    return result


def graph_id_function(pool):
    # WL hash is only a prefilter; exact isomorphism establishes novelty/identity.
    groups = defaultdict(list)
    for k, g in pool.items():
        groups[nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="label")].append(k)
    def identify(g):
        if g is None:
            return None
        for k in groups[nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="label")]:
            if nx.is_isomorphic(g, pool[k]):
                return k
        return None
    return identify


def prepare(seed, output, *, epochs=16, proposal_steps=1000, head_steps=500,
            draws_per_condition=10, heldout=30):
    """Fit actual NodeField, compress fixed NSPPK features on training only."""
    from nsppk import NodeNSPPK

    pool = graph_atlas()
    train_ids, test_ids = split_catalogue(pool, seed)
    train = [pool[i] for i in train_ids]
    rng = np.random.default_rng(seed + 200)
    held_ids = list(map(int, rng.choice(test_ids, size=min(heldout, len(test_ids)), replace=False)))
    held = [pool[i] for i in held_ids]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    field = ConditionalNodeFieldGenerator(
        latent_embedding_dimension=32, number_of_transformer_layers=2,
        transformer_attention_head_count=4, transformer_dropout=0.,
        maximum_epochs=epochs, batch_size=32, enable_early_stopping=False,
        restore_best_checkpoint=False, train_on_all_examples=True,
        artifact_root_dir=str(output / "field" / str(seed)),
        verbose=False,
    )
    gen = ConditionalNodeFieldGraphGenerator(
        graph_vectorizer=TriangleCondition(),
        node_graph_vectorizer=NodeNSPPK(radius=1, distance=2, connector=0, nbits=10,
                                     dense=False, parallel=False),
        conditional_node_generator_model=field,
        graph_decoder=ConditionalNodeFieldGraphDecoder(
            verbose=False, n_jobs=1, edge_count_slack_penalty=None,
            adjacency_time_limit_seconds=5,
        ),
        use_embedding_svd=True, node_embedding_svd_dimension=32,
        use_feasibility_filtering=False, verbose=False,
    )
    t = time.perf_counter()
    gen.fit(train)
    fit_seconds = time.perf_counter() - t
    print(f"seed={seed}: field fitted in {fit_seconds:.1f}s", flush=True)
    t = time.perf_counter()
    prop, _ = gen.fit_mixture_proposals(
        train, components=48, hidden_dim=48, layers=2, heads=4,
        steps=proposal_steps, batch_size=64, seed=seed + 400,
    )
    head, _, scale = gen.fit_proposal_reconstruction(
        train, prop, hidden_dim=48, layers=2, heads=4,
        steps=head_steps, batch_size=64, seed=seed + 800,
    )
    train_seconds = time.perf_counter() - t
    print(f"seed={seed}: proposal and topology head fitted in {train_seconds:.1f}s", flush=True)
    targets = np.repeat(np.arange(5), draws_per_condition)
    cond = condition_batch(np.full(len(targets), 9), targets)
    t = time.perf_counter()
    initial, generated = gen.decode_with_mixture_proposals(
        cond, prop, reconstruction_head=head, degree_probability_weight=1.,
        return_generated_nodes=True, generator=torch.Generator().manual_seed(seed + 5000),
    )
    generate_seconds = time.perf_counter() - t
    cases = {"generated": (initial, generated, cond, [None] * len(initial))}
    # Evaluate inverse problem on true held-out embeddings separately from generation.
    raw, hold_cond = gen.encode(held)
    xx = np.stack(raw)
    x, cc = field._transform_data(xx, field._compose_condition_array(hold_cond))
    device = next(head.parameters()).device
    for kind, sigma in (("heldout_clean", 0.), ("heldout_noisy", .025)):
        x_in = x + rng.normal(0, sigma, size=x.shape)
        mask = np.ones(x.shape[:2], dtype=bool)
        with torch.inference_mode():
            d, p, dp = head.predict(
                torch.as_tensor(x_in, device=device, dtype=torch.float32),
                torch.as_tensor(cc, device=device, dtype=torch.float32),
                torch.as_tensor(mask, device=device), return_degree_probabilities=True,
            )
        batch = GeneratedNodeBatch(
            node_embeddings_list=list(field._inverse_transform_input(x_in)),
            node_presence_mask=mask, node_existence_probabilities=mask.astype(float),
            node_degree_predictions=d.cpu().numpy(), node_degree_probabilities=dp.cpu().numpy(),
            degree_probability_weight=1., edge_probability_matrices=list(p.cpu().numpy()),
            edge_existence_probabilities=list(p.cpu().numpy()),
        )
        init = gen._decode_generated_nodes(
            batch, graph_conditioning=hold_cond,
            feasibility_oracle_candidates_per_attempt=0, use_ilp_decoder=True,
        )
        # The heldout head has no semantic labels because all training/test
        # nodes are intentionally homogeneous. Restore these constant labels
        # (not unique hidden labels) for agreement with the fixed NSPPK encoder.
        for graph in init:
            if graph is not None:
                nx.set_node_attributes(graph, "n", "label")
                nx.set_edge_attributes(graph, "e", "label")
        cases[kind] = (init, batch, hold_cond, held_ids)
    # Restore constant labels also for generated graphs (no hidden semantic data).
    for graph in initial:
        if graph is not None:
            nx.set_node_attributes(graph, "n", "label")
            nx.set_edge_attributes(graph, "e", "label")
    meta = dict(seed=seed, train_ids=train_ids, test_ids=test_ids, heldout_ids=held_ids,
                fit_seconds=fit_seconds, proposal_head_seconds=train_seconds,
                total_generation_seconds=generate_seconds,
                noise_scale=np.asarray(scale).tolist(), dimensions=int(x.shape[-1]),
                epochs=epochs, proposal_steps=proposal_steps, head_steps=head_steps, draws_per_condition=draws_per_condition, heldout_requested=heldout)
    return pool, gen, cases, meta


def run_seed(seed, output, *, budget=300, epochs=16, proposal_steps=1000,
             head_steps=500, draws_per_condition=10, heldout=30,
             methods=("legacy", "optimized", "cached", "steered", "steered_cached")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pool, gen, cases, meta = prepare(
        seed, output, epochs=epochs, proposal_steps=proposal_steps,
        head_steps=head_steps, draws_per_condition=draws_per_condition, heldout=heldout,
    )
    identify = graph_id_function(pool)
    train_ids = set(meta["train_ids"])
    field = gen.conditional_node_generator_model
    rows = []
    for task, (initial, batch, cond, truth) in cases.items():
        x = [field.x_scaler.transform(xx) for xx in batch.node_embeddings_list]
        cc = field._transform_condition_array(field._compose_condition_array(cond))
        oracle = {w: catalogue_oracle(x, cc, cond.edge_counts, pool, gen, w)
                  for w in (0., 8.)}
        results = {"initial": (initial, [None] * len(initial), 0., 0.)}
        # Share the identical initialized graphs and generated embeddings across arms.
        for method in methods:
            w = 8. if method.startswith("steered") else 0.
            print(f"seed={seed} task={task} method={method} ...", flush=True)
            start = time.perf_counter()
            from nodefield.experiments.shared.historical_binary_refinement import historical_binary_refinement
            refine = (lambda *a, **kw: historical_binary_refinement(gen, *a, **kw)) if method == "legacy" else gen.refine_proposal_graphs
            graphs, reports = refine(
                initial, batch, graph_conditioning=cond, condition_weight=w,
                edge_weight=0., max_evaluations=budget, max_iterations=20,
                beam_width=2, allow_node_reassignment=True, seed=seed,
                **({"encoder_cache_entries": 256} if method in {"cached", "steered_cached"} else {}),
            )
            elapsed = time.perf_counter() - start
            results[method] = (graphs, reports, elapsed, w)
        for method, (graphs, reports, elapsed, w) in results.items():
            for j, (graph, rep) in enumerate(zip(graphs, reports)):
                valid = graph is not None and len(graph) == 7 and nx.is_connected(graph) and graph.number_of_edges() == cond.edge_counts[j]
                key = identify(graph) if valid else None
                loss = graph_loss(gen, x[j], graph, cc[j], w) if valid else None
                cache_info = getattr(rep, "encoder_cache_info", None)
                target = int(cond.graph_embeddings[j, 0])
                tri = triangles(graph) if valid else None
                rows.append(dict(seed=seed, task=task, sample=j, method=method,
                                 requested_edges=int(cond.edge_counts[j]), requested_triangles=target,
                                 triangles=tri, valid=bool(valid), atlas_id=key,
                                 truth_id=truth[j], exact=key == truth[j] if truth[j] is not None else None,
                                 novel=(key not in train_ids) if key is not None else None,
                                 node_mse=graph_loss(gen, x[j], graph, cc[j], 0.) if valid else None,
                                 objective=loss, objective_gap=(loss-oracle[w][j][1]) if valid else None,
                                 condition_weight=w, oracle_atlas_id=oracle[w][j][0],
                                 oracle_objective=oracle[w][j][1],
                                 evaluations=int(rep.evaluated) if rep is not None else 0,
                                 actual_encodes=(int(cache_info.encoded) if cache_info is not None else
                                                 (int(rep.evaluated) if rep is not None else 0)),
                                 cache_exact_hits=(int(cache_info.exact_hits) if cache_info is not None else 0),
                                 cache_isomorphic_hits=(int(cache_info.isomorphic_hits) if cache_info is not None else 0),
                                 cache_lookup_seconds=(cache_info.lookup_seconds if cache_info is not None else 0.),
                                 cache_encoder_seconds=(cache_info.encoder_seconds if cache_info is not None else None),
                                 search_seconds_per_sample=elapsed/len(graphs),
                                 edges=sorted([list(sorted(e)) for e in graph.edges()]) if valid else None))
        print(f"seed={seed} task={task}: {len(initial)} inputs, methods={list(results)}", flush=True)
    payload = dict(metadata=meta, rows=rows, budget=budget, method_names=list(methods))
    path = output / f"nsppk-seed-{seed}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    temporary.replace(path)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 43, 59])
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--proposal-steps", type=int, default=1000)
    p.add_argument("--head-steps", type=int, default=500)
    p.add_argument("--draws-per-condition", type=int, default=10)
    p.add_argument("--heldout", type=int, default=30)
    p.add_argument("--methods", nargs="+", default=["legacy", "optimized", "cached", "steered", "steered_cached"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", action="store_true", help="Reuse only completed seeds with exactly matching configuration.")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for seed in a.seeds:
        path = a.output / f"nsppk-seed-{seed}.json"
        if a.resume and path.exists():
            payload = json.loads(path.read_text())
            meta = payload["metadata"]
            exact_config = (
                payload["budget"] == a.budget and payload["method_names"] == a.methods
                and meta["seed"] == seed and meta["epochs"] == a.epochs
                and meta["proposal_steps"] == a.proposal_steps and meta["head_steps"] == a.head_steps
                and meta.get("draws_per_condition") == a.draws_per_condition
                and meta.get("heldout_requested") == a.heldout
            )
            expected_rows = (1 + len(a.methods)) * (5 * a.draws_per_condition + 2 * len(meta["heldout_ids"]))
            if not exact_config or len(payload["rows"]) != expected_rows:
                raise ValueError(f"Cannot resume with incompatible or incomplete result: {path}")
            print(f"seed={seed}: completed result retained", flush=True)
            continue
        run_seed(seed, a.output, budget=a.budget, epochs=a.epochs,
                 proposal_steps=a.proposal_steps, head_steps=a.head_steps,
                 draws_per_condition=a.draws_per_condition, heldout=a.heldout,
                 methods=tuple(a.methods))


if __name__ == "__main__":
    main()
