"""Paired synthetic graph re-encoding benchmarks and conditional generation.

Fit the actual NodeField score-field, sequential mixture and reconstruction
head on training graphs only. The requested conditions are explicit graph
statistics, not a family label or target adjacency. Cache frozen proposals
and exact-count initializers, then apply alternative re-encoders to identical
inputs. See docs/REENCODING_GRAPH_EXPERIMENT.md for protocol and limitations.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from nodefield.generation.score_field import ConditionalNodeFieldGenerator, GraphConditioningBatch
from nodefield.reconstruction.score_field_decoder import ConditionalNodeFieldGraphDecoder
from nodefield.generation.score_field_graph import ConditionalNodeFieldGraphGenerator
from nodefield.reconstruction.proposal_reconstruction import refine_embedding_adjacency
from nodefield.experiments.artificial.embedding_mixture_experiment import LocalStructureEmbedding


# For each requested size, eight training families and one unseen condition.
FAMILIES = (
    "path",
    "branching_tree",
    "star",
    "short_cycle",
    "long_cycle",
    "ring",
    "chord_triangle",
    "chord_open",
)
UNSEEN_FAMILY = "middle_cycle"
FEATURE_NAMES = ("max_degree_fraction", "core_fraction", "triangles_per_node")
SEEDS = (401, 409, 419)


@dataclass(frozen=True)
class Request:
    """A graph-size and interpretable structural-property request."""

    family: str
    n: int

    @property
    def cycle_length(self):
        if self.family == "short_cycle":
            return 3
        if self.family == "long_cycle":
            return self.n - 2
        if self.family == "middle_cycle":
            return self.n // 2
        if self.family == "ring":
            return self.n
        return None

    @property
    def edge_count(self):
        if self.family in ("path", "branching_tree", "star"):
            return self.n - 1
        if self.family.startswith("chord_"):
            return self.n + 1
        return self.n

    @property
    def statistics(self):
        # These are explicit requested scalar values. No reference graph is
        # needed to construct or use the conditioning vector.
        max_degree = 2 if self.family in ("path", "ring") else 3
        if self.family == "star":
            max_degree = self.n - 1
        core = 0 if self.edge_count == self.n - 1 else self.cycle_length
        if self.family.startswith("chord_"):
            core = self.n
        triangles = int(self.family in ("short_cycle", "chord_triangle"))
        return np.array(
            [max_degree / (self.n - 1), core / self.n, triangles / self.n],
            dtype=float,
        )


class StructuralCondition:
    """Three graph-level descriptors (node/edge counts supplied separately)."""

    def fit(self, graphs):
        return self

    def transform(self, graphs):
        return np.asarray([graph_statistics(g) for g in graphs], dtype=float)


def graph_statistics(graph):
    n = len(graph)
    return np.array(
        [
            max(dict(graph.degree()).values()) / max(1, n - 1),
            len(nx.k_core(graph, k=2)) / n,
            sum(nx.triangles(graph).values()) / (3 * n),
        ],
        dtype=float,
    )


def _relabel_iteration_order(graph, rng):
    # Random slot ordering without introducing identifiers into the encoding.
    g = nx.Graph()
    g.add_nodes_from(rng.permutation(list(graph)).tolist(), label="node")
    g.add_edges_from(graph.edges(), label="edge")
    return g


def sample_graph(request, rng):
    """Random family member. Templates with only one shape still randomize slots."""
    n = request.n
    family = request.family
    if n < 8:
        raise ValueError("These families require at least 8 vertices.")
    if family == "path":
        g = nx.path_graph(n)
    elif family == "star":
        g = nx.star_graph(n - 1)
    elif family == "branching_tree":
        # Start with a degree-three branching vertex, then grow random
        # branches subject to maximum degree three.
        g = nx.star_graph(3)
        for v in range(4, n):
            u = rng.choice([u for u, d in g.degree() if d < 3])
            g.add_edge(v, int(u))
    elif family.startswith("chord_"):
        g = nx.cycle_graph(n)
        u = int(rng.integers(n))
        distance = 2 if family == "chord_triangle" else 4
        g.add_edge(u, (u + distance) % n)
    else:
        k = request.cycle_length
        if k is None:
            raise ValueError(f"Unknown family {family}")
        g = nx.cycle_graph(k)
        for v in range(k, n):
            u = rng.choice([u for u, d in g.degree() if d < 3])
            g.add_edge(v, int(u))
    g = _relabel_iteration_order(g, rng)
    np.testing.assert_allclose(graph_statistics(g), request.statistics)
    assert g.number_of_edges() == request.edge_count
    return g


def condition_batch(requests):
    return GraphConditioningBatch(
        graph_embeddings=np.stack([r.statistics for r in requests]),
        node_counts=np.array([r.n for r in requests], dtype=int),
        edge_counts=np.array([r.edge_count for r in requests], dtype=int),
    )


def valid_matrix(a, n, m):
    return (
        a.shape == (n, n)
        and np.array_equal(a, a.T)
        and not np.diag(a).any()
        and np.all((a == 0) | (a == 1))
        and int(a.sum()) == 2 * m
        and nx.is_connected(nx.from_numpy_array(a))
    )


def target_family(graph, request):
    if graph is None:
        return False
    n = request.n
    if len(graph) != n or graph.number_of_edges() != request.edge_count or not nx.is_connected(graph):
        return False
    if request.family.startswith("chord_"):
        # Graph statistics alone do not identify the open chord distance.
        template = nx.cycle_graph(n)
        template.add_edge(0, 2 if request.family == "chord_triangle" else 4)
        return nx.is_isomorphic(graph, template)
    if request.cycle_length is not None:
        cycle = nx.cycle_basis(graph)
        return (
            len(cycle) == 1
            and len(cycle[0]) == request.cycle_length
            and np.isclose(graph_statistics(graph)[0], request.statistics[0])
        )
    # Tree families are defined by their maximum degree, not a single template.
    return nx.is_tree(graph) and np.isclose(graph_statistics(graph)[0], request.statistics[0])


def _basic_features(adjacencies):
    # Exact integer statistics in floating point to exploit BLAS on larger
    # batches. For the sparse <=128 vertex experiments counts are representable.
    a = np.asarray(adjacencies, dtype=np.float32)
    degree = a.sum(-1)
    triangles = ((a @ a) * a).sum(-1) / 2
    core = np.ones(degree.shape, dtype=bool)
    for _ in range(a.shape[1]):
        next_core = core & ((a @ core[..., None]).squeeze(-1) >= 2)
        if np.array_equal(next_core, core):
            break
        core = next_core
    return a, degree, triangles, core


def batched_node_features(adjacencies):
    """Exact vectorized equivalent to LocalStructureEmbedding on these graphs."""
    a, degree, triangles, core = _basic_features(adjacencies)
    leaves = (a @ (degree == 1)[..., None]).squeeze(-1)
    branching = (a @ (degree >= 3)[..., None]).squeeze(-1)
    reached = np.broadcast_to(np.eye(a.shape[1], dtype=bool), a.shape).copy()
    frontier = reached.copy()
    distances = []
    for _ in range(7):
        frontier = ((frontier.astype(np.float32) @ a) > 0) & ~reached
        distances.append(frontier.sum(-1))
        reached |= frontier
    return np.stack([degree, triangles, core, leaves, branching, *distances], -1).astype(float)


def batched_statistics(adjacencies):
    """Three explicit graph conditions, without constructing NetworkX graphs."""
    a, degree, triangles, core = _basic_features(adjacencies)
    return np.stack(
        [
            degree.max(-1) / max(1, a.shape[1] - 1),
            core.mean(-1),
            triangles.sum(-1) / (3 * a.shape[1]),
        ],
        axis=-1,
    ).astype(float)


def matrix_for_graph(g):
    return nx.to_numpy_array(g, nodelist=list(g), dtype=np.int8)


def _array_for_graphs(graphs, n):
    return np.stack(
        [
            nx.to_numpy_array(g, nodelist=list(range(n)), dtype=np.int8)
            if g is not None and set(g) == set(range(n))
            else np.full((n, n), -1, dtype=np.int8)
            for g in graphs
        ]
    )


def _connected_probability_fallback(p, m):
    """Shared deterministic connected initializer (probabilities/count only)."""
    from nodefield.reconstruction.direct_graph_decoder import connected_probability_initialization
    a = connected_probability_initialization(p, int(m)).astype(np.int8, copy=False)
    if not valid_matrix(a, len(p), int(m)):
        raise AssertionError("Shared initializer failed hard graph constraints.")
    return a


def _decode_one(decoder, probabilities, degrees, m):
    # Same exact-count NodeField adjacency solver used by the graph facade,
    # without a per-graph subprocess. Fix all explicitly requested slots.
    n = len(degrees)
    p = (probabilities + probabilities.T) * 0.5
    p = np.asarray(p, dtype=float).copy()
    np.fill_diagonal(p, 0)
    mask = np.ones(n, dtype=bool)
    target = decoder.get_degree_targets(degrees, mask, desired_edge_count=int(m))
    try:
        result = decoder.optimize_adjacency_matrix(
            p, target, target_edge_count=int(m), active_node_mask=mask
        )
    except RuntimeError as exc:
        if "did not produce a feasible solution" not in str(exc):
            raise
        return _connected_probability_fallback(p, m), "mst_fallback_no_feasible_ilp"
    a = np.asarray(result, dtype=np.int8)
    if not valid_matrix(a, n, m):
        return _connected_probability_fallback(p, m), "mst_fallback_invalid_ilp"
    return a, "exact_count_ilp"


def prepare_seed(
    out,
    seed,
    *,
    train_per_family=24,
    samples_per_condition=12,
    clean_per_condition=5,
    epochs=35,
    proposal_steps=1600,
    head_steps=800,
    n_train=(10, 14),
    n_test=(10, 12),
):
    """Fit and cache train-only models and exact same frozen test proposals."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    train = [
        sample_graph(Request(f, n), rng)
        for n in n_train
        for f in FAMILIES
        for _ in range(train_per_family)
    ]
    rng.shuffle(train)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    field = ConditionalNodeFieldGenerator(
        latent_embedding_dimension=32,
        number_of_transformer_layers=2,
        transformer_attention_head_count=4,
        transformer_dropout=0.0,
        maximum_epochs=epochs,
        batch_size=32,
        enable_early_stopping=False,
        restore_best_checkpoint=False,
        train_on_all_examples=True,
        artifact_root_dir=str(out / "field" / str(seed)),
    )
    decoder = ConditionalNodeFieldGraphDecoder(
        verbose=False,
        n_jobs=1,
        solver_threads=1,
        adjacency_time_limit_seconds=5,
        edge_count_slack_penalty=None,
    )
    gen = ConditionalNodeFieldGraphGenerator(
        graph_vectorizer=StructuralCondition(),
        node_graph_vectorizer=LocalStructureEmbedding(),
        conditional_node_generator_model=field,
        graph_decoder=decoder,
        use_embedding_svd=False,
        use_feasibility_filtering=False,
        verbose=False,
    )
    t = time.perf_counter()
    gen.fit(train)
    fit_seconds = time.perf_counter() - t
    print("fit field", seed, round(fit_seconds, 2), "seconds", flush=True)
    t = time.perf_counter()
    proposal, mixture_history = gen.fit_mixture_proposals(
        train,
        components=48,
        hidden_dim=48,
        layers=2,
        heads=4,
        min_scale=0.005,
        max_scale=0.5,
        steps=proposal_steps,
        batch_size=64,
        seed=seed + 400,
    )
    proposal_seconds = time.perf_counter() - t
    print("fit proposal", seed, round(proposal_seconds, 2), "seconds", flush=True)
    t = time.perf_counter()
    head, head_history, noise = gen.fit_proposal_reconstruction(
        train,
        proposal,
        hidden_dim=48,
        layers=2,
        heads=4,
        steps=head_steps,
        batch_size=32,
        seed=seed + 7200,
    )
    head_seconds = time.perf_counter() - t
    print("fit reconstruction head", seed, round(head_seconds, 2), "seconds", flush=True)
    # Validate exact batched node and graph encoders against fitted facade.
    for n in n_train:
        subset = [g for g in train if len(g) == n][:16]
        a = np.stack([matrix_for_graph(g) for g in subset])
        z, c = gen.encode(subset)
        np.testing.assert_allclose(batched_node_features(a), z)
        np.testing.assert_allclose(batched_statistics(a), c.graph_embeddings, atol=1e-7)
    n_scale, n_offset = field.x_scaler.scale_, field.x_scaler.min_
    # The condition vector consists of our three scalar descriptors followed
    # by explicit node and edge counts. Since search preserves those counts,
    # their error is identically zero; score the three requested descriptors separately.
    c_scale, c_offset = field.y_scaler.scale_[:3], field.y_scaler.min_[:3]
    data = {
        "seed": np.asarray(seed),
        "train_sizes": np.asarray(n_train),
        "test_sizes": np.asarray(n_test),
        "node_scale": n_scale,
        "node_offset": n_offset,
        "condition_scale": c_scale,
        "condition_offset": c_offset,
    }
    fit_record = {
        "seed": seed,
        "configuration": {
            "train_per_family": train_per_family,
            "samples_per_condition": samples_per_condition,
            "clean_per_condition": clean_per_condition,
            "epochs": epochs,
            "proposal_steps": proposal_steps,
            "head_steps": head_steps,
            "ilp_time_limit_seconds": 5,
            "initializer_fallback": "maximum_spanning_tree_plus_top_edges",
            "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "networkx_version": nx.__version__,
        },
        "train_graphs": len(train),
        "train_sizes": list(n_train),
        "train_families": list(FAMILIES),
        "field_fit_seconds": fit_seconds,
        "proposal_fit_seconds": proposal_seconds,
        "head_fit_seconds": head_seconds,
        "final_proposal_nll": float(np.mean(mixture_history[-min(50, len(mixture_history)) :])),
        "final_head_loss": float(np.mean(head_history[-min(50, len(head_history)) :])),
        "noise_scale": np.asarray(noise).tolist(),
        "examples": [
            dict(family=f, n=int(n), adjacency=matrix_for_graph(sample_graph(Request(f, n), rng)).tolist())
            for n in n_train for f in FAMILIES
        ],
    }
    device = next(field.model.parameters()).device
    cap = field.model.number_of_rows_per_example
    for n in n_test:
        requests = [
            Request(f, n)
            for f in (*FAMILIES, UNSEEN_FAMILY)
            for _ in range(samples_per_condition)
        ]
        cond = condition_batch(requests)
        scaled_conditions = field._transform_condition_array(field._compose_condition_array(cond))
        # Draw once in public facade. Use reconstruction head's explicit
        # prefix mask and learned probabilities, then exact-count ILP.
        t = time.perf_counter()
        batch = field.predict_with_mixture_proposals(
            cond,
            proposal,
            reconstruction_head=head,
            generator=torch.Generator().manual_seed(seed + 100000 + n),
        )
        fit_record[f"proposal_seconds_n{n}"] = time.perf_counter() - t
        raw = np.stack(batch.node_embeddings_list)
        assert raw.shape[:2] == (len(requests), n)
        assert np.all(batch.node_presence_mask.sum(axis=1) == n)
        target = field.x_scaler.transform(raw.reshape(-1, raw.shape[-1])).reshape(raw.shape)
        data[f"proposal_{n}_families"] = np.asarray([r.family for r in requests])
        data[f"proposal_{n}_target"] = target
        data[f"proposal_{n}_conditions"] = scaled_conditions[:, :3]
        data[f"proposal_{n}_probabilities"] = np.stack(batch.edge_probability_matrices)[:, :n, :n]
        degrees = batch.node_degree_predictions[:, :n]
        data[f"proposal_{n}_degrees"] = degrees

        def init_matrices(split, probs, d, reqs):
            matrices, seconds, status = [], [], []
            for p, v, req in zip(probs, d, reqs):
                start = time.perf_counter()
                a, how = _decode_one(decoder, p, v, req.edge_count)
                seconds.append(time.perf_counter() - start)
                matrices.append(a)
                status.append(how)
            data[f"{split}_{n}_initial"] = np.stack(matrices)
            data[f"{split}_{n}_initial_seconds"] = np.asarray(seconds)
            data[f"{split}_{n}_initializer"] = np.asarray(status)
            fit_record[f"{split}_n{n}_initializer_counts"] = {
                str(k): int(v) for k, v in zip(*np.unique(status, return_counts=True))
            }

        init_matrices("proposal", data[f"proposal_{n}_probabilities"], degrees, requests)
        # Independently exercise the public graph facade with one request
        # per family. Isolate any ILP timeout to that case and report it.
        probe_indices = np.arange(0, len(requests), samples_per_condition)
        probe_ok, agreement, probe_errors = [], [], []
        for probe_num, i in enumerate(probe_indices):
            req = requests[int(i)]
            try:
                sample_graphs, sample_batch = gen.decode_with_mixture_proposals(
                    cond.take([int(i)]),
                    proposal,
                    reconstruction_head=head,
                    generator=torch.Generator().manual_seed(seed + 300000 + n * 100 + probe_num),
                    return_generated_nodes=True,
                )
                public_matrix = _array_for_graphs(sample_graphs, n)[0]
                probe_ok.append(valid_matrix(public_matrix, n, req.edge_count))
                direct, status = _decode_one(
                    decoder, sample_batch.edge_probability_matrices[0][:n, :n],
                    sample_batch.node_degree_predictions[0][:n], req.edge_count
                )
                agreement.append(bool(np.array_equal(public_matrix, direct)))
            except RuntimeError as exc:
                if "did not produce a feasible solution" not in str(exc):
                    raise
                probe_ok.append(False)
                agreement.append(False)
                probe_errors.append(str(exc))
        fit_record[f"facade_probe_count_n{n}"] = int(len(probe_indices))
        fit_record[f"facade_exact_count_rate_n{n}"] = float(np.mean(probe_ok))
        fit_record[f"facade_initial_agreement_n{n}"] = float(np.mean(agreement))
        fit_record[f"facade_probe_errors_n{n}"] = probe_errors
        print("prepared proposal", seed, n, len(requests), flush=True)
        # Isolate reconstruction from generation on clean held-out graph
        # embeddings (independent RNG, no target adjacency in search).
        crng = np.random.default_rng(seed + 800000 + n)
        clean_requests = [
            Request(f, n)
            for f in (*FAMILIES, UNSEEN_FAMILY)
            for _ in range(clean_per_condition)
        ]
        clean_graphs = [sample_graph(r, crng) for r in clean_requests]
        true_a = np.stack([matrix_for_graph(g) for g in clean_graphs])
        clean_raw, clean_cond = gen.encode(clean_graphs)
        np.testing.assert_allclose(batched_node_features(true_a), clean_raw)
        padded = field._build_padded_node_array(clean_raw, cap)
        clean_z, clean_c = field._transform_data(padded, field._compose_condition_array(clean_cond))
        mask = torch.arange(cap, device=device)[None] < n
        mask = mask.expand(len(clean_z), -1)
        with torch.inference_mode():
            d, p = head.predict(
                torch.as_tensor(clean_z, dtype=torch.float32, device=device),
                torch.as_tensor(clean_c, dtype=torch.float32, device=device),
                mask,
            )
        data[f"clean_{n}_families"] = np.asarray([r.family for r in clean_requests])
        data[f"clean_{n}_target"] = clean_z[:, :n]
        data[f"clean_{n}_conditions"] = clean_c[:, :3]
        data[f"clean_{n}_probabilities"] = p.cpu().numpy()[:, :n, :n]
        data[f"clean_{n}_truth"] = true_a
        init_matrices("clean", data[f"clean_{n}_probabilities"], d.cpu().numpy()[:, :n], clean_requests)
        print("prepared clean", seed, n, len(clean_requests), flush=True)
        np.savez_compressed(out / f"graph_seed_{seed}.npz", **data)
        (out / f"graph_seed_{seed}_fit.json").write_text(json.dumps(fit_record, indent=2))
    return fit_record


def _node_loss(a, target, encode):
    z = encode(a[None])[0]
    c = ((z[:, None, :] - target[None, :, :]) ** 2).mean(-1)
    r, col = linear_sum_assignment(c)
    return float(c[r, col].mean())


def _legacy_search(a, target, c_target, encode, encode_c, budget, seed, condition_weight):
    # Concatenating suitably scaled global descriptors gives the identical
    # sum of means objective (up to a positive multiplicative constant).
    if condition_weight:
        factor = np.sqrt(condition_weight * target.shape[-1] / len(c_target))
        augmented_target = np.concatenate(
            (target, np.broadcast_to(c_target * factor, (len(a), len(c_target)))), axis=-1
        )

        def augmented_encode(m):
            return np.concatenate(
                (encode(m), np.broadcast_to(encode_c(m)[:, None] * factor,
                                           (len(m), len(a), len(c_target)))), axis=-1
            )
        target, encode_fn = augmented_target, augmented_encode
    else:
        encode_fn = encode
    return refine_embedding_adjacency(
        a,
        target,
        encode_fn,
        edge_weight=0.0,
        max_evaluations=budget,
        max_iterations=30,
        beam_width=2,
        allow_node_reassignment=True,
        seed=seed,
    )


def _modular_search(a, target, c_target, encode, encode_c, budget, seed, condition_weight, *, targeting=True):
    from nodefield.reconstruction.reencoding import reencode_adjacency
    return reencode_adjacency(
        a,
        target,
        encode,
        edge_weight=0.0,
        condition_target=c_target if condition_weight else None,
        encode_conditions=encode_c if condition_weight else None,
        condition_weight=condition_weight,
        targeting=targeting,
        max_evaluations=budget,
        max_iterations=30,
        beam_width=2,
        allow_node_reassignment=True,
        seed=seed,
    )


def graph_metrics(a, request, target, c_target, encode, encode_c, truth=None):
    valid = valid_matrix(a, request.n, request.edge_count)
    record = {
        "valid": bool(valid),
        "family_match": False,
        "condition_exact": False,
        "node_mse": None,
        "condition_mse": None,
        "isomorphic": None if truth is None else False,
    }
    want = request.statistics
    record.update({f"target_{k}": float(v) for k, v in zip(FEATURE_NAMES, want)})
    record.update(target_degree=int(round(want[0] * (request.n - 1))),
                  target_core=int(round(want[1] * request.n)),
                  target_triangles=int(round(want[2] * request.n)))
    if not valid:
        return record
    g = nx.from_numpy_array(a)
    actual = graph_statistics(g)
    record.update(
        family_match=bool(target_family(g, request)),
        condition_exact=bool(np.allclose(actual, want, atol=1e-7)),
        node_mse=_node_loss(a, target, encode),
        condition_mse=float(np.mean((encode_c(a[None])[0] - c_target) ** 2)),
        isomorphic=None if truth is None else nx.is_isomorphic(g, nx.from_numpy_array(truth)),
    )
    record.update({f"achieved_{k}": float(v) for k, v in zip(FEATURE_NAMES, actual)})
    # Absolute counts are easier to read in plots.
    record.update(
        achieved_degree=max(dict(g.degree()).values()),
        achieved_core=len(nx.k_core(g, k=2)),
        achieved_triangles=sum(nx.triangles(g).values()) // 3,
    )
    return record


def _shape_id(a, representatives):
    """Exact isomorphism class within one requested family-size-method cell."""
    graph = nx.from_numpy_array(a)
    # Degree histograms are a cheap prefilter, not an isomorphism claim.
    signature = tuple(sorted(d for _, d in graph.degree()))
    for i, (other_signature, other) in enumerate(representatives):
        if signature == other_signature and nx.is_isomorphic(graph, other):
            return i
    representatives.append((signature, graph))
    return len(representatives) - 1


def compare_seed(out, seed, *, budgets=(512, 1536), methods=None):
    """Paired graph search benchmark, resumable at seed/split/size/method."""
    out = Path(out)
    d = np.load(out / f"graph_seed_{seed}.npz")
    budgets = tuple(map(int, budgets))
    from nodefield.reconstruction import reencoding as core
    core_hash = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()

    def encode(a):
        return batched_node_features(a) * d["node_scale"] + d["node_offset"]

    def encode_c(a):
        return batched_statistics(a) * d["condition_scale"] + d["condition_offset"]

    # Condition-weight is preset; no holdout labels used to tune it.
    choices = [("initial", 0, 0.0)]
    for budget in budgets:
        choices += [
            ("legacy", budget, 0.0),
            ("modular", budget, 0.0),
            ("legacy_conditioned", budget, 1.0),
            ("modular_conditioned", budget, 1.0),
        ]
        if budget == budgets[0]:
            choices.append(("modular_uniform", budget, 0.0))
            # Predeclared condition-weight sensitivity; main matched
            # comparison stays at weights 0 and 1.
            choices.append(("modular_condition_weight4", budget, 4.0))
    all_rows, examples = [], []
    for n in d["test_sizes"]:
        n = int(n)
        for split in ("proposal", "clean"):
            prefix = f"{split}_{n}_"
            fam = d[prefix + "families"]
            target = d[prefix + "target"]
            c = d[prefix + "conditions"]
            initial = d[prefix + "initial"]
            initial_seconds = d[prefix + "initial_seconds"]
            initializer = d[prefix + "initializer"] if prefix + "initializer" in d else np.repeat("exact_count_ilp", len(initial))
            truth = d[prefix + "truth"] if split == "clean" else None
            requests = [Request(str(f), n) for f in fam]
            true_shapes = [None] * len(requests)
            if truth is not None:
                true_representatives = {}
                for i, (a, req) in enumerate(zip(truth, requests)):
                    true_shapes[i] = _shape_id(a, true_representatives.setdefault(req.family, []))
            for method, budget, weight in choices:
                if method == "modular_condition_weight4" and split != "proposal":
                    continue
                if methods is not None and method not in methods:
                    continue
                name = f"seed{seed}_{prefix}{method}_{budget}"
                rows_json = out / f"{name}.json"
                examples_json = out / f"{name}_examples.json"
                if rows_json.exists() and examples_json.exists():
                    cached = json.loads(rows_json.read_text())
                    if cached and cached[0].get("shape_schema") == 1 and (
                        not method.startswith("modular") or cached[0].get("core_sha256") == core_hash
                    ):
                        all_rows.extend(cached)
                        examples.extend(json.loads(examples_json.read_text()))
                        continue
                rows, pictures = [], []
                supported_shapes = {}
                for i, (a, z, cond, req) in enumerate(zip(initial, target, c, requests)):
                    start = time.perf_counter()
                    result = None
                    if budget and valid_matrix(a, n, req.edge_count):
                        fn = _legacy_search if method.startswith("legacy") else _modular_search
                        kwargs = {"targeting": False} if method == "modular_uniform" else {}
                        result = fn(a, z, cond, encode, encode_c, budget, seed * 10000 + i, weight, **kwargs)
                    duration = time.perf_counter() - start if budget else float(initial_seconds[i])
                    refined = a if result is None else result.adjacency
                    metrics = graph_metrics(refined, req, z, cond, encode, encode_c,
                                             None if truth is None else truth[i])
                    if result is not None and not metrics["valid"]:
                        raise AssertionError("Search violated exact count/connectivity constraint.")
                    # Evaluate same actual objective at start and end, even
                    # when a solver reassigns node identities.
                    node_before = _node_loss(a, z, encode) if valid_matrix(a, n, req.edge_count) else None
                    cond_before = float(np.mean((encode_c(a[None])[0] - cond) ** 2)) if node_before is not None else None
                    before = None if node_before is None else node_before + weight * cond_before
                    after = (None if metrics["node_mse"] is None else
                             metrics["node_mse"] + weight * metrics["condition_mse"])
                    if before is not None and after > before + 1e-8:
                        raise AssertionError("Search worsened assignment-aware objective.")
                    row = {
                        "seed": seed,
                        "split": split,
                        "n": n,
                        "seen_size": bool(n in d["train_sizes"]),
                        "seen_condition_family": req.family != UNSEEN_FAMILY,
                        "family": req.family,
                        "sample": i,
                        "shape_schema": 1,
                        "truth_shape_id": true_shapes[i],
                        "supported_shape_id": _shape_id(refined, supported_shapes.setdefault(req.family, []))
                        if metrics["family_match"] else None,
                        "method": method,
                        "core_sha256": core_hash if method.startswith("modular") else None,
                        "budget": budget,
                        "condition_weight": weight,
                        "requested_edges": req.edge_count,
                        "seconds": duration,
                        "initialization_seconds": float(initial_seconds[i]),
                        "initializer": str(initializer[i]),
                        "evaluated": 0 if result is None else int(result.evaluated),
                        "accepted_moves": 0 if result is None else int(result.accepted_moves),
                        "encoder_batches": getattr(getattr(result, "stats", None), "encoder_batches", None),
                        "proposed_moves": getattr(getattr(result, "stats", None), "proposed", None),
                        "rejected_moves": getattr(getattr(result, "stats", None), "rejected", None),
                        "stop_reason": getattr(getattr(result, "stats", None), "stop_reason", None),
                        "objective_seconds": getattr(getattr(result, "stats", None), "objective_seconds", None),
                        "proposal_seconds": getattr(getattr(result, "stats", None), "proposal_seconds", None),
                        "objective_before": before,
                        "objective_after": after,
                        **metrics,
                    }
                    rows.append(row)
                    # First two draws from each family, predetermined before
                    # looking at scores. Store paired results including misses.
                    if i == 0 or fam[i - 1] != fam[i] or i == 1 or (i > 1 and fam[i - 2] != fam[i]):
                        pictures.append({
                            **row,
                            "initial": a.tolist(),
                            "adjacency": refined.tolist(),
                            "truth": None if truth is None else truth[i].tolist(),
                        })
                rows_json.write_text(json.dumps(rows))
                examples_json.write_text(json.dumps(pictures))
                all_rows.extend(rows)
                examples.extend(pictures)
                print(seed, n, split, method, budget,
                      "support", np.mean([r["family_match"] for r in rows]),
                      "condition", np.mean([r["condition_exact"] for r in rows]),
                      "time", sum(r["seconds"] for r in rows), flush=True)
    return pd.DataFrame(all_rows), examples


def scaling_experiment(out, *, seeds=SEEDS, sizes=(16, 32, 64, 96), budgets=(256, 768)):
    """Larger sparse graph reconstruction from deliberately corrupted topology.

    This is a controlled optimizer stress test, not a generative-model claim.
    Preserve counts/connectivity during perturbation; fixed target node
    embeddings are obtained from the original graph. Use realistic sparse
    structures (preferential-attachment, grid, random tree).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, examples, encoder_records = [], [], []
    from nodefield.reconstruction import reencoding as core
    core_hash = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    for n, seed in ((n, int(s)) for n in sizes for s in seeds):
        rng = np.random.default_rng(seed + n * 1000)
        gs = {
            "preferential_attachment": nx.barabasi_albert_graph(n, 2, seed=seed),
            "random_tree": nx.from_prufer_sequence(rng.integers(n, size=n - 2).tolist()),
            # Rectangular lattice at power-of-two n; cycles and hubs differ
            # substantially from the training families above.
            "grid": nx.convert_node_labels_to_integers(nx.grid_2d_graph(
                4 if n <= 32 else 8, n // (4 if n <= 32 else 8)
            )),
        }
        for family, g in gs.items():
            if len(g) != n:
                continue
            true = matrix_for_graph(g)
            target_raw = batched_node_features(true[None])[0]
            # Fixed domain scales based only on graph size, not the truth.
            scale = np.array([max(1, n - 1), n * n, 1, n, n, *([n] * 7)], float)
            # Sparse domains: degree and triangle counts usually small.
            scale[:2] = [8.0, 8.0]
            target = target_raw / scale
            a = true.copy()
            moves = max(2, n // 5)
            completed = 0
            for _ in range(moves * 100):
                if completed >= moves:
                    break
                e = np.argwhere(np.triu(a, 1))
                f = np.argwhere(np.triu(1 - a, 1))
                u, v = e[rng.integers(len(e))]
                w, z = f[rng.integers(len(f))]
                candidate = a.copy()
                candidate[u, v] = candidate[v, u] = 0
                candidate[w, z] = candidate[z, w] = 1
                if nx.is_connected(nx.from_numpy_array(candidate)):
                    a = candidate
                    completed += 1
            assert valid_matrix(a, n, g.number_of_edges())
            # Same topology, varied slot permutations: benchmark the exact
            # vectorized encoder against its unbatched NetworkX equivalent.
            permutations = [rng.permutation(n) for _ in range(64)]
            matrices = np.stack([a[np.ix_(p, p)] for p in permutations])
            graph_batch = [nx.from_numpy_array(x) for x in matrices]
            t = time.perf_counter()
            slow = LocalStructureEmbedding().transform(graph_batch)
            sequential_seconds = time.perf_counter() - t
            t = time.perf_counter()
            fast = batched_node_features(matrices)
            batch_seconds = time.perf_counter() - t
            np.testing.assert_allclose(fast, slow)
            encoder_records.append(dict(
                seed=seed, n=n, family=family, candidates=len(matrices),
                sequential_seconds=sequential_seconds, batch_seconds=batch_seconds,
                exact_equal=True,
            ))
            c = batched_statistics(true[None])[0]

            def encode(x):
                return batched_node_features(x) / scale

            def encode_c(x):
                return batched_statistics(x)

            initial_loss = _node_loss(a, target, encode)
            for budget in budgets:
                methods = [("modular", _modular_search)]
                if n <= 64:
                    methods.insert(0, ("legacy", _legacy_search))
                for method, fn in methods:
                    start = time.perf_counter()
                    result = fn(a, target, c, encode, encode_c, budget, seed, 0.0)
                    duration = time.perf_counter() - start
                    assert valid_matrix(result.adjacency, n, g.number_of_edges())
                    final_loss = _node_loss(result.adjacency, target, encode)
                    assert final_loss <= initial_loss + 1e-8
                    row = {
                        "seed": seed,
                        "n": n,
                        "family": family,
                        "edges": g.number_of_edges(),
                        "corruption_steps": completed,
                        "method": method,
                        "core_sha256": core_hash if method == "modular" else None,
                        "budget": budget,
                        "seconds": duration,
                        "evaluated": int(result.evaluated),
                        "encoder_batches": getattr(getattr(result, "stats", None), "encoder_batches", None),
                        "proposed_moves": getattr(getattr(result, "stats", None), "proposed", None),
                        "objective_seconds": getattr(getattr(result, "stats", None), "objective_seconds", None),
                        "proposal_seconds": getattr(getattr(result, "stats", None), "proposal_seconds", None),
                        "initial_mse": initial_loss,
                        "final_mse": final_loss,
                        "relative_reduction": (initial_loss - final_loss) / max(1e-12, initial_loss),
                        "isomorphic": nx.is_isomorphic(g, nx.from_numpy_array(result.adjacency)),
                    }
                    rows.append(row)
                    if seed == seeds[0]:
                        examples.append(dict(**row, truth=true.tolist(), initial=a.tolist(),
                                             adjacency=result.adjacency.tolist()))
                    print(row, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "scaling.csv", index=False)
    pd.DataFrame(encoder_records).to_csv(out / "encoder_scaling.csv", index=False)
    (out / "scaling_examples.json").write_text(json.dumps(examples))
    return frame


def counterfactual_steering(
    out, *, seeds=SEEDS, n=12, weights=(0.0, 1.0, 4.0), budget=768, draws=8
):
    """Hold the generated embeddings and initial graph fixed; alter the request.

    This isolates graph-space conditioning from learned conditional generation.
    The new request specifies max degree, core fraction, and triangle count,
    not a target adjacency. Weight 0 ignores the alternative request and is
    the matched control. We report the embedding/conditioning tradeoff,
    not a claim that the proposal alone learned unseen family frequencies.
    """
    out = Path(out)
    records, examples = [], []
    from nodefield.reconstruction import reencoding as core
    core_hash = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    for seed in seeds:
        d = np.load(out / f"graph_seed_{seed}.npz")
        prefix = f"proposal_{n}_"
        ix = np.flatnonzero(d[prefix + "families"] == UNSEEN_FAMILY)[:draws]

        def encode(a):
            return batched_node_features(a) * d["node_scale"] + d["node_offset"]

        def encode_c(a):
            return batched_statistics(a) * d["condition_scale"] + d["condition_offset"]

        for i in ix:
            i = int(i)
            a = d[prefix + "initial"][i]
            z = d[prefix + "target"][i]
            weight_zero_control = None
            for family in ("short_cycle", "middle_cycle", "long_cycle"):
                req = Request(family, n)
                target_condition = req.statistics * d["condition_scale"] + d["condition_offset"]
                for weight in weights:
                    start = time.perf_counter()
                    result = None
                    if valid_matrix(a, n, req.edge_count):
                        result = _modular_search(
                            a, z, target_condition, encode, encode_c, budget,
                            seed * 10000 + i, weight,
                        )
                    elapsed = time.perf_counter() - start
                    refined = a if result is None else result.adjacency
                    if weight == 0.0:
                        if weight_zero_control is None:
                            weight_zero_control = refined.copy()
                        else:
                            np.testing.assert_array_equal(refined, weight_zero_control,
                                err_msg="Weight zero must ignore a changed condition target.")
                    row = {
                        "seed": seed,
                        "sample": i,
                        "n": n,
                        "source_request": UNSEEN_FAMILY,
                        "requested_family": family,
                        "condition_weight": weight,
                        "core_sha256": core_hash,
                        "budget": budget,
                        "evaluated": 0 if result is None else result.evaluated,
                        "seconds": elapsed,
                        **graph_metrics(refined, req, z, target_condition, encode, encode_c),
                    }
                    records.append(row)
                    if seed == seeds[0] and i == int(ix[0]):
                        examples.append(dict(**row, adjacency=refined.tolist(), initial=a.tolist()))
        print("counterfactual", seed, len(ix), "draws", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "counterfactual.csv", index=False)
    (out / "counterfactual_examples.json").write_text(json.dumps(examples))
    return frame


def fast_initializer_experiment(out, *, seeds=SEEDS, budget=512):
    """Paired exact-count ILP versus connected probability initialization.

    Both use the same frozen mixture draw and predicted edge probabilities.
    The faster MST initializer makes no degree-target claim. Compare both
    before and after an identical condition-aware modular search. Include the
    actual measured initialization time, not only refinement time. When an
    ILP times out, its recorded fallback is retained and flagged.
    """
    out = Path(out)
    results = []
    from nodefield.reconstruction import reencoding as core
    core_hash = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    for seed in seeds:
        d = np.load(out / f"graph_seed_{seed}.npz")

        def encode(a):
            return batched_node_features(a) * d["node_scale"] + d["node_offset"]

        def encode_c(a):
            return batched_statistics(a) * d["condition_scale"] + d["condition_offset"]

        for n in d["test_sizes"]:
            n = int(n)
            prefix = f"proposal_{n}_"
            target = d[prefix + "target"]
            c = d[prefix + "conditions"]
            probs = d[prefix + "probabilities"]
            ilp = d[prefix + "initial"]
            ilp_status = d[prefix + "initializer"]
            ilp_time = d[prefix + "initial_seconds"]
            requests = [Request(str(f), n) for f in d[prefix + "families"]]
            existing = out / f"seed{seed}_{prefix}modular_conditioned_{budget}.json"
            paired_ilp = json.loads(existing.read_text()) if existing.exists() else None
            if paired_ilp is not None and (
                not paired_ilp or paired_ilp[0].get("core_sha256") != core_hash
            ):
                paired_ilp = None
            for i, (z, cond, p, a, how, elapsed, req) in enumerate(zip(
                target, c, probs, ilp, ilp_status, ilp_time, requests
            )):
                # Use the same symmetrization as the ILP adapter.
                p = (p + p.T) * 0.5
                np.fill_diagonal(p, 0)
                start = time.perf_counter()
                mst = _connected_probability_fallback(p, req.edge_count)
                mst_time = time.perf_counter() - start
                assert valid_matrix(mst, n, req.edge_count)
                if how != "exact_count_ilp":
                    # A failed ILP uses this very same deterministic utility.
                    np.testing.assert_array_equal(mst, a)
                for name, initial, initial_time in (
                    ("ilp", a, elapsed),
                    ("mst", mst, mst_time),
                ):
                    for refine in (False, True):
                        record = {
                            "seed": seed, "n": n, "sample": i, "family": req.family,
                            "initializer": name, "ilp_status": str(how),
                            "refined": refine, "budget": budget if refine else 0,
                            "initial_seconds": float(initial_time),
                            "core_sha256": core_hash if refine else None,
                        }
                        if refine and name == "ilp" and paired_ilp is not None:
                            # Reuse exactly the measured paired search rather
                            # than re-solving a deterministic identical case.
                            r = paired_ilp[i]
                            assert r["sample"] == i and r["family"] == req.family
                            record.update({
                                k: r[k] for k in (
                                    "valid", "family_match", "condition_exact",
                                    "node_mse", "condition_mse", "evaluated"
                                )
                            })
                            record["refinement_seconds"] = r["seconds"]
                        else:
                            start = time.perf_counter()
                            r = None
                            if refine:
                                r = _modular_search(
                                    initial, z, cond, encode, encode_c, budget,
                                    seed * 10000 + i, 1.0,
                                )
                            refined = initial if r is None else r.adjacency
                            record["refinement_seconds"] = time.perf_counter() - start if refine else 0.0
                            record["evaluated"] = 0 if r is None else r.evaluated
                            record.update(graph_metrics(refined, req, z, cond, encode, encode_c))
                        record["total_seconds"] = (
                            record["initial_seconds"] + record["refinement_seconds"]
                        )
                        assert record["valid"]
                        results.append(record)
            print("fast initializer comparison", seed, n, len(requests), "draws", flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(out / "initializers.csv", index=False)
    return frame


def exact_catalogue_audit(
    out, *, seeds=SEEDS, n=7, edge_counts=(6, 7, 8, 9), draws=6, budgets=(128, 512)
):
    """Exact objective minima over all small unlabelled connected graph shapes.

    Node reassignment is enabled, there are no slot-dependent edge priors,
    and graph-level descriptors are permutation-invariant. Therefore the
    minimum over one representative of every unlabelled connected shape
    equals the minimum over every labelled adjacency of the given size/count.
    This audit measures search regret, not a general optimality guarantee.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_m = {m: [] for m in edge_counts}
    for g in nx.graph_atlas_g():
        if len(g) == n and g.number_of_edges() in by_m and nx.is_connected(g):
            by_m[g.number_of_edges()].append(matrix_for_graph(g))
    from nodefield.reconstruction import reencoding as core
    core_hash = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    scale = np.array([6, 6, 1, 6, 6, *([n] * 7)], dtype=float)

    def encode(x):
        return batched_node_features(x) / scale

    def encode_c(x):
        return batched_statistics(x)

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 900000)
        for m, matrices in by_m.items():
            catalogue = np.stack(matrices)
            z_catalogue = encode(catalogue)
            c_catalogue = encode_c(catalogue)
            for draw in range(draws):
                true_index = int(rng.integers(len(catalogue)))
                target = z_catalogue[true_index].copy()
                split = "clean" if draw % 2 == 0 else "corrupted_embedding"
                if split != "clean":
                    target += rng.normal(0, 0.025, size=target.shape)
                cond = c_catalogue[true_index]
                a = catalogue[int(rng.integers(len(catalogue)))]
                assert valid_matrix(a, n, m)
                node_losses = []
                for z in z_catalogue:
                    costs = ((z[:, None] - target[None]) ** 2).mean(-1)
                    r, c = linear_sum_assignment(costs)
                    node_losses.append(costs[r, c].mean())
                node_losses = np.asarray(node_losses)
                condition_losses = ((c_catalogue - cond[None]) ** 2).mean(-1)
                for weight in (0.0, 1.0):
                    optimum = float((node_losses + weight * condition_losses).min())
                    initial = _node_loss(a, target, encode) + weight * float(
                        ((encode_c(a[None])[0] - cond) ** 2).mean()
                    )
                    for budget in budgets:
                        for method, fn in (("legacy", _legacy_search), ("modular", _modular_search)):
                            start = time.perf_counter()
                            r = fn(a, target, cond, encode, encode_c, budget,
                                   seed * 10000 + m * 100 + draw, weight)
                            seconds = time.perf_counter() - start
                            assert valid_matrix(r.adjacency, n, m)
                            final = _node_loss(r.adjacency, target, encode) + weight * float(
                                ((encode_c(r.adjacency[None])[0] - cond) ** 2).mean()
                            )
                            if final < optimum - 1e-10 or final > initial + 1e-10:
                                raise AssertionError("Search objective outside exact lower/initial upper bound.")
                            rows.append(dict(
                                seed=seed, n=n, edges=m, draw=draw, split=split,
                                catalogue_shapes=len(catalogue), method=method, budget=budget,
                                condition_weight=weight, initial_loss=initial,
                                exact_optimum=optimum, final_loss=final,
                                regret=max(0.0, final - optimum),
                                reached_optimum=bool(final <= optimum + 1e-10),
                                evaluated=int(r.evaluated), seconds=seconds,
                                core_sha256=core_hash if method == "modular" else None,
                            ))
            print("catalogue", seed, m, len(catalogue), "shapes", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "exact_catalogue.csv", index=False)
    return frame


def aggregate(out, destination, seeds=SEEDS, budgets=(512, 1536)):
    """Publish compact reproducible records and predetermined graph examples."""
    out, destination = Path(out), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    frames, pictures, fits = [], [], []
    for seed in seeds:
        rows, examples = compare_seed(out, seed, budgets=budgets)
        frames.append(rows)
        pictures.extend(examples)
        fits.append(json.loads((out / f"graph_seed_{seed}_fit.json").read_text()))
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(destination / "generation_samples.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 0})
    # Visual examples are predetermined: first seed, first draw per family,
    # high budget, and the initial/legacy/modular/conditioned methods.
    shown = [x for x in pictures if x["seed"] == seeds[0]
             and x["method"] in ("initial", "legacy", "modular", "modular_conditioned")
             and x["budget"] in (0, max(budgets))]
    first = {}
    for x in shown:
        key = (x["n"], x["split"], x["family"], x["method"])
        if key not in first or x["sample"] < first[key]["sample"]:
            first[key] = x
    (destination / "generation_examples.json").write_text(
        json.dumps(list(first.values()), separators=(",", ":"))
    )
    (destination / "fit_metadata.json").write_text(json.dumps(fits, indent=2))
    for name in ("scaling", "counterfactual"):
        if (out / f"{name}.csv").exists():
            pd.read_csv(out / f"{name}.csv").to_csv(destination / f"{name}.csv", index=False)
            # Larger stress example matrices can be bulky. Keep the highest
            # budget and selected seed, all methods/families; compress JSON.
            examples = json.loads((out / f"{name}_examples.json").read_text())
            if name == "scaling":
                examples = [x for x in examples if x["budget"] == max(y["budget"] for y in examples)]
            import gzip
            (destination / f"{name}_examples.json.gz").write_bytes(
                gzip.compress(json.dumps(examples, separators=(",", ":")).encode(), mtime=0)
            )
    for name in ("encoder_scaling", "exact_catalogue", "initializers"):
        if (out / f"{name}.csv").exists():
            data = pd.read_csv(out / f"{name}.csv")
            if name == "initializers":
                data.to_csv(destination / f"{name}.csv.gz", index=False,
                            compression={"method": "gzip", "mtime": 0})
            else:
                data.to_csv(destination / f"{name}.csv", index=False)
    return frame


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "compare", "scale", "steer", "oracle", "initializers", "aggregate"])
    p.add_argument("--out", default=".artifacts/reencoding_graph_experiment")
    p.add_argument("--destination", default="docs/experiments/shared/reencoding_graphs")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--train-per-family", type=int, default=24)
    p.add_argument("--samples-per-condition", type=int, default=12)
    p.add_argument("--clean-per-condition", type=int, default=5)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--proposal-steps", type=int, default=1600)
    p.add_argument("--head-steps", type=int, default=800)
    p.add_argument("--budgets", nargs="+", type=int, default=[512, 1536])
    p.add_argument("--methods", nargs="+")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.action == "prepare":
        for seed in args.seeds:
            prepare_seed(args.out, seed, train_per_family=args.train_per_family,
                         samples_per_condition=args.samples_per_condition,
                         clean_per_condition=args.clean_per_condition, epochs=args.epochs,
                         proposal_steps=args.proposal_steps, head_steps=args.head_steps)
    elif args.action == "compare":
        for seed in args.seeds:
            compare_seed(args.out, seed, budgets=args.budgets, methods=args.methods)
    elif args.action == "scale":
        scaling_experiment(args.out, seeds=tuple(args.seeds))
    elif args.action == "steer":
        counterfactual_steering(args.out, seeds=tuple(args.seeds))
    elif args.action == "oracle":
        exact_catalogue_audit(args.out, seeds=tuple(args.seeds))
    elif args.action == "initializers":
        fast_initializer_experiment(args.out, seeds=tuple(args.seeds))
    else:
        aggregate(args.out, args.destination, seeds=tuple(args.seeds), budgets=tuple(args.budgets))


if __name__ == "__main__":
    main()
