"""Paired decoder experiment with fixed mixture draws and explicit oracles."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from nodefield.generation.score_field import ConditionalNodeFieldGenerator, GeneratedNodeBatch
from nodefield.reconstruction.score_field_decoder import ConditionalNodeFieldGraphDecoder
from nodefield.generation.score_field_graph import ConditionalNodeFieldGraphGenerator
from nodefield.experiments.artificial.embedding_mixture_experiment import (
    LocalStructureEmbedding,
    SizeOnlyCondition,
    graph_pool,
    summarize,
)


def edge_array(graphs, n):
    return np.stack([nx.to_numpy_array(g, nodelist=list(g), dtype=np.float32) for g in graphs])


def decoded_array(graphs, n):
    """Preserve slot IDs; invalid results get a sentinel, not reordering."""
    return np.stack(
        [
            nx.to_numpy_array(g, nodelist=list(range(n)), dtype=np.int8)
            if g is not None and set(g) == set(range(n))
            else np.full((n, n), -1, dtype=np.int8)
            for g in graphs
        ]
    )


def base_batch(x, p, degrees):
    count, n, _ = x.shape
    return GeneratedNodeBatch(
        node_embeddings_list=list(x),
        node_presence_mask=np.ones((count, n), dtype=bool),
        node_degree_predictions=degrees,
        edge_probability_matrices=list(p),
        edge_existence_probabilities=list(p),
        node_existence_probabilities=np.ones((count, n)),
    )


def head_metrics(degrees, probabilities, adj):
    true_d = adj.sum(-1)
    i, j = np.triu_indices(adj.shape[1], 1)
    return dict(
        degree_accuracy=float(np.mean(degrees == true_d)),
        all_degrees_accuracy=float(np.mean(np.all(degrees == true_d, axis=1))),
        edge_auc=float(roc_auc_score(adj[:, i, j].ravel(), probabilities[:, i, j].ravel())),
        edge_brier=float(np.mean((probabilities[:, i, j] - adj[:, i, j]) ** 2)),
    )


def generate_inputs(
    output,
    *,
    seed,
    n_train=200,
    n_samples=120,
    epochs=30,
    proposal_steps=1500,
    pool=graph_pool,
    condition_factory=SizeOnlyCondition,
    summary=summarize,
    experiment="original",
):
    """Train only on the training pool, save paired test draws/predictions.

    Baseline oracles use held-out *real* embeddings for correspondence. No
    true graph structure is available or used for generated proposal rows.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    graphs = pool(n_train, seed)
    test = pool(n_samples, seed + 200000)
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
        sampling_steps=100,
        sampling_step_size=0.025,
        langevin_noise_scale=0.1,
        artifact_root_dir=str(output / "field" / str(seed)),
    )
    g = ConditionalNodeFieldGraphGenerator(
        graph_vectorizer=condition_factory(),
        node_graph_vectorizer=LocalStructureEmbedding(),
        conditional_node_generator_model=model,
        graph_decoder=ConditionalNodeFieldGraphDecoder(
            verbose=False, n_jobs=1, adjacency_time_limit_seconds=5
        ),
        use_embedding_svd=False,
        use_feasibility_filtering=False,
        verbose=False,
    )
    start = time.monotonic()
    g.fit(graphs)
    fit_seconds = time.monotonic() - start
    start = time.monotonic()
    proposal, h = g.fit_mixture_proposals(
        graphs,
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
    proposal_seconds = time.monotonic() - start
    train_raw, train_cond = g.encode(graphs)
    test_raw, test_cond = g.encode(test)
    train_raw = np.stack(train_raw)
    test_raw = np.stack(test_raw)
    n = train_raw.shape[1]
    train_adj = edge_array(graphs, n)
    test_adj = edge_array(test, n)
    train_x, train_c = model._transform_data(train_raw, model._compose_condition_array(train_cond))
    test_x, test_c = model._transform_data(test_raw, model._compose_condition_array(test_cond))
    device = next(model.model.parameters()).device
    c = torch.as_tensor(test_c, dtype=torch.float32, device=device)
    x = torch.as_tensor(test_x, dtype=torch.float32, device=device)
    model.model.generate(c, initial_embeddings=x, total_steps=0, use_heads_projection=True)
    clean = model._build_generated_node_batch(test_raw)
    rng = torch.Generator().manual_seed(seed + 100000)
    direct = proposal.sample(c, [n] * n_samples, capacity=n, generator=rng)
    proposed_x = direct.embeddings.detach().cpu().numpy()
    proposed_raw = model._inverse_transform_input(proposed_x)
    model.model.generate(
        c, initial_embeddings=direct.embeddings, total_steps=0, use_heads_projection=True
    )
    proposed = model._build_generated_node_batch(proposed_raw)
    # Compare on identical slots; preserve predicted presence for actual baseline.
    rows = []

    def evaluate(name, batch, truth=False):
        start = time.monotonic()
        decoded = g._decode_generated_nodes(
            batch,
            graph_conditioning=test_cond,
            feasibility_oracle_candidates_per_attempt=0,
            use_ilp_decoder=True,
        )
        row = {
            "seed": seed,
            "experiment": experiment,
            "method": name,
            "n_samples": n_samples,
            "seconds": time.monotonic() - start,
            **(
                summary(decoded, n_samples)
                if experiment == "original"
                else summary(decoded, n_samples, expected_edges=test_cond.edge_counts)
            ),
        }
        if truth:
            row.update(
                head_metrics(
                    batch.node_degree_predictions,
                    np.stack(batch.edge_probability_matrices),
                    test_adj,
                )
            )
            adj = decoded_array(decoded, n)
            row["exact_labeled_adjacency"] = float(np.mean(np.all(adj == test_adj, axis=(1, 2))))
        rows.append(row)
        print(row, flush=True)
        return decoded_array(decoded, n)

    clean_p = np.stack(clean.edge_probability_matrices)
    clean_d = clean.node_degree_predictions
    evaluate("clean_existing", clean, True)
    evaluate("clean_fixed_presence", base_batch(test_raw, clean_p, clean_d), True)
    evaluate(
        "clean_true_degrees", base_batch(test_raw, clean_p, test_adj.sum(-1).astype(int)), True
    )
    evaluate("clean_true_edges", base_batch(test_raw, test_adj, clean_d), True)
    evaluate(
        "clean_both_oracle", base_batch(test_raw, test_adj, test_adj.sum(-1).astype(int)), True
    )
    baseline_adj = evaluate("proposal_existing", proposed)
    fixed = base_batch(
        proposed_raw, np.stack(proposed.edge_probability_matrices), proposed.node_degree_predictions
    )
    fixed_adj = evaluate("proposal_fixed_presence", fixed)
    # Calibration residuals are generated from training conditions, independently of held-out draws.
    tc = torch.as_tensor(train_c, dtype=torch.float32, device=device)
    cal = (
        proposal.sample(
            tc, [n] * len(tc), capacity=n, generator=torch.Generator().manual_seed(seed + 333333)
        )
        .embeddings.detach()
        .cpu()
        .numpy()
    )
    np.savez_compressed(
        output / f"seed_{seed}.npz",
        train_x=train_x,
        train_c=train_c,
        train_adj=train_adj,
        test_x=test_x,
        test_c=test_c,
        test_adj=test_adj,
        proposed_x=proposed_x,
        proposed_raw=proposed_raw,
        calibration_x=cal,
        proposed_p=np.stack(proposed.edge_probability_matrices),
        proposed_d=proposed.node_degree_predictions,
        proposed_presence=proposed.node_presence_mask,
        baseline_adj=baseline_adj,
        fixed_adj=fixed_adj,
        clean_p=clean_p,
        clean_d=clean_d,
        scale=model.x_scaler.scale_,
        offset=model.x_scaler.min_,
        train_counts=train_cond.node_counts,
        train_edges=train_cond.edge_counts,
        test_counts=test_cond.node_counts,
        test_edges=test_cond.edge_counts,
    )
    (output / f"seed_{seed}_baseline.json").write_text(json.dumps(rows, indent=2))
    print(
        "Prepared",
        experiment,
        seed,
        "fit seconds",
        fit_seconds,
        "proposal seconds",
        proposal_seconds,
        flush=True,
    )
    return rows


def structural_features_batch(adjacencies):
    """Vectorized exact equivalent of LocalStructureEmbedding on ordered matrices."""
    a = np.asarray(adjacencies, dtype=np.int16)
    degree = a.sum(-1)
    triangles = np.diagonal((a @ a) @ a, axis1=1, axis2=2) // 2
    in_core = np.ones(degree.shape, dtype=bool)
    for _ in range(a.shape[1]):
        next_core = in_core & ((a @ in_core[..., None]).squeeze(-1) >= 2)
        if np.array_equal(next_core, in_core):
            break
        in_core = next_core
    leaves = (a @ (degree == 1)[..., None]).squeeze(-1)
    branching = (a @ (degree >= 3)[..., None]).squeeze(-1)
    reached = np.broadcast_to(np.eye(a.shape[1], dtype=bool), a.shape).copy()
    frontier = reached.copy()
    distances = []
    for _ in range(7):
        frontier = ((frontier.astype(np.int16) @ a) > 0) & ~reached
        distances.append(frontier.sum(-1))
        reached |= frontier
    return np.stack([degree, triangles, in_core, leaves, branching, *distances], -1).astype(float)


def decode_arrays(
    x,
    probabilities,
    degrees,
    desired_edges,
    *,
    hard_edge_count=False,
    degree_penalty=1e6,
    degree_distributions=None,
    degree_probability_weight=None,
):
    """Same NodeField graph decoder; optional exact conditioning budget."""
    decoder = ConditionalNodeFieldGraphDecoder(
        verbose=False,
        n_jobs=1,
        adjacency_time_limit_seconds=5,
        degree_slack_penalty=degree_penalty,
        edge_count_slack_penalty=None if hard_edge_count else 2.0,
    )
    # Same job-level projection and ILP as decode_adjacency_matrix, but
    # avoid a separate multiprocessing worker per tiny graph. Each solver
    # call still has its own time budget. All slots here are explicitly active.
    mask = np.ones(x.shape[1], dtype=bool)
    matrices = []
    for i, (p, d, m) in enumerate(zip(probabilities, degrees, desired_edges)):
        p = np.asarray(p, dtype=float)
        p = (p + p.T) / 2
        np.fill_diagonal(p, 0.0)
        target = decoder.get_degree_targets(d, mask, desired_edge_count=int(m))
        kwargs = {}
        if degree_probability_weight is not None:
            if degree_distributions is None:
                raise ValueError("Degree likelihood needs distributions.")
            kwargs = dict(
                degree_probabilities=degree_distributions[i],
                degree_probability_weight=degree_probability_weight,
            )
        matrices.append(
            decoder.optimize_adjacency_matrix(
                p, target, target_edge_count=int(m), active_node_mask=mask, **kwargs
            )
        )
    return np.stack(matrices)


def as_graphs(arr):
    return [None if np.any(a < 0) else nx.from_numpy_array(a) for a in arr]


def embedding_metrics(arr, target, encode):
    good = np.all(arr >= 0, axis=(1, 2))
    if not good.any():
        return {"embedding_mse": None, "embedding_rmse": None, "encoded_rows": 0}
    errors = (encode(arr[good]) - target[good]) ** 2
    return {
        "embedding_mse": float(errors.mean()),
        "embedding_rmse": float(np.sqrt(errors.mean())),
        "encoded_rows": int(good.sum()),
    }


def compare_decoders(
    output,
    *,
    seed,
    head_steps=800,
    refinement_evaluations=1500,
    summary=summarize,
    experiment="original",
):
    from nodefield.reconstruction.proposal_reconstruction import (
        ProposalReconstructionHead,
        calibrate_proposal_noise,
        fit_proposal_reconstruction,
    )

    out = Path(output)
    d = np.load(out / f"seed_{seed}.npz")
    scale = d["scale"]
    offset = d["offset"]

    def encode(a):
        return structural_features_batch(a) * scale + offset

    x = d["train_x"]
    c = d["train_c"]
    adj = d["train_adj"]
    tx = d["test_x"]
    tc = d["test_c"]
    ta = d["test_adj"]
    px = d["proposed_x"]
    desired = d["test_edges"]
    assert np.allclose(encode(adj), x) and np.allclose(encode(ta), tx), (
        "Vectorized encoder mismatch"
    )
    noise = calibrate_proposal_noise(
        x.reshape(-1, x.shape[-1]), d["calibration_x"].reshape(-1, x.shape[-1])
    )
    print("seed", seed, "noise", noise, flush=True)
    rows = []

    def report(name, arr, target, *, truth=False, seconds=None, head=None, extra=None):
        decoded = as_graphs(arr)
        result = (
            summary(decoded, len(arr))
            if experiment == "original"
            else summary(decoded, len(arr), expected_edges=desired)
        )
        row = {
            "seed": seed,
            "experiment": experiment,
            "method": name,
            "split": ("corrupted" if "corrupted" in name else "clean") if truth else "proposal",
            "n_samples": len(arr),
            "seconds": seconds,
            **result,
            **embedding_metrics(arr, target, encode),
        }
        if truth:
            row["exact_labeled_adjacency"] = float(np.mean(np.all(arr == ta, axis=(1, 2))))
            row["isomorphic_reconstruction"] = float(
                np.mean(
                    [
                        g is not None and nx.is_isomorphic(g, nx.from_numpy_array(a))
                        for g, a in zip(decoded, ta)
                    ]
                )
            )
            if head is not None:
                row.update(head_metrics(*head, ta))
        if extra:
            row.update(extra)
        rows.append(row)
        print(row, flush=True)
        (out / f"seed_{seed}_decoder.json").write_text(json.dumps(rows, indent=2))

    # Same draw, exact counts, same edge/degree estimates. Test softening overconfident degrees.
    old_p = d["proposed_p"]
    old_d = d["proposed_d"]
    report("proposal_existing", d["baseline_adj"], px)
    report("proposal_fixed_presence", d["fixed_adj"], px)
    start = time.monotonic()
    old_hard = decode_arrays(px, old_p, old_d, desired, hard_edge_count=True)
    report("proposal_existing_exact_counts", old_hard, px, seconds=time.monotonic() - start)
    start = time.monotonic()
    old_soft = decode_arrays(px, old_p, old_d, desired, hard_edge_count=True, degree_penalty=2.0)
    report("proposal_existing_soft_degree", old_soft, px, seconds=time.monotonic() - start)

    # Train two same-size decoders, clean vs proposal-calibrated augmentation.
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32)

    xt, ct, at = map(tensor, (x, c, adj))
    presence = torch.ones(x.shape[:2], dtype=torch.bool)
    heads = {}
    corrupted = tx + np.random.default_rng(seed + 33141).normal(size=tx.shape) * noise
    for name, noise_scale in (("clean_head", None), ("robust_head", noise)):
        torch.manual_seed(seed + 7200)
        head = ProposalReconstructionHead(
            x.shape[-1], c.shape[-1], x.shape[1] - 1, hidden_dim=48, layers=2, heads=4
        )
        started = time.monotonic()
        history = fit_proposal_reconstruction(
            head,
            xt,
            ct,
            at,
            presence,
            steps=head_steps,
            batch_size=32,
            noise_scale=noise_scale,
            seed=seed + 7210,
        )
        fit_seconds = time.monotonic() - started
        torch.save(
            {"config": head.get_config(), "state_dict": head.state_dict()},
            out / f"seed_{seed}_{name}.pt",
        )
        for split, z, truth in (
            ("clean", tx, True),
            ("corrupted", corrupted, True),
            ("proposal", px, False),
        ):
            degrees, probs = head.predict(
                tensor(z), tensor(tc), torch.ones(z.shape[:2], dtype=torch.bool)
            )
            degrees = degrees.cpu().numpy()
            probs = probs.cpu().numpy()
            start = time.monotonic()
            decoded = decode_arrays(z, probs, degrees, desired, hard_edge_count=True)
            report(
                name + "_" + split,
                decoded,
                z,
                truth=truth,
                seconds=time.monotonic() - start,
                head=(degrees, probs),
                extra={"fit_seconds": fit_seconds, "final_loss": float(np.mean(history[-50:]))},
            )
            if split == "proposal":
                heads[name] = (degrees, probs, decoded)
                if name == "robust_head":
                    start = time.monotonic()
                    soft = decode_arrays(
                        z, probs, degrees, desired, hard_edge_count=True, degree_penalty=2.0
                    )
                    report("robust_head_soft_degree", soft, z, seconds=time.monotonic() - start)
                    heads["robust_soft"] = (degrees, probs, soft)
    np.savez_compressed(
        out / f"seed_{seed}_refinement_initials.npz",
        old_hard=old_hard,
        robust_hard=heads["robust_head"][2],
        robust_soft=heads["robust_soft"][2],
    )
    if refinement_evaluations > 0:
        # New training run, so discard stale refinement records for the
        # same seed in this experiment output directory.
        (out / f"seed_{seed}_refinement.json").unlink(missing_ok=True)
        rows.extend(
            compare_refinement_only(
                out,
                seed=seed,
                summary=summary,
                experiment=experiment,
                refinement_evaluations=refinement_evaluations,
            )
        )
    return rows


def diverse_graph_pool(n_graphs, seed):
    """Ten-node graphs, two observed edge-count conditions, eight hidden motifs.

    Half connected unicyclic, cycle lengths 3..8 equally likely. Half
    connected bicyclic, a 10-cycle with one chord, either distance 2 or 4.
    Random vertex order for every graph, and randomized tree attachments.
    """
    if n_graphs < 12 or n_graphs % 12:
        raise ValueError("n_graphs must be a positive multiple of 12.")
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(n_graphs):
        mode = i % 12
        if mode < 6:
            length = mode + 3
            graph = nx.cycle_graph(length)
            for node in range(length, 10):
                graph.add_edge(node, int(rng.integers(node)))
        else:
            graph = nx.cycle_graph(10)
            u = int(rng.integers(10))
            graph.add_edge(u, (u + (2 if mode < 9 else 4)) % 10)
        perm = rng.permutation(10).tolist()
        reordered = nx.Graph()
        reordered.add_nodes_from(perm)
        reordered.add_edges_from(graph.edges(), label="edge")
        nx.set_node_attributes(reordered, "node", "label")
        graphs.append(reordered)
    rng.shuffle(graphs)
    return graphs


def summarize_diverse(graphs, requested, *, expected_edges):
    """Assess exact condition fidelity plus joint and per-condition motif TV."""
    from collections import Counter

    categories = [f"cycle{k}" for k in range(3, 9)] + ["bicyclic_triangle", "bicyclic_no_triangle"]
    counts = Counter()
    per_condition = {10: Counter(), 11: Counter()}
    correct_condition = 0
    for graph, m in zip(graphs, expected_edges):
        m = int(m)
        label = "missing" if graph is None else "wrong_condition"
        if (
            graph is not None
            and len(graph) == 10
            and graph.number_of_edges() == m
            and nx.is_connected(graph)
        ):
            correct_condition += 1
            if m == 10:
                cycle = len(nx.cycle_basis(graph)[0])
                label = f"cycle{cycle}" if 3 <= cycle <= 8 else "other"
            else:
                # Distinguish full target chorded cycles from arbitrary graphs
                # with the same number of triangles.
                matches = [nx.cycle_graph(10), nx.cycle_graph(10)]
                matches[0].add_edge(0, 2)
                matches[1].add_edge(0, 4)
                label = next(
                    (k for k, g in zip(categories[-2:], matches) if nx.is_isomorphic(graph, g)),
                    "other",
                )
        counts[label] += 1
        per_condition[m][label] += 1
    for m in expected_edges[len(graphs) :]:
        counts["missing"] += 1
        per_condition[int(m)]["missing"] += 1
    desired = {**{k: 1 / 12 for k in categories[:6]}, **{k: 0.25 for k in categories[-2:]}}
    keys = set(counts) | set(desired)
    tv = 0.5 * sum(abs(counts[k] / requested - desired.get(k, 0)) for k in keys)
    row = {k: counts[k] / requested for k in categories}
    row.update(
        support_rate=sum(row.values()),
        condition_connected_rate=correct_condition / requested,
        tv_distance=tv,
    )
    for m, sub in per_condition.items():
        want = categories[:6] if m == 10 else categories[-2:]
        size = sum(sub.values())
        if size:
            row[f"condition_{m}_tv"] = 0.5 * sum(
                abs(sub[k] / size - (1 / len(want) if k in want else 0))
                for k in set(want) | set(sub)
            )
            row[f"condition_{m}_support"] = sum(sub[k] for k in want) / size
    return row


def compare_hybrid_heads(output, *, seed, summary=summarize, experiment="original"):
    """Hold one original head constant at a time; use the exact same draws."""
    from nodefield.reconstruction.proposal_reconstruction import ProposalReconstructionHead

    out = Path(output)
    data = np.load(out / f"seed_{seed}.npz")
    saved = torch.load(out / f"seed_{seed}_robust_head.pt", map_location="cpu", weights_only=True)
    head = ProposalReconstructionHead(**saved["config"])
    head.load_state_dict(saved["state_dict"])
    px = data["proposed_x"]
    c = torch.as_tensor(data["test_c"], dtype=torch.float32)
    degrees, probabilities = head.predict(
        torch.as_tensor(px, dtype=torch.float32), c, torch.ones(px.shape[:2], dtype=torch.bool)
    )
    degrees = degrees.numpy()
    probabilities = probabilities.numpy()
    desired = data["test_edges"]

    def encode(a):
        return structural_features_batch(a) * data["scale"] + data["offset"]

    rows = []
    for name, p, d in (
        ("new_degree_old_edges", data["proposed_p"], degrees),
        ("old_degree_new_edges", probabilities, data["proposed_d"]),
    ):
        start = time.monotonic()
        adj = decode_arrays(px, p, d, desired, hard_edge_count=True)
        decoded = as_graphs(adj)
        result = (
            summary(decoded, len(adj))
            if experiment == "original"
            else summary(decoded, len(adj), expected_edges=desired)
        )
        row = {
            "seed": seed,
            "experiment": experiment,
            "method": name,
            "split": "proposal",
            "n_samples": len(adj),
            "seconds": time.monotonic() - start,
            **result,
            **embedding_metrics(adj, px, encode),
        }
        rows.append(row)
        print(row, flush=True)
    (out / f"seed_{seed}_hybrid.json").write_text(json.dumps(rows, indent=2))
    return rows


def sized_graph_pool(n_graphs, n_nodes, seed):
    """Two balanced families with the long cycle growing with graph size."""
    if n_graphs <= 0 or n_graphs % 2 or n_nodes < 5:
        raise ValueError("Use positive even sample count and at least five nodes.")
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(n_graphs):
        length = 3 if i % 2 == 0 else n_nodes - 1
        g = nx.cycle_graph(length)
        for j in range(length, n_nodes):
            g.add_edge(j, int(rng.integers(j)))
        h = nx.Graph()
        h.add_nodes_from(rng.permutation(n_nodes).tolist(), label="node")
        h.add_edges_from(g.edges(), label="edge")
        graphs.append(h)
    rng.shuffle(graphs)
    return graphs


def summarize_sized(graphs, requested, n_nodes):
    from collections import Counter

    counts = Counter()
    for g in graphs:
        if g is None:
            counts["missing"] += 1
        elif len(g) != n_nodes or g.number_of_edges() != n_nodes or not nx.is_connected(g):
            counts["wrong_condition"] += 1
        else:
            length = len(nx.cycle_basis(g)[0])
            counts["short" if length == 3 else "long" if length == n_nodes - 1 else "other"] += 1
    counts["missing"] += max(0, requested - len(graphs))
    keys = {"short", "long", "other", "wrong_condition", "missing"}
    fractions = {k: counts[k] / requested for k in keys}
    tv = 0.5 * sum(abs(fractions[k] - (0.5 if k in {"short", "long"} else 0.0)) for k in keys)
    return {
        "cycle3": fractions["short"],
        "long_cycle": fractions["long"],
        "support_rate": fractions["short"] + fractions["long"],
        "condition_connected_rate": 1.0 - fractions["wrong_condition"] - fractions["missing"],
        "tv_distance": tv,
    }


def run_heldout_size_experiment(
    output,
    *,
    seed,
    n_train_per_size=100,
    n_samples=60,
    epochs=30,
    proposal_steps=1500,
    head_steps=800,
    refinement_evaluations=1800,
):
    """Train on sizes 8 and 10 only, then test interpolation at unseen size 9.

    Uses the actual public generator fit and decode APIs. The validation of
    conditional generation and clean reconstruction are reported separately.
    """
    from nodefield.reconstruction.proposal_reconstruction import refine_embedding_adjacency

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = sized_graph_pool(n_train_per_size, 8, seed) + sized_graph_pool(
        n_train_per_size, 10, seed + 1
    )
    random.seed(seed)
    random.shuffle(train)
    np.random.seed(seed)
    torch.manual_seed(seed)
    test = sized_graph_pool(n_samples, 9, seed + 200000)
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
        sampling_steps=100,
        sampling_step_size=0.025,
        langevin_noise_scale=0.1,
        artifact_root_dir=str(output / "field" / str(seed)),
    )
    g = ConditionalNodeFieldGraphGenerator(
        graph_vectorizer=SizeOnlyCondition(),
        node_graph_vectorizer=LocalStructureEmbedding(),
        conditional_node_generator_model=field,
        graph_decoder=ConditionalNodeFieldGraphDecoder(
            verbose=False, n_jobs=1, adjacency_time_limit_seconds=5, edge_count_slack_penalty=None
        ),
        use_embedding_svd=False,
        use_feasibility_filtering=False,
        verbose=False,
    )
    g.fit(train)
    proposal, _ = g.fit_mixture_proposals(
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
    head, history, noise = g.fit_proposal_reconstruction(
        train,
        proposal,
        hidden_dim=48,
        layers=2,
        heads=4,
        steps=head_steps,
        batch_size=32,
        seed=seed + 7200,
    )
    test_x, cond = g.encode(test)
    test_x = np.stack(test_x)
    cap = field.model.number_of_rows_per_example
    padded = field._build_padded_node_array(list(test_x), cap)
    xs, cs = field._transform_data(padded, field._compose_condition_array(cond))
    mask = np.arange(cap)[None] < 9
    mask = np.repeat(mask, len(xs), axis=0)
    # Explicit clean node count; evaluate reconstruction separately from proposal generation.
    dev = next(field.model.parameters()).device
    x = torch.as_tensor(xs, dtype=torch.float32, device=dev)
    c = torch.as_tensor(cs, dtype=torch.float32, device=dev)
    p = torch.as_tensor(mask, device=dev)
    field.model.generate(c, initial_embeddings=x, total_steps=0, use_heads_projection=True)
    old = field._build_generated_node_batch(padded)
    new_d, new_p = head.predict(x, c, p)
    new_d = new_d.cpu().numpy()
    new_p = new_p.cpu().numpy()
    rows = []

    def report(name, decoded, extra=None):
        row = {
            "seed": seed,
            "experiment": "heldout_size9",
            "method": name,
            "n_samples": n_samples,
            **summarize_sized(decoded, n_samples, 9),
        }
        if extra:
            row.update(extra)
        rows.append(row)
        print(row, flush=True)
        (output / f"seed_{seed}_heldout.json").write_text(json.dumps(rows, indent=2))

    for name, degrees, probs in (
        ("clean_existing", old.node_degree_predictions, np.stack(old.edge_probability_matrices)),
        ("robust_head_clean", new_d, new_p),
    ):
        # The known valid slots are the first nine, so slice arrays to exact
        # active size; do not leak adjacency into either learned decoder.
        arr = decode_arrays(
            test_x, probs[:, :9, :9], degrees[:, :9], cond.edge_counts, hard_edge_count=True
        )
        a = edge_array(test, 9)
        report(
            name,
            as_graphs(arr),
            head_metrics(degrees[:, :9], probs[:, :9, :9], a)
            | {"exact_labeled_adjacency": float(np.mean(np.all(arr == a, axis=(1, 2))))},
        )
    for name, recon in (("proposal_existing_exact_counts", None), ("robust_head_proposal", head)):
        start = time.monotonic()
        decoded, batch = g.decode_with_mixture_proposals(
            cond,
            proposal,
            reconstruction_head=recon,
            generator=torch.Generator().manual_seed(seed + 100000),
            return_generated_nodes=True,
        )
        report(name, decoded, {"seconds": time.monotonic() - start})
        if recon is None:
            continue
        # For the opt-in head the active mask equals the direct proposal mask.
        # All generated arrays are aligned with graph slots.
        raw = np.stack(batch.node_embeddings_list)
        z = field.x_scaler.transform(raw.reshape(-1, raw.shape[-1])).reshape(raw.shape)
        pm = np.stack(batch.edge_probability_matrices)[:, :9, :9]
        a = decoded_array(decoded, 9)

        def encode(m):
            return structural_features_batch(m) * field.x_scaler.scale_ + field.x_scaler.min_

        refined = []
        start = time.monotonic()
        for i, (matrix, target, probs) in enumerate(zip(a, z, pm)):
            if (matrix < 0).any():
                refined.append(None)
                continue
            r = refine_embedding_adjacency(
                matrix,
                target,
                encode,
                edge_probabilities=probs,
                edge_weight=0.01,
                max_evaluations=refinement_evaluations,
                allow_node_reassignment=True,
                seed=seed * 10000 + i,
            )
            refined.append(nx.from_numpy_array(r.adjacency))
        report("robust_consistency_assignment", refined, {"seconds": time.monotonic() - start})
    return rows


def compare_degree_likelihood(
    output, *, seed, summary=summarize, experiment="original", refinement_evaluations=1500
):
    """Categorical degree likelihood versus the earlier point-degree objective."""
    from nodefield.reconstruction.proposal_reconstruction import (
        ProposalReconstructionHead,
        refine_embedding_adjacency,
    )

    out = Path(output)
    data = np.load(out / f"seed_{seed}.npz")
    saved = torch.load(out / f"seed_{seed}_robust_head.pt", map_location="cpu", weights_only=True)
    head = ProposalReconstructionHead(**saved["config"])
    head.load_state_dict(saved["state_dict"])
    px = data["proposed_x"]
    c = torch.as_tensor(data["test_c"], dtype=torch.float32)
    degrees, probs, dist = head.predict(
        torch.as_tensor(px, dtype=torch.float32),
        c,
        torch.ones(px.shape[:2], dtype=torch.bool),
        return_degree_probabilities=True,
    )
    degrees, probs, dist = degrees.numpy(), probs.numpy(), dist.numpy()
    desired = data["test_edges"]

    def encode(a):
        return structural_features_batch(a) * data["scale"] + data["offset"]

    rows = []

    def report(name, adj, start, extra=None):
        decoded = as_graphs(adj)
        result = (
            summary(decoded, len(adj))
            if experiment == "original"
            else summary(decoded, len(adj), expected_edges=desired)
        )
        row = {
            "seed": seed,
            "experiment": experiment,
            "method": name,
            "split": "proposal",
            "n_samples": len(adj),
            "seconds": time.monotonic() - start,
            **result,
            **embedding_metrics(adj, px, encode),
        }
        if extra:
            row.update(extra)
        rows.append(row)
        print(row, flush=True)
        (out / f"seed_{seed}_likelihood.json").write_text(json.dumps(rows, indent=2))

    start = time.monotonic()
    a = decode_arrays(
        px,
        probs,
        degrees,
        desired,
        hard_edge_count=True,
        degree_distributions=dist,
        degree_probability_weight=1.0,
    )
    report("robust_degree_likelihood", a, start)
    if refinement_evaluations:
        start = time.monotonic()
        results = [
            refine_embedding_adjacency(
                m,
                z,
                encode,
                edge_probabilities=p,
                edge_weight=0.01,
                max_evaluations=refinement_evaluations,
                allow_node_reassignment=True,
                seed=seed * 10000 + i,
            )
            for i, (m, z, p) in enumerate(zip(a, px, probs))
        ]
        report(
            "likelihood_consistency",
            np.stack([r.adjacency for r in results]),
            start,
            {"mean_evaluations": float(np.mean([r.evaluated for r in results]))},
        )
    return rows


def run_heldout_proposal_probe(
    output, *, seed, n_train_per_size=100, n_samples=300, proposal_steps=1500
):
    """Inspect proposal-space size interpolation without any graph decoder.

    Reconstruct the same training coordinate system as the variable-size
    benchmark (including its padded scaler), using only the synthetic
    training graph pools. This is a separate larger draw of the proposal.
    """
    from sklearn.preprocessing import MinMaxScaler
    from nodefield.generation.conditional_mixture_proposal import (
        ConditionalMixtureProposal,
        fit_mixture_proposal,
    )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = sized_graph_pool(n_train_per_size, 8, seed) + sized_graph_pool(
        n_train_per_size, 10, seed + 1
    )
    random.Random(seed).shuffle(train)
    raw = LocalStructureEmbedding().transform(train)
    cap = 10
    count = np.asarray([len(g) for g in train])
    presence = np.arange(cap)[None] < count[:, None]
    x = np.stack([np.pad(z, ((0, cap - len(z)), (0, 0))) for z in raw])
    xs = MinMaxScaler().fit(x.reshape(-1, x.shape[-1]))
    x = xs.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    c = np.column_stack([np.ones(len(count)), count, count])
    cs = MinMaxScaler().fit(c)
    c = cs.transform(c)
    torch.manual_seed(seed + 400)
    model = ConditionalMixtureProposal(x.shape[-1], c.shape[-1], 48, 48, 2, 4, 0.005, 0.5)
    fit_mixture_proposal(
        model,
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(c, dtype=torch.float32),
        torch.as_tensor(presence),
        steps=proposal_steps,
        batch_size=64,
        seed=seed + 400,
    )
    rows = []
    for n in (8, 9, 10):
        ctest = cs.transform(np.tile([1.0, n, n], (n_samples, 1)))
        draw = model.sample(
            torch.as_tensor(ctest, dtype=torch.float32),
            [n] * n_samples,
            capacity=cap,
            generator=torch.Generator().manual_seed(seed + 100001 + n),
        )
        z = draw.embeddings[:, :n].detach().cpu().numpy()
        xraw = xs.inverse_transform(z.reshape(-1, z.shape[-1])).reshape(z.shape)
        d, t, k = np.rint(xraw[:, :, :3]).transpose(2, 0, 1)
        close = np.max(np.abs(xraw[:, :, :3] - np.rint(xraw[:, :, :3])), axis=(1, 2)) <= 0.25
        valid = (
            close
            & np.all((d >= 1) & (d < n), axis=1)
            & np.all((t >= 0) & (t <= 1), axis=1)
            & np.all((k >= 0) & (k <= 1), axis=1)
            & (d.sum(1) == 2 * n)
        )
        short = valid & (k.sum(1) == 3) & (t.sum(1) == 3) & np.all(t == k, axis=1)
        long = valid & (k.sum(1) == n - 1) & (t.sum(1) == 0)
        row = {
            "seed": seed,
            "experiment": "heldout_proposal_probe",
            "method": f"size_{n}",
            "n_samples": n_samples,
            "signature_short": float(short.mean()),
            "signature_long": float(long.mean()),
            "signature_support": float((short | long).mean()),
            "close_integer_rate": float(close.mean()),
            "degree_sum_rate": float((d.sum(1) == 2 * n).mean()),
            "core_count_histogram": {str(i): int((k.sum(1) == i).sum()) for i in range(n + 1)},
        }
        rows.append(row)
        print(row, flush=True)
    (output / f"seed_{seed}_probe.json").write_text(json.dumps(rows, indent=2))
    return rows


def compare_refinement_only(
    output,
    *,
    seed,
    summary=summarize,
    experiment="original",
    refinement_evaluations=1500,
    methods=None,
):
    """Resume graph-space ablations from a saved robust decoder checkpoint.

    The initial graphs are recomputed with the same projected-degree ILP.
    Cache them once so refinement can be resumed without retraining.
    """
    from nodefield.reconstruction.proposal_reconstruction import (
        ProposalReconstructionHead,
        refine_embedding_adjacency,
    )

    out = Path(output)
    d = np.load(out / f"seed_{seed}.npz")
    px = d["proposed_x"]
    desired = d["test_edges"]
    saved = torch.load(out / f"seed_{seed}_robust_head.pt", map_location="cpu", weights_only=True)
    head = ProposalReconstructionHead(**saved["config"])
    head.load_state_dict(saved["state_dict"])
    degrees, probs = head.predict(
        torch.as_tensor(px, dtype=torch.float32),
        torch.as_tensor(d["test_c"], dtype=torch.float32),
        torch.ones(px.shape[:2], dtype=torch.bool),
    )
    degrees, probs = degrees.numpy(), probs.numpy()
    old_p = d["proposed_p"]
    old_d = d["proposed_d"]
    cache = out / f"seed_{seed}_refinement_initials.npz"
    if cache.exists():
        initials = np.load(cache)
        old_hard = initials["old_hard"]
        robust_hard = initials["robust_hard"]
        robust_soft = initials["robust_soft"]
    else:
        old_hard = decode_arrays(px, old_p, old_d, desired, hard_edge_count=True)
        robust_hard = decode_arrays(px, probs, degrees, desired, hard_edge_count=True)
        robust_soft = decode_arrays(
            px, probs, degrees, desired, hard_edge_count=True, degree_penalty=2.0
        )
        np.savez_compressed(
            cache, old_hard=old_hard, robust_hard=robust_hard, robust_soft=robust_soft
        )

    def encode(a):
        return structural_features_batch(a) * d["scale"] + d["offset"]

    result_path = out / f"seed_{seed}_refinement.json"
    rows = json.loads(result_path.read_text()) if result_path.exists() else []
    for name, p, initial, assign, weight in (
        ("robust_consistency_assignment", probs, robust_hard, True, 0.01),
        ("robust_assignment_features_only", probs, robust_hard, True, 0.0),
        ("existing_consistency", old_p, old_hard, False, 0.01),
        ("robust_consistency", probs, robust_hard, False, 0.01),
        ("robust_soft_consistency_assignment", probs, robust_soft, True, 0.01),
    ):
        if methods is not None and name not in methods:
            continue
        if any(
            r["method"] == name and r.get("refinement_budget") == refinement_evaluations
            for r in rows
        ):
            continue
        rows = [r for r in rows if r["method"] != name]
        start = time.monotonic()
        results = [
            refine_embedding_adjacency(
                a,
                z,
                encode,
                edge_probabilities=pr,
                edge_weight=weight,
                max_evaluations=refinement_evaluations,
                max_iterations=12,
                beam_width=2,
                allow_node_reassignment=assign,
                seed=seed * 10000 + i,
            )
            for i, (a, z, pr) in enumerate(zip(initial, px, p))
        ]
        adjacency = np.stack([r.adjacency for r in results])
        decoded = as_graphs(adjacency)
        result = (
            summary(decoded, len(adjacency))
            if experiment == "original"
            else summary(decoded, len(adjacency), expected_edges=desired)
        )
        row = {
            "seed": seed,
            "experiment": experiment,
            "method": name,
            "split": "proposal",
            "n_samples": len(adjacency),
            "seconds": time.monotonic() - start,
            **result,
            **embedding_metrics(adjacency, px, encode),
            "mean_evaluations": float(np.mean([r.evaluated for r in results])),
            "refinement_budget": refinement_evaluations,
            "mean_objective_improvement": float(
                np.mean([r.initial_loss - r.final_loss for r in results])
            ),
        }
        rows.append(row)
        print(row, flush=True)
        result_path.write_text(json.dumps(rows, indent=2))
    return rows


def probe_diverse_embeddings(output, *, seed):
    """Inspect motif evidence in the exact diverse proposal draws (not a decoder)."""
    out = Path(output)
    data = np.load(out / f"seed_{seed}.npz")
    raw = data["proposed_raw"]
    conditions = data["test_edges"]
    rows = []
    for m in (10, 11):
        values = raw[conditions == m, :, :3]
        d, t, k = np.rint(values).transpose(2, 0, 1)
        close = np.max(np.abs(values - np.rint(values)), axis=(1, 2)) <= 0.25
        legal = close & np.all((d >= 1) & (d < 10), axis=1) & (d.sum(1) == 2 * m)
        legal &= np.all((t >= 0) & (t <= 1), axis=1) & np.all((k >= 0) & (k <= 1), axis=1)
        if m == 10:
            motif = legal & (k.sum(1) >= 3) & (k.sum(1) <= 8)
            motif &= ((k.sum(1) == 3) & (t.sum(1) == 3) & np.all(t == k, axis=1)) | (
                (k.sum(1) > 3) & (t.sum(1) == 0)
            )
        else:
            motif = legal & (k.sum(1) == 10) & ((d == 3).sum(1) == 2) & ((d == 2).sum(1) == 8)
            motif &= (t.sum(1) == 0) | (t.sum(1) == 3)
        rows.append(
            {
                "seed": seed,
                "experiment": "diverse_proposal_probe",
                "method": f"edges_{m}",
                "n_samples": len(values),
                "close_integer_rate": float(close.mean()),
                "degree_sum_rate": float((d.sum(1) == 2 * m).mean()),
                "signature_support": float(motif.mean()),
                "zero_triangle_fraction": float((t.sum(1) == 0).mean()),
                "three_triangle_memberships_fraction": float((t.sum(1) == 3).mean()),
                "core_count_histogram": {str(i): int((k.sum(1) == i).sum()) for i in range(11)},
            }
        )
    (out / f"seed_{seed}_probe.json").write_text(json.dumps(rows, indent=2))
    return rows


def probe_original_catalogue(output, *, seed):
    """Exhaustive shape diagnostic on the exact same eight-node proposal draws.

    All 89 connected unicyclic shapes are candidates, including non-target
    cycles. This is intentionally tiny and is never used by the production
    decoder or graph-space search.
    """
    from scipy.optimize import linear_sum_assignment
    from nodefield.experiments.artificial.conditional_mixture_graph_diagnostic import (
        unicyclic_catalogue,
    )

    out = Path(output)
    data = np.load(out / f"seed_{seed}.npz")
    catalogue = unicyclic_catalogue(8)
    features = (
        np.stack(LocalStructureEmbedding().transform(catalogue)) * data["scale"] + data["offset"]
    )
    decoded = []
    errors = []
    start = time.monotonic()
    for target in data["proposed_x"]:
        costs = ((features[:, :, None, :] - target[None, None, :, :]) ** 2).mean(-1)
        losses = []
        for c in costs:
            i, j = linear_sum_assignment(c)
            losses.append(c[i, j].mean())
        q = int(np.argmin(losses))
        decoded.append(catalogue[q])
        errors.append(losses[q])
    row = {
        "seed": seed,
        "experiment": "original",
        "method": "embedding_catalogue_oracle",
        "split": "proposal",
        "n_samples": len(decoded),
        "seconds": time.monotonic() - start,
        "catalogue_size": len(catalogue),
        **summarize(decoded, len(decoded)),
        "embedding_mse": float(np.mean(errors)),
        "embedding_rmse": float(np.sqrt(np.mean(errors))),
    }
    (out / f"seed_{seed}_catalogue.json").write_text(json.dumps([row], indent=2))
    print(row, flush=True)
    return [row]


def verify_original_optimality(output, *, seed, refinement_evaluations=1500):
    """Compare local feature-only loss with exhaustive shape loss per sample."""
    from scipy.optimize import linear_sum_assignment
    from nodefield.experiments.artificial.conditional_mixture_graph_diagnostic import (
        unicyclic_catalogue,
    )
    from nodefield.reconstruction.proposal_reconstruction import refine_embedding_adjacency

    out = Path(output)
    data = np.load(out / f"seed_{seed}.npz")
    initial = np.load(out / f"seed_{seed}_refinement_initials.npz")["robust_hard"]

    def encode(a):
        return structural_features_batch(a) * data["scale"] + data["offset"]

    catalogue = unicyclic_catalogue(8)
    features = (
        np.stack(LocalStructureEmbedding().transform(catalogue)) * data["scale"] + data["offset"]
    )
    gaps = []
    local_losses = []
    catalogue_losses = []
    evaluations = []
    start = time.monotonic()
    for i, (a, z) in enumerate(zip(initial, data["proposed_x"])):
        r = refine_embedding_adjacency(
            a,
            z,
            encode,
            edge_weight=0.0,
            max_evaluations=refinement_evaluations,
            allow_node_reassignment=True,
            seed=seed * 10000 + i,
        )
        cost = ((features[:, :, None, :] - z[None, None, :, :]) ** 2).mean(-1)
        optimal = min(c[row, col].mean() for c in cost for row, col in [linear_sum_assignment(c)])
        local_losses.append(r.final_loss)
        catalogue_losses.append(float(optimal))
        gaps.append(r.final_loss - float(optimal))
        evaluations.append(r.evaluated)
    gap = np.asarray(gaps)
    row = {
        "seed": seed,
        "experiment": "original_optimality",
        "method": "feature_only_vs_catalogue",
        "n_samples": len(gap),
        "seconds": time.monotonic() - start,
        "exact_optimum_rate": float((np.abs(gap) < 1e-10).mean()),
        "max_absolute_gap": float(np.max(np.abs(gap))),
        "mean_gap": float(gap.mean()),
        "mean_evaluations": float(np.mean(evaluations)),
        "per_sample_gaps": gaps,
        "local_losses": local_losses,
        "catalogue_losses": catalogue_losses,
    }
    (out / f"seed_{seed}_optimality.json").write_text(json.dumps([row], indent=2))
    print(
        {
            k: v
            for k, v in row.items()
            if k not in ("per_sample_gaps", "local_losses", "catalogue_losses")
        },
        flush=True,
    )
    return [row]
