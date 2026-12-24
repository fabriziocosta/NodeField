"""Synthetic set-generation benchmark: condition, latent family, exact counts."""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from nodefield.generation.conditional_mixture_proposal import (
    ConditionalMixtureProposal,
    fit_mixture_proposal,
)

NOISE = 0.05
NODES = 6
SEEDS = (11, 29, 47, 61, 83)


def make_sets(n, seed, node_count=NODES):
    """Two requested rotations, two latent families, exact balanced sign counts.

    Condition 0 uses the axes; condition 1 rotates them by pi/4. Family
    is hidden: all nodes share one of two perpendicular axes, with exactly
    half on each endpoint. Shuffling the rows makes the target exchangeable.
    Each axis also has a different radius, so norm matters.
    """
    if node_count < 2 or node_count % 2:
        raise ValueError("use an even node count")
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(2, (n,), generator=g)
    f = torch.randint(2, (n,), generator=g)
    angle = c * (torch.pi / 4) + f * (torch.pi / 2)
    radius = .85 + f * .35
    center = radius[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)
    signs = torch.tensor([1.] * (node_count // 2) + [-1.] * (node_count // 2))
    order = torch.rand(n, node_count, generator=g).argsort(1)
    points = center[:, None] * signs[order][..., None] + NOISE * torch.randn(
        n, node_count, 2, generator=g
    )
    condition = nn.functional.one_hot(c, 2).float()
    presence = torch.ones(n, node_count, dtype=torch.bool)
    return points, condition, presence


def reference_centers():
    c = torch.arange(2)[:, None]; f = torch.arange(2)[None, :]
    a = c * torch.pi / 4 + f * torch.pi / 2
    pos = (.85 + f * .35)[..., None] * torch.stack((a.cos(), a.sin()), dim=-1)
    return torch.stack((pos, -pos), dim=2).reshape(8, 2)


def evaluate(x, condition, threshold=3 * NOISE):
    """All requested samples count; invalid/mixed sets stay in a failure bin."""
    distances = torch.cdist(x, reference_centers())
    d, label = distances.min(dim=2)
    desired = condition.argmax(1)
    good_node = (d <= threshold) & (label // 4 == desired[:, None])
    correct_condition = ((label // 4) == desired[:, None]).all(1)
    family = (label % 4) // 2
    family_consistent = (family == family[:, :1]).all(1)
    count_balanced = (label % 2 == 1).sum(1) == x.shape[1] // 2
    valid = good_node.all(1) & family_consistent & count_balanced
    # Pair per-condition population against [.5, .5, 0] (two families, invalid).
    distribution = []
    for c in range(2):
        m = desired == c
        proportions = torch.stack([((family[:, 0] == f) & valid)[m].float().mean()
                                   for f in range(2)])
        invalid = 1 - proportions.sum()
        distribution.append(torch.cat((proportions, invalid[None])))
    distributions = torch.stack(distribution)
    tv = 0.5 * (distributions - torch.tensor([.5, .5, 0.])).abs().sum(1).mean()
    # Additional distributional diagnostics: validity alone can be improved
    # artificially by collapsing every cluster to its center. Use independent
    # target samples to measure marginal and joint geometric fidelity.
    reference, reference_c, _ = make_sets(4 * len(x), 987654, node_count=x.shape[1])
    rng = torch.Generator().manual_seed(9182)
    dirs = torch.randn(2, 16, generator=rng)
    dirs = dirs / dirs.norm(dim=0)
    set_dim = x.shape[1] * dirs.shape[1]
    proj = torch.randn(set_dim, 48, generator=rng)
    proj = proj / proj.norm(dim=0)
    joint_distances = []; marginal_distances = []
    for c in range(2):
        a = x[desired == c]
        b = reference[reference_c.argmax(1) == c][:len(a)]
        if not len(a) or len(a) != len(b):
            continue
        pa, pb = a @ dirs, b @ dirs
        marginal_distances.append((pa.flatten(0,1).sort(0).values - pb.flatten(0,1).sort(0).values).abs().mean())
        # Permutation-invariant ordered projections of a set. Sliced W1 on
        # these summaries is a proxy for whole-set distributional fidelity.
        za = pa.sort(1).values.flatten(1) @ proj
        zb = pb.sort(1).values.flatten(1) @ proj
        joint_distances.append((za.sort(0).values-zb.sort(0).values).abs().mean())
    return {"node_support": float(good_node.float().mean()),
            "node_sliced_w1": float(torch.stack(marginal_distances).mean()) if marginal_distances else float("nan"),
            "set_projection_w1": float(torch.stack(joint_distances).mean()) if joint_distances else float("nan"),
            "supported_coordinate_rmse": float((d[good_node].square().mean()/2).sqrt()) if good_node.any() else float("nan"),
            "condition_ok": float(correct_condition.float().mean()),
            "family_consistent": float(family_consistent.float().mean()),
            "balanced": float(count_balanced.float().mean()),
            "valid_set": float(valid.float().mean()),
            "set_tv": float(tv),
            "family_fractions": distributions.tolist()}


def held_out_nll(model, x, c, p, seed, independent=False):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    scores = []
    with torch.no_grad():
        for _ in range(4):
            visible = model.random_visibility(p, generator=g)
            context = torch.zeros_like(visible) if independent else visible
            logits = model(x, c, context, p)
            mask = p & ~visible
            idx = mask.nonzero(as_tuple=True)[0]
            lp = torch.logsumexp(logits.log_softmax(-1)[idx] + model.component_log_prob(x[mask]), -1)
            nll = torch.zeros_like(logits[:, 0]).scatter_add_(0, idx, -lp) / mask.sum(1)
            scores.append(float(nll.mean()))
    return float(np.mean(scores))


def build_score(width=32, sigma=.15, steps=60):
    from nodefield.generation.score_field import ConditionalNodeFieldModule
    # The actual NodeField stationary scalar potential. Its raw LayerNorm is
    # deliberately disabled for this 2D geometric toy: it loses magnitude and
    # much of the directional information in two dimensions.
    model = ConditionalNodeFieldModule(
        number_of_rows_per_example=NODES, input_feature_dimension=2,
        condition_feature_dimension=2, latent_embedding_dimension=width,
        number_of_transformer_layers=1, transformer_attention_head_count=4,
        transformer_dropout=0., max_degree=1, node_field_sigma=sigma,
        sampling_step_size=.005, sampling_steps=steps, langevin_noise_scale=0.,
    )
    model.layernorm_in = nn.Identity()
    return model


def fit_score(model, x, c, *, steps=1000, batch_size=64, seed=0):
    # Use the repository's energy and stationary denoising score objective;
    # no graph, degree, edge or other targets are supplied to the toy.
    g = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    history = []
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(x), (batch_size,), generator=g)
        clean, cond = x[idx], c[idx]
        eps = torch.randn(clean.shape, generator=g)
        sigma = model.node_field_sigma
        noisy = (clean + sigma * eps).detach().requires_grad_(True)
        pred, _, _ = model._compute_score_field(noisy, cond, create_graph=True)
        loss = ((sigma * pred + eps)**2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def sample_score(model, condition, seed, *, initial=None, steps=60, batch_size=128):
    # Explicit batches keep memory consumption bounded.
    outputs = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for i in range(0, len(condition), batch_size):
            start = None if initial is None else initial[i:i + batch_size]
            # The baseline and hybrid take the same actual field steps.
            kwargs = {} if start is None else {"initial_embeddings": start}
            outputs.append(model.generate(condition[i:i + batch_size], total_steps=steps, **kwargs))
    return torch.cat(outputs)


def run(seed, n_train, *, train_steps=1200, score_steps=1200, n_samples=1000, width=32,
        include_score=True):
    x, c, p = make_sets(n_train, seed)
    x_test, c_test, p_test = make_sets(512, seed + 100000)
    ec = torch.eye(2).repeat_interleave(n_samples // 2, dim=0)
    rows = []
    samples = {}
    sequences = {}
    for method in ("independent", "sequential"):
        torch.manual_seed(seed)
        proposal = ConditionalMixtureProposal(2, 2, components=12, hidden_dim=width,
                                              layers=1, heads=4, min_scale=.02, max_scale=.5)
        start = time.monotonic()
        history = fit_mixture_proposal(proposal, x, c, p, steps=train_steps,
                                      seed=seed + 100, independent=method == "independent")
        that_time = time.monotonic() - start
        g = torch.Generator().manual_seed(seed + 1000)
        with torch.no_grad():
            generated = proposal.sample(ec, [NODES] * len(ec), generator=g,
                                        independent=method == "independent").embeddings
        row = {"method": method, "seed": seed, "n_train": n_train,
               "train_seconds": that_time, "parameters": sum(p.numel() for p in proposal.parameters()), "final_train_nll": float(np.mean(history[-50:])),
               "heldout_context_nll": held_out_nll(proposal, x_test, c_test, p_test, seed+200, independent=method=="independent"),
               **evaluate(generated, ec)}
        rows.append(row); samples[method] = generated
        sequences[method] = proposal
        print(f"{seed=} {n_train=} {method=}: valid={row['valid_set']:.3f}, "
              f"TV={row['set_tv']:.3f}, train={that_time:.1f}s", flush=True)
    # Same fitted sequential weights, but no feedback during sampling:
    # isolates the value of sequential generation from the training objective.
    g = torch.Generator().manual_seed(seed + 1000)
    ablated = sequences["sequential"].sample(ec, [NODES] * len(ec), generator=g,
                                             independent=True).embeddings
    rows.append({"method": "no_feedback", "seed": seed, "n_train": n_train,
                 **evaluate(ablated, ec)})
    samples["no_feedback"] = ablated
    # One observed test node disambiguates its family; evaluate conditional
    # completion without exposing any of the other five target nodes.
    prefix = torch.zeros_like(p_test); prefix[:, 0] = True
    for method, independent in [("sequential_completion", False), ("independent_completion", True)]:
        # Matched sequential model, ablate feedback after the one given node.
        result = sequences["sequential"].complete(
            x_test, c_test, prefix, p_test, generator=torch.Generator().manual_seed(seed + 1100),
            independent=independent,
        )
        assert torch.equal(result.embeddings[prefix], x_test[prefix])
        rows.append({"method": method, "seed": seed, "n_train": n_train,
                     **evaluate(result.embeddings, c_test)})
    if include_score:
        torch.manual_seed(seed)
        model = build_score(width)
        start = time.monotonic()
        history = fit_score(model, x, c, steps=score_steps, seed=seed + 100)
        elapsed = time.monotonic() - start
        for name, initial, refinement in [
            ("score", None, 60), ("score_short", None, 10),
            ("mixture_warm_start", samples["sequential"], 10),
            ("mixture_warm_start_long", samples["sequential"], 60),
            ("independent_warm_start", samples["independent"], 60),
        ]:
            generated = sample_score(model, ec, seed + 1000, initial=initial, steps=refinement)
            row = {"method": name, "seed": seed, "n_train": n_train,
                   "score_train_seconds": elapsed, "parameters": sum(p.numel() for p in model.parameters()), "refinement_steps": refinement, "final_score_loss": float(np.mean(history[-50:])),
                   **evaluate(generated, ec)}
            rows.append(row); samples[name] = generated
            print(f"{seed=} {n_train=} {name=}: valid={row['valid_set']:.3f}, "
                  f"TV={row['set_tv']:.3f}, field_train={elapsed:.1f}s", flush=True)
    return rows, samples, ec


def run_grid(output_dir, *, training_sizes=(32, 256), seeds=SEEDS, train_steps=1200,
             score_steps=1200, n_samples=1000, width=32, include_score=True):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    records = []
    # Oracle: fresh true sets evaluated under precisely the same metrics.
    real_x, real_c, _ = make_sets(5000, 74591)
    oracle = evaluate(real_x, real_c)
    (out/"oracle.json").write_text(json.dumps(oracle, indent=2))
    for n, seed in itertools.product(training_sizes, seeds):
        rows, samples, c = run(seed, n, train_steps=train_steps, score_steps=score_steps,
                               n_samples=n_samples, width=width, include_score=include_score)
        records.extend(rows)
        (out/"results.json").write_text(json.dumps(records, indent=2))
        if n == training_sizes[0] and seed == seeds[0]:
            np.savez_compressed(out/"examples.npz", condition=c.numpy(),
                                **{key: val.detach().numpy() for key, val in samples.items()})
    return records


def make_variable_sets(n_per_size, seed, sizes=(4, 6, 8)):
    """One padded batch with different set sizes; counts are not inferred."""
    parts = [make_sets(n_per_size, seed + i * 79, node_count=n) for i, n in enumerate(sizes)]
    capacity = max(sizes)
    x = torch.cat([nn.functional.pad(a, (0, 0, 0, capacity-a.shape[1])) for a, _, _ in parts])
    c = torch.cat([b for _, b, _ in parts])
    p = torch.cat([nn.functional.pad(m, (0, capacity-m.shape[1])) for _, _, m in parts])
    return x, c, p


def run_variable_sizes(output_dir, *, seeds=(11, 29, 47), train_steps=1500,
                       n_per_size=128, n_samples=1000):
    """Secondary check on variable counts and extrapolation to an unseen size."""
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    records = []
    seen_sizes = (4, 6, 8)
    condition = torch.eye(2).repeat_interleave(n_samples // 2, dim=0)
    for seed in seeds:
        x, c, p = make_variable_sets(n_per_size, seed, seen_sizes)
        torch.manual_seed(seed)
        proposal = ConditionalMixtureProposal(2, 2, components=12, hidden_dim=32,
                                              layers=1, heads=4, min_scale=.02, max_scale=.5)
        fit_mixture_proposal(proposal, x, c, p, steps=train_steps, seed=seed+100)
        for count in (*seen_sizes, 10):
            # Mix 4/6/8/10 counts in a padded batch when possible.
            samples = proposal.sample(condition, [count]*len(condition), capacity=10,
                                      generator=torch.Generator().manual_seed(seed+1000))
            assert samples.presence_mask.sum(1).eq(count).all()
            row = {"seed": seed, "count": count, "seen_in_training": count in seen_sizes,
                   **evaluate(samples.embeddings[:, :count], condition)}
            records.append(row)
            print("variable size", row, flush=True)
            (out/"variable_results.json").write_text(json.dumps(records,indent=2))
    return records
