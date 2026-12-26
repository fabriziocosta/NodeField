"""Frozen-field context correction, measured through the actual discrete decoder.

The learned reverse observer is optimized without a reference graph, oracle
chemistry or feasibility gate. True descriptors are evaluated only after a
fixed number of raw proposals. Development chooses parameters; the held-out
panel is used only for the predeclared baseline and selected arms.
"""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from nodefield import NodeField
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .abstract_anchor_refinement import _study_data
from .error_sources import graph_row, match_nodes


def bounded_context_projection(context, x, mask, target, *, radius, steps=24, metric="relative", objective=None):
    """Projected, monotone, per-request gradient steps inside an RMS trust region.

    The loss is either the ordinary standardized context objective or relative
    squared L2 in the original descriptor coordinates. No node ordering is
    introduced; the mask excludes padding from both step and radius.
    """
    origin = x.detach()
    valid = mask[..., None]
    norm_scale = (mask.sum(1) * x.shape[-1]).sqrt().clamp_min(1)
    scale = context.scale.to(x)
    denom = target.square().sum(1).clamp_min(1e-8)

    def errors(z):
        if objective is not None:
            return objective(z, mask)
        pred = context.predict(z, mask, target.shape[-1])
        if metric == "relative":
            return (pred - target).square().sum(1) / denom
        if metric == "standardized":
            if context.settings.target_per_node:
                pred = pred / mask.sum(1, keepdim=True)
                goal = target / mask.sum(1, keepdim=True)
            else:
                goal = target
            return ((pred - goal) / scale).square().mean(1)
        raise ValueError(metric)

    z = origin.clone()
    # Stepping in RMS units (rather than L2 units) makes the trust-region
    # behavior comparable across graph sizes and embedding dimensions.
    step = z.new_full((len(z),), radius / 4)
    with torch.enable_grad():
        for _ in range(steps):
            z = z.detach().requires_grad_(True)
            current = errors(z)
            grad = torch.autograd.grad(current.sum(), z)[0] * valid
            grad_norm = grad.square().sum((1, 2)).sqrt().clamp_min(1e-12)
            shift = -grad * (step * norm_scale / grad_norm)[:, None, None]
            with torch.no_grad():
                candidate = z + shift
                displacement = (candidate - origin) * valid
                length = displacement.square().sum((1, 2)).sqrt() / norm_scale
                displacement *= (radius / length.clamp_min(1e-12)).clamp_max(1)[:, None, None]
                candidate = origin + displacement
                accept = errors(candidate) < current.detach()
                z = torch.where(accept[:, None, None], candidate, z.detach())
                step = torch.where(accept, (step * 1.15).clamp_max(radius / 2), step * .5)
    return z.detach()


def pack_rows(proposals, targets, device):
    """Pad once in original proposal order, retaining the planned inventory."""
    capacity = max(p.node_count for p in proposals)
    x = np.zeros((len(proposals), capacity, proposals[0].nodes.shape[-1]), np.float32)
    mask = np.zeros(x.shape[:2], bool)
    for i, p in enumerate(proposals):
        x[i, :p.node_count] = p.nodes
        mask[i, :p.node_count] = True
    q = np.stack([p.condition for p in proposals]).astype(np.float32)
    return tuple(torch.as_tensor(v, device=device) for v in (x, mask, q, targets))


def redraw_head(model, proposals, nodes, mask, q):
    """Only change embeddings; the decoder receives exactly the same conditions and inventory."""
    q = q if model.condition_scale is None else q / torch.as_tensor(model.condition_scale, device=q.device)
    x = nodes if model.head_transform is None else model.head_transform(nodes)
    a, d, p = model.head.predict(x, q, mask)
    a, d, p, z = (t.detach().cpu().numpy() for t in (a, d, p, nodes))
    return [replace(base, nodes=z[i, :base.node_count].copy(),
                    node_probabilities=a[i, :base.node_count].copy(),
                    degrees=d[i, :base.node_count].copy(),
                    edge_probabilities=p[i, :base.node_count, :base.node_count].copy())
            for i, base in enumerate(proposals)]


def projection_study(arm, output, *, seed=3971, draws=3, device="cpu",
                     radii=(.025, .05, .10, .20, .40), steps=24):
    arm, output = Path(arm), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol, _, _, validation, test = _study_data(arm, train_limit=1)
    model = NodeField.load(arm / "model.pkl", device=device)
    model.domain_adapter.workers = 1
    context = model.context
    if context.mode not in ("linear", "nonlinear"):
        raise ValueError("Use a learned context model for this ablation")
    original_settings = context.settings
    model.head.eval().requires_grad_(False)
    config = [("uncorrected", None, 0.), ("default", None, None)]
    config += [(f"{metric}_{radius:g}", metric, radius)
               for metric in ("relative", "standardized") for radius in radii]
    (output / "protocol.json").write_text(json.dumps(dict(source=str(arm.resolve()),
        domain=protocol["domain"], data=protocol, validation_seed=seed, test_seed=seed+1,
        draws=draws, steps=steps, arms=config, baseline_settings=original_settings.__dict__), indent=2))

    def evaluate(split, references, options, draw_seed):
        from networkx import convert_node_labels_to_integers
        records = model.domain_adapter.encode(references)
        refs = [convert_node_labels_to_integers(g) for g in model.domain_adapter.graphs(references)]
        conditions = np.repeat(np.stack([r.condition for r in records]), draws, axis=0)
        plan = model.planner(conditions)
        # Fix the stochastic node set before applying any correction.
        context.settings = replace(original_settings, steps=0)
        try:
            base = model.propose(conditions, seed=draw_seed)
        finally:
            context.settings = original_settings
        x, mask, q, targets = pack_rows(base, plan.reverse_target, model.device)
        table = []
        error, valid = ("relative_l2", "valid") if protocol["domain"] == "molecular" else ("structural_error", "exact")
        for name, metric, radius in options:
            start = perf_counter()
            with torch.no_grad():
                if name == "uncorrected":
                    z = x
                elif name == "default":
                    z = context.correct(x, mask, targets)
                else:
                    z = bounded_context_projection(context, x, mask, targets, radius=radius,
                                                   steps=steps, metric=metric)
                displacement = ((z-x).square().sum((1,2))/(mask.sum(1)*x.shape[-1])).sqrt().cpu().numpy()
                proposals = redraw_head(model, base, z, mask, q)
            projection_seconds = perf_counter() - start
            with FeasibilityRepair.resolve(model, 0, None, draw_seed, workers=1) as decoder:
                candidates = decoder.decode_many(proposals)
            rows = []
            for i, (p, c) in enumerate(zip(proposals, candidates)):
                j = i // draws
                align, rmse = match_nodes(records[j].nodes, p.nodes)
                rows.append(dict(query=j, draw=i % draws, shift_rmse=float(displacement[i]),
                                 embedding_rmse=rmse,
                                 **graph_row(model, refs[j], records[j], p, c, align,
                                             plan.reverse_target[i])))
            frame = pd.DataFrame(rows)
            frame.to_csv(output / f"{split}_{name}.csv", index=False)
            grouped = frame.groupby("query")
            keys = (error, valid, "feasible", "violations", "relative_context_error",
                    "head_edge_ap", "shift_rmse", "decoded")
            result = dict(arm=name, seconds=perf_counter()-start, projection_seconds=projection_seconds,
                          **{k: float(grouped[k].mean().mean()) for k in keys})
            table.append(result)
            pd.DataFrame(table).to_csv(output / f"{split}.csv", index=False)
            print(split, result, flush=True)
        return pd.DataFrame(table)

    val = evaluate("validation", validation, config, seed)
    err = "relative_l2" if protocol["domain"] == "molecular" else "structural_error"
    baseline = val[val.arm == "default"].iloc[0]
    # Primary: actual descriptor error on development, no material loss
    # of learned support (an independently measured constraint).
    eligible = val[val.feasible >= max(0, baseline.feasible - .025)]
    selected = eligible.sort_values([err, "violations", "seconds"]).iloc[0].arm
    chosen = [v for v in config if v[0] in ("uncorrected", "default", selected)]
    (output / "selected.json").write_text(json.dumps(dict(selected=selected,
        baseline="default", primary=err, support_margin=.025), indent=2))
    return val, evaluate("test", test, chosen, seed+1)
