"""Actual graph re-encoding and the graph-balanced student objective."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace

import numpy as np
import torch

from nodefield.generation.joint_set import slot_labels
from nodefield.contracts import EncodedBatch
from nodefield.training.loss import joint_training_loss
from nodefield.training.early_stopping import EarlyStopping
from nodefield.training.node_matching import align_node_sets
from nodefield.training.experimental_learning_types import ExperimentalExample


def encode_teacher_batch(model, records: Sequence[ExperimentalExample], *, initial=False) -> EncodedBatch:
    """Construct a training batch from actual graph features and original q.

    A domain adapter supplies `encode_generated(graphs, conditions)`: it must
    use the already-fitted feature transform and actual labels/adjacency of
    each generated graph, not proposal vectors or graph metadata. This
    function never calls a representation fitter. With initial=True it
    encodes the paired, poorer actual baseline graph for preference training.
    """
    encode = getattr(model.domain_adapter, "encode_generated", None)
    if not callable(encode):
        raise ValueError("Experimental learning requires domain_adapter.encode_generated(graphs, conditions)")
    if not records or any(not r.accepted or r.final is None for r in records):
        raise ValueError("Encode only nonempty verified teacher examples")
    q = np.stack([r.condition for r in records]).astype(np.float32)
    graphs = [(r.initial if initial else r.final).graph for r in records]
    rows = encode(graphs, q)
    if len(rows) != len(q):
        raise ValueError("Graph encoder must return exactly one record per example")
    plan = model.planner(q)
    n = np.asarray(plan.node_counts, dtype=int)
    e = np.asarray(plan.edge_counts, dtype=int)
    counts = (np.asarray(plan.inventory, dtype=int) if plan.inventory is not None
              else np.column_stack((n, np.zeros((len(q), model.backbone.n_types - 1), dtype=int))))
    if n.max() > model.backbone.capacity:
        raise ValueError("Teacher graph exceeds model capacity")
    if counts.shape != (len(q), model.backbone.n_types) or np.any(counts < 0) or not np.array_equal(counts.sum(1), n):
        raise ValueError("Teacher request plan has invalid type inventory")
    size = int(n.max())
    x = np.zeros((len(q), size, model.backbone.node_dim), dtype=np.float32)
    labels = np.zeros((len(q), size), dtype=np.int64)
    adj = np.zeros((len(q), size, size), dtype=np.int64)
    for i, (g, r, k) in enumerate(zip(graphs, rows, n)):
        if not np.array_equal(r.condition, q[i]):
            raise ValueError("Teacher graph must retain the original requested condition")
        if (r.nodes.shape != (k, model.backbone.node_dim) or r.labels.shape != (k,)
                or r.adjacency.shape != (k, k) or len(g) != k
                or g.number_of_edges() != e[i] or np.count_nonzero(np.triu(r.adjacency, 1)) != e[i]
                or not np.isfinite(r.nodes).all() or not np.isfinite(r.labels).all()
                or not np.isfinite(r.adjacency).all()
                or not np.equal(r.labels, r.labels.astype(int)).all()
                or not np.equal(r.adjacency, r.adjacency.astype(int)).all()
                or not np.array_equal(r.adjacency, r.adjacency.T)
                or np.any(np.diag(r.adjacency))
                or np.any(r.labels < 0) or np.any(r.labels >= model.head.n_labels)
                or np.any(r.adjacency < 0) or np.any(r.adjacency > model.head.n_edge_types)):
            raise ValueError("Teacher graph encoding violates dimensions or request inventory")
        x[i, :k], labels[i, :k], adj[i, :k, :k] = r.nodes, r.labels, r.adjacency
    scale = model.condition_scale
    if scale is None:
        scale = 1.0
    elif isinstance(scale, torch.Tensor):
        scale = scale.detach().cpu().numpy()

    def tensor(v, dtype=None):
        return torch.as_tensor(v, device=model.device, dtype=dtype)

    target = plan.additive_goal if model.context is not None and model.context.mode == "sum" else plan.reverse_target
    if target is None and model.context is not None and model.context.mode != "sum":
        target = q
    return EncodedBatch(
        tensor(q / np.asarray(scale), torch.float32), tensor(x), tensor(labels), tensor(adj),
        tensor(n, torch.long), tensor(e, torch.float32), tensor(counts, torch.float32),
        tensor(slot_labels(counts, size), torch.long),
        goal=None if plan.additive_goal is None else tensor(plan.additive_goal, torch.float32),
        reverse_target=None if target is None else tensor(target, torch.float32),
        raw_condition=tensor(q, torch.float32),
    )


def _batch_to(batch, device, indices=None):
    def take(value):
        if value is None:
            return None
        if indices is not None:
            value = value.index_select(0, torch.as_tensor(indices, device=value.device))
        return value.to(device)
    result = EncodedBatch(**{f.name: take(getattr(batch, f.name, None)) for f in fields(EncodedBatch)})
    if indices is not None:
        # A small sampled batch does not need padding up to the largest
        # graph of the entire teacher cache.
        width = int(result.node_counts.max())
        result = replace(
            result, nodes=result.nodes[:, :width], labels=result.labels[:, :width],
            adjacency=result.adjacency[:, :width, :width], slots=result.slots[:, :width],
            target_groups=None if result.target_groups is None else result.target_groups[:, :width],
        )
    return result



def matched_preference_loss(nodes, mask, improved, initial, *, type_weight=0.0, margin=0.05):
    """Margin rank the two actual graphs in permutation-invariant node space.

    Each member of the pair is matched independently to the *same* predicted
    set. Compare graph-balanced embedding discrepancies, not a single
    arbitrary row ordering. A positive margin asks the proposal to be closer
    to the measured improvement than to its own poorer predecessor. The
    ordinary positive imitation loss and real replay retain the anchor.
    """
    if not torch.equal(improved.node_counts, initial.node_counts) or not torch.equal(improved.q, initial.q):
        raise ValueError("Preference pairs must share the original request and inventory")

    def distance(batch):
        aligned, _, _ = align_node_sets(
            nodes, batch.nodes, batch.labels, batch.adjacency, batch.slots,
            batch.node_counts, type_weight, target_groups=batch.target_groups,
        )
        return ((nodes - aligned).square().mean(-1) * mask).sum(1) / mask.sum(1).clamp_min(1)

    return torch.relu(margin + distance(improved) - distance(initial)).mean()


def matched_local_preference_loss(nodes, mask, improved, initial, node_errors, *,
                                  type_weight=0.0, margin=0.05):
    """Prefer the actual repaired graph locally at diagnosed violating nodes.

    Match the initial and improved node sets independently to the same
    predicted slots. Carry the initial graph's measured node violation
    weights through its matching permutation, rather than comparing
    arbitrary node identifiers across alternate draws. Zero-weight graphs
    (already feasible) contribute zero to this loss.
    """
    if not torch.equal(improved.node_counts, initial.node_counts) or not torch.equal(improved.q, initial.q):
        raise ValueError("Local preference pairs must share a request and inventory")
    if node_errors.shape != initial.labels.shape or not torch.isfinite(node_errors).all() or (node_errors < 0).any():
        raise ValueError("Local preference needs aligned nonnegative node errors")
    good, _, _ = align_node_sets(nodes, improved.nodes, improved.labels, improved.adjacency,
                                 improved.slots, improved.node_counts, type_weight,
                                 target_groups=improved.target_groups)
    bad, _, _, order = align_node_sets(nodes, initial.nodes, initial.labels, initial.adjacency,
                                      initial.slots, initial.node_counts, type_weight,
                                      target_groups=initial.target_groups, return_order=True)
    weights = node_errors.gather(1, order) * mask
    gap = (nodes-good).square().mean(-1) - (nodes-bad).square().mean(-1)
    per_graph = (torch.relu(margin + gap) * weights).sum(1) / weights.sum(1).clamp_min(1.)
    return per_graph.mean()


def _fit_student(model, teacher, negative, replay_batches, validation_batches, settings, round_no, verbose,
                 *, preference_positive=None, negative_weights=None, loss_fn=joint_training_loss):
    """Same matched node/graph/context criterion, with a mixed training batch."""
    from tqdm.auto import tqdm

    rng = np.random.default_rng(settings.seed + round_no)
    torch.manual_seed(settings.seed + round_no)
    training = model.settings.training

    def loss(batch):
        return loss_fn(
            model.backbone, model.head, batch, settings=training,
            context=model.context, head_transform=model.head_transform,
        )

    @torch.no_grad()
    def validate():
        model.backbone.eval()
        mean, n = 0.0, 0
        for batch in validation_batches():
            batch = _batch_to(batch, model.device)
            value = float(loss(batch).total.detach().cpu())
            mean += value * len(batch.q)
            n += len(batch.q)
        if not n:
            raise ValueError("Empty experimental learning validation batch factory")
        return mean / n

    stopper = (
        EarlyStopping(settings.patience, settings.validation_min_delta)
        if validation_batches is not None else None
    )
    validation_before = None
    if stopper is not None:
        validation_before = validate()
        stopper.observe(model.backbone, validation_before, 0)
    if teacher is None and settings.replay_fraction < 1:
        return [], validation_before, validation_before, None, False

    # Sample the same *total* number of graphs per gradient update in all
    # variants. Compute two independently graph-balanced losses, which is
    # equivalent to the weighted concatenation but avoids padding/coordinate
    # ambiguities when real and teacher batches differ in active width.
    size = settings.batch_size
    replay_count = size if teacher is None else min(size - 1, max(1, round(size * settings.replay_fraction)))
    synthetic_count = size - replay_count
    model.backbone.train()
    optimizer = torch.optim.AdamW(model.backbone.parameters(), lr=settings.learning_rate)
    stream = iter(replay_batches())
    history = []

    def next_replay():
        nonlocal stream
        try:
            batch = next(stream)
        except StopIteration:
            stream = iter(replay_batches())
            try:
                batch = next(stream)
            except StopIteration as exc:
                raise ValueError("Experimental learning needs nonempty real replay batches") from exc
        if not len(batch.q):
            raise ValueError("Empty real replay batch")
        indices = rng.choice(len(batch.q), replay_count, replace=len(batch.q) < replay_count)
        return _batch_to(batch, model.device, indices)

    with tqdm(range(settings.steps_per_round), desc=f"Experiment {round_no}: student",
              unit="step", disable=not verbose) as bar:
        for step in bar:
            model.backbone.train()
            optimizer.zero_grad(set_to_none=True)
            real_loss = loss(next_replay()).total
            total = real_loss * replay_count / size
            pseudo_loss = imitation = preference = local_preference = None
            if synthetic_count:
                ids = rng.choice(len(teacher.q), synthetic_count, replace=len(teacher.q) < synthetic_count)
                improved = _batch_to(teacher, model.device, ids)
                output = loss(improved)
                pseudo_loss = imitation = output.total
                if settings.preference_weight or settings.local_preference_weight:
                    initial = _batch_to(negative, model.device, ids)
                    actual_improved = improved if preference_positive is None else _batch_to(
                        preference_positive, model.device, ids)
                    if settings.preference_weight:
                        preference = matched_preference_loss(
                            output.nodes, output.mask, actual_improved, initial,
                            type_weight=training.type_weight, margin=settings.preference_margin,
                        )
                        pseudo_loss = pseudo_loss + settings.preference_weight * preference
                    if settings.local_preference_weight:
                        if negative_weights is None:
                            raise ValueError("Local preference needs actual initial diagnostics")
                        weights = negative_weights.index_select(
                            0, torch.as_tensor(ids, device=negative_weights.device)
                        )[:, :initial.labels.shape[1]].to(model.device)
                        local_preference = matched_local_preference_loss(
                            output.nodes, output.mask, actual_improved, initial, weights,
                            type_weight=training.type_weight, margin=settings.preference_margin,
                        )
                        pseudo_loss = pseudo_loss + settings.local_preference_weight * local_preference
                total = total + pseudo_loss * synthetic_count / size
            if not torch.isfinite(total):
                raise ValueError("Non-finite experimental learning training loss")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.backbone.parameters(), training.gradient_clip)
            optimizer.step()
            row = dict(round=round_no, step=step + 1, loss=float(total.detach().cpu()),
                       real_loss=float(real_loss.detach().cpu()),
                       pseudo_loss=None if pseudo_loss is None else float(pseudo_loss.detach().cpu()),
                       imitation_loss=None if imitation is None else float(imitation.detach().cpu()),
                       preference_loss=None if preference is None else float(preference.detach().cpu()),
                       local_preference_loss=None if local_preference is None else float(local_preference.detach().cpu()),
                       real_examples=replay_count, pseudo_examples=synthetic_count)
            history.append(row)
            check = stopper is not None and (
                (step + 1) % settings.validation_interval == 0 or step + 1 == settings.steps_per_round
            )
            stop = False
            if check:
                val = validate()
                stop = stopper.observe(model.backbone, val, step + 1)
                row.update(validation_loss=val, best_validation_loss=stopper.best_loss, best_step=stopper.best_step)
            if verbose and (check or (step + 1) % max(1, settings.steps_per_round // 20) == 0):
                bar.set_postfix(loss=f"{row['loss']:.5g}", **(
                    {"best_val": f"{stopper.best_loss:.5g}"} if stopper is not None else {}
                ))
            if stop:
                break
    restored = stopper is not None and settings.restore_best
    if restored:
        stopper.restore(model.backbone)
    validation_after = validate() if stopper is not None else None
    model.backbone.eval()
    return history, validation_before, validation_after, None if stopper is None else stopper.best_step, restored
