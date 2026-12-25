"""Actual-graph teacher search and independent verification."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from nodefield.optimization.types import OptimizationSettings
from nodefield.training.experimental_learning_types import ExperimentalExample


def _verified_scores(model, condition, candidates, verifier):
    if verifier is None:
        return model._score(condition, candidates)
    copies = [replace(c, graph=c.graph.copy()) for c in candidates]
    values = np.asarray(verifier(condition.copy(), copies), dtype=float)
    if values.shape != (len(candidates),) or not np.isfinite(values).all():
        raise ValueError("Verifier must return one finite discrepancy per actual graph")
    return values


def _improvement(initial, final, settings):
    threshold = max(settings.min_gain, settings.min_relative_gain * abs(initial))
    return initial - final > threshold and (
        settings.max_teacher_error is None or final <= settings.max_teacher_error
    )


def _finish_guided_teacher(model, candidate_filter, verifier, settings, round_no, query, q,
                           initial, pool, baseline_feasible, search_seed):
    from .feasibility_exploration import guided_graph_search
    guidance = settings.feasibility_guidance
    # In guided mode the verifier (if supplied) supplies independent fidelity.
    # Feasibility remains a separate measured term.
    def fidelity(candidates):
        return _verified_scores(model, q, candidates, verifier)

    start, end, feasible, evaluated, scored, attempts = guided_graph_search(
        model, q, [initial, *pool], guidance=guidance,
        budget=settings.search_budget, seed=search_seed, fidelity=fidelity,
        candidate_filter=candidate_filter,
    )
    independently_feasible = bool(start.violations == 0 and baseline_feasible)
    final_gate = bool(end.violations == 0 and model.ensure_feasibility().predict([end.candidate.graph])[0]
                      and model._accepted([end.candidate], candidate_filter)[0])
    keep = feasible and final_gate and _improvement(start.cost, end.cost, settings)
    before, after = (model._score(q, [start.candidate, end.candidate]) if verifier is not None
                     else (start.fidelity, end.fidelity))
    return ExperimentalExample(
        round_no, query, q.copy(), start.candidate, end.candidate,
        start.cost, end.cost, float(before), float(after), bool(keep),
        independently_feasible, final_gate, teacher_attempts=settings.teacher_draws + attempts,
        teacher_graph_evaluations=evaluated,
        verifier_evaluations=evaluated if verifier is not None else 0,
        teacher_objective=settings.teacher_objective,
        readout_evaluations=2 if verifier is not None else evaluated,
        feasibility_mode=guidance.mode, initial_violations=start.violations,
        final_violations=end.violations, initial_fidelity=start.fidelity, final_fidelity=end.fidelity,
    )


def _finish_teacher(model, candidate_filter, verifier, settings, round_no, query, q,
                    initial, pool, baseline_feasible, search_seed):
    """Finish one condition from already decoded proposals and its fixed seed."""
    if initial is None:
        return ExperimentalExample(
            round_no, query, q.copy(), None, None, None, None,
            None, None, False, teacher_attempts=1,
            teacher_objective=settings.teacher_objective)
    if settings.feasibility_guidance is not None:
        return _finish_guided_teacher(model, candidate_filter, verifier, settings, round_no,
                                      query, q, initial, pool, baseline_feasible, search_seed)
    # The default learned/exact readout drives search. An explicitly
    # supplied independent oracle can instead drive every teacher ranking.
    # No additional domain-specific move or target graph is introduced.
    optimize_verifier = settings.teacher_objective == "verifier"

    def objective(candidates):
        return _verified_scores(model, q, candidates, verifier) if optimize_verifier else model._score(q, candidates)

    if baseline_feasible:
        scores = objective(pool)
        initial_score = float(scores[0])
        evaluations = len(pool)
    else:
        measured = objective([initial, *pool])
        initial_score = float(measured[0])
        scores = measured[1:]
        evaluations = len(measured)
    if len(pool):
        idx = int(np.argmin(scores))
        teacher, teacher_score = pool[idx], float(scores[idx])
        teacher_feasible = True
    else:
        # The local search may find a feasible repair even if
        # every ordinary draw was rejected by the learned filter.
        teacher, teacher_score = initial, initial_score
        teacher_feasible = False
    # Existing graph-refinement policy is part of the teacher.
    # Count explicit graph scores, separate from hidden work an
    # externally supplied refiner may do.
    for _ in range(model.settings.generation.refine_rounds):
        refined = model._validate_candidate(model.refiner(q, teacher), teacher.proposal)
        if refined is None or not model._accepted([refined], candidate_filter)[0]:
            break
        value = float(objective([refined])[0])
        evaluations += 1
        if value >= teacher_score:
            break
        teacher, teacher_score, teacher_feasible = refined, value, True
    attempts = settings.teacher_draws
    if settings.search_budget:
        # Use the generic optimizer, but disable all count-changing
        # moves, global proposals and surrogate screening. Optionally
        # permit relabels for untyped slots, while N/E remain fixed;
        # an inferred atom/type inventory is otherwise preserved.
        proposal = teacher.proposal

        def oracle(graphs):
            return objective([replace(teacher, graph=g) for g in graphs])

        result = model.optimize(
            teacher.graph, oracle, maximize=False, batch_oracle=True,
            budget=settings.search_budget,
            seed_scores=[teacher_score],
            seed=search_seed,
            batch_size=min(6, settings.search_budget),
            settings=OptimizationSettings(
                strategy="local", screen_factor=1, variable_nodes=settings.teacher_relabel_nodes,
                variable_edges=False, min_nodes=proposal.node_count,
                max_nodes=proposal.node_count, parents=1, filter_seeds=False,
            ),
            use_feasibility=False, candidate_filter=candidate_filter,
        )
        attempts += result.attempts
        evaluations += result.oracle_calls
        if result.best_score < teacher_score:
            teacher = replace(
                teacher, graph=result.best_graph,
                diagnostics=dict(teacher.diagnostics, experimental_local_search=result.statistics),
            )
            model._validate_candidate(teacher, proposal)
            teacher_score = float(result.best_score)
            teacher_feasible = True
    if optimize_verifier:
        before, after = initial_score, teacher_score
        # Report the ordinary readout too, even when it moves in the
        # opposite direction. This distinguishes genuine independent
        # teacher improvements from readout-specific improvements.
        readout_before, readout_after = model._score(q, [initial, teacher])
        verifier_calls, readout_calls = evaluations, 2
    else:
        readout_before, readout_after = initial_score, teacher_score
        if verifier is None:
            before, after = initial_score, teacher_score
        else:
            before, after = _verified_scores(model, q, [initial, teacher], verifier)
        verifier_calls, readout_calls = 0 if verifier is None else 2, evaluations
    # With the scorer objective, require both scorer improvement and a
    # separately supplied verifier improvement. With the verifier
    # objective, the independently measured improvement is authoritative.
    keep = teacher_feasible and teacher_score < initial_score and _improvement(
        float(before), float(after), settings)
    return ExperimentalExample(
        round_no, query, q.copy(), initial, teacher, float(before), float(after),
        float(readout_before), float(readout_after), bool(keep), bool(baseline_feasible),
        bool(teacher_feasible), teacher_attempts=attempts, teacher_graph_evaluations=evaluations,
        verifier_evaluations=verifier_calls, teacher_objective=settings.teacher_objective,
        readout_evaluations=readout_calls)


_WORKER_STATE = None


def _initialize_worker(payload):
    """A private, read-only CPU snapshot per worker (never share MPS state)."""
    import cloudpickle
    import torch
    global _WORKER_STATE
    torch.set_num_threads(1)
    _WORKER_STATE = cloudpickle.loads(payload)


def _worker_decode(proposal):
    model, _, _ = _WORKER_STATE
    return model._validate_candidate(model.decoder(proposal), proposal)


def _worker_finish(args):
    model, candidate_filter, verifier = _WORKER_STATE
    return _finish_teacher(model, candidate_filter, verifier, *args)


def _snapshot(model, candidate_filter, verifier):
    import cloudpickle
    original_device = model.device
    # Use the main model for batched neural proposals; serialize exactly one
    # fitted CPU snapshot for each local-search process. The snapshot includes
    # the frozen scorer/readout and any compatible custom filter/verifier.
    try:
        if original_device.type != "cpu":
            model.to("cpu")
        return cloudpickle.dumps((model, candidate_filter, verifier))
    finally:
        if original_device.type != "cpu":
            model.to(original_device)


def _teacher_examples(model, conditions, settings, round_no, candidate_filter, verifier, verbose, *, draw_seed_stride=None):
    """Evaluate the first draw, then search toward precisely the same condition."""
    from contextlib import ExitStack
    from tqdm.auto import tqdm

    examples = []
    rng = np.random.default_rng(settings.seed + 1_000_003 * round_no)
    seed = int(rng.integers(2**30))
    workers = min(settings.teacher_workers, settings.batch_size, len(conditions))
    with ExitStack() as stack:
        executor = None
        if workers > 1:
            from joblib.externals.loky import ProcessPoolExecutor
            # Explicit pool lifetime avoids retaining a stale CPU model in
            # background processes after the on-policy round is complete.
            executor = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, initializer=_initialize_worker,
                initargs=(_snapshot(model, candidate_filter, verifier),),
                env={name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                            "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
            ))
        bar = stack.enter_context(tqdm(total=len(conditions), desc=f"Experiment {round_no}: teacher",
                                       unit="condition", disable=not verbose))
        # A hard-valid first draw supplies a measured baseline even when a
        # learned feasibility filter rejects it. Every teacher target must
        # pass that filter. Failed first decodes have no invented score.
        for start in range(0, len(conditions), settings.batch_size):
            queries = conditions[start : start + settings.batch_size]
            pools = [[] for _ in queries]
            baseline = [None] * len(queries)
            baseline_feasible = np.zeros(len(queries), dtype=bool)
            for draw in range(settings.teacher_draws):
                indices = np.arange(len(queries)) if not draw else np.flatnonzero(
                    [candidate is not None for candidate in baseline]
                )
                if not len(indices):
                    break
                stride = settings.teacher_draws if draw_seed_stride is None else draw_seed_stride
                proposals = model.propose(queries[indices], seed=seed + start * stride + draw)
                generated = (
                    [model._validate_candidate(model.decoder(p), p) for p in proposals]
                    if executor is None else executor.map(_worker_decode, proposals)
                )
                decoded = [(i, c) for i, c in zip(indices, generated) if c is not None]
                accepted = model._accepted([c for _, c in decoded], candidate_filter)
                for (i, candidate), keep in zip(decoded, accepted):
                    if not draw:
                        baseline[i] = candidate
                        baseline_feasible[i] = keep
                    if keep or settings.feasibility_guidance is not None:
                        pools[i].append(candidate)
            # Assign one deterministic per-condition random seed in the
            # previous serial order, independently of worker completion.
            jobs = [
                (settings, round_no, start + i, q, baseline[i], pools[i], baseline_feasible[i],
                 int(rng.integers(2**30)) if baseline[i] is not None and settings.search_budget else 0)
                for i, q in enumerate(queries)
            ]
            finished = (
                [_finish_teacher(model, candidate_filter, verifier, *args) for args in jobs]
                if executor is None else list(executor.map(_worker_finish, jobs))
            )
            examples.extend(finished)
            bar.update(len(queries))
            if verbose:
                bar.set_postfix(accepted=sum(e.accepted for e in examples))
    return examples


def _reuse_teachers(model, conditions, cached_examples, settings, candidate_filter, verifier):
    """Recheck measured, previously accepted graph pairs without new search."""
    if len(cached_examples) != len(conditions):
        raise ValueError("Cached teacher examples must align to the supplied condition rows")
    current = []
    for i, (q, row) in enumerate(zip(conditions, cached_examples)):
        if not isinstance(row, ExperimentalExample) or row.query != i or not np.array_equal(row.condition, q):
            raise ValueError("Cached teachers must retain the original condition order")
        if row.teacher_objective != settings.teacher_objective:
            raise ValueError("Cached teachers must use the original teacher_objective")
        if getattr(row, "feasibility_mode", None) != (settings.feasibility_guidance.mode if settings.feasibility_guidance else None):
            # The no-decode row has no measured search policy.
            if row.initial is not None:
                raise ValueError("Cached teacher guidance must match the requested mode")
        if not row.accepted:
            current.append(replace(row, round=1, accepted=False, training_condition=None, teacher_attempts=0,
                                   teacher_graph_evaluations=0, verifier_evaluations=0,
                                   readout_evaluations=0))
            continue
        if row.initial is None or row.final is None:
            raise ValueError("A verified cached pair needs both actual graphs")
        plan = model.planner(q[None])
        for candidate in (row.initial, row.final):
            model._validate_candidate(candidate, candidate.proposal)
            if (len(candidate.graph) != plan.node_counts[0]
                    or candidate.graph.number_of_edges() != plan.edge_counts[0]
                    or not np.array_equal(candidate.proposal.condition, q)):
                raise ValueError("Cached graph differs from the original request inventory")
        estimator = model.ensure_feasibility() if settings.feasibility_guidance is not None else None
        # In the guided case the exact Boolean estimator is evaluated once
        # below; do not redundantly call the same bound method as a filter.
        if estimator is not None and getattr(candidate_filter, "__self__", None) is estimator:
            initial_feasible, final_feasible = True, True
        else:
            initial_feasible, final_feasible = model._accepted([row.initial, row.final], candidate_filter)
        before, after = model._score(q, [row.initial, row.final])
        if verifier is None:
            if row.verifier_evaluations:
                raise ValueError("Reusing independently verified teachers requires the original verifier")
            initial_error, final_error = before, after
        else:
            initial_error, final_error = _verified_scores(model, q, [row.initial, row.final], verifier)
        if settings.feasibility_guidance is not None:
            from .feasibility_exploration import assess_candidates
            guidance = settings.feasibility_guidance
            a, b = assess_candidates(model, q, [row.initial, row.final], guidance,
                                     lambda candidates: [initial_error, final_error])
            initial_fidelity, initial_v, _, initial_cost = a
            final_fidelity, final_v, _, final_cost = b
            initial_gate, final_gate = estimator.predict([row.initial.graph, row.final.graph])
            current.append(replace(
                row, round=1, training_condition=None, initial_error=initial_cost, final_error=final_cost,
                initial_score=float(before), final_score=float(after),
                initial_feasible=bool(initial_gate and initial_feasible),
                final_feasible=bool(final_gate and final_feasible),
                accepted=bool(final_gate and final_feasible and final_v == 0
                              and final_fidelity <= initial_fidelity + guidance.max_fidelity_degradation
                              and _improvement(initial_cost, final_cost, settings)),
                initial_violations=initial_v, final_violations=final_v,
                initial_fidelity=initial_fidelity, final_fidelity=final_fidelity,
                teacher_attempts=0, teacher_graph_evaluations=2,
                verifier_evaluations=0 if verifier is None else 2, readout_evaluations=2))
            continue
        current.append(replace(
            row, round=1, training_condition=None, initial_error=float(initial_error), final_error=float(final_error),
            initial_score=float(before), final_score=float(after),
            accepted=bool(final_feasible and (settings.teacher_objective == "verifier" or after < before)
                          and _improvement(initial_error, final_error, settings)),
            initial_feasible=bool(initial_feasible), final_feasible=bool(final_feasible),
            teacher_attempts=0, teacher_graph_evaluations=2,
            verifier_evaluations=0 if verifier is None else 2, readout_evaluations=2,
        ))
    return current
