"""Validation-only reflection controls and experimental teacher/student ablations.

All alternative teachers and target constructions remain in the development
phase; the final held-out protocol is independent of these choices.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from nodefield.utils.artifact_io import load_trusted_artifact
import time

import numpy as np
import torch
from nodefield import NodeField
from .reflection_study_data import ReflectionStudySettings, prepare_data
from .reflection_study_evaluation import (
    evaluate_stages, summarize, load_report, _write_json, _teacher_diagnostics,
    _validation_key,
)


def tune_cached_teacher(model_path, report_path, *, save_dir, csv_path=None,
                        include_light=True, include_quality=True, include_unfiltered=False,
                        include_preference=True, include_initial_control=True, include_verified_grammar=False,
                        include_alignment=False):
    """Predeclared validation-only variants reuse one measured teacher cache.

    The source checkpoint, data split, replay sample, teacher queries, and
    projection/head parameters stay fixed. High-quality filtering uses only
    training-side teacher outcomes; the validation criterion is realized
    graph quality, not the teacher's learned score. No test evaluation here.
    """
    from nodefield import ExperimentalLearningSettings
    report = load_report(report_path)
    if any(e["panel"] == "test" for values in report["evaluations"].values() for e in values):
        raise ValueError("Do not tune on a report after held-out evaluation")
    settings = ReflectionStudySettings(**report["settings"])
    data = prepare_data(model_path, settings=settings, csv_path=csv_path)
    cache_path = Path(save_dir) / data.domain / "verified_teacher.pkl"
    with cache_path.open("rb") as stream:
        # Only our own local output from the identical pinned checkpoint.
        cached = load_trusted_artifact(stream)
    audit_model = NodeField.load(data.model_path, device="cpu")
    report["training"]["reflective"]["teacher"] = _teacher_diagnostics(audit_model, data, cached)
    del audit_model
    good = np.asarray([e.final_error for e in cached.examples if e.accepted], float)
    if not len(good):
        print(f"{data.domain}: no verified teacher examples to tune", flush=True)
        return report
    base_cfg = ExperimentalLearningSettings(**report["training"]["reflective"]["settings"])
    variants = {}
    if include_light:
        variants["reflective_light"] = replace(base_cfg, rounds=1,
            replay_fraction=.9, learning_rate=base_cfg.learning_rate / 2)
    if include_quality:
        variants["reflective_quality"] = replace(base_cfg, rounds=1,
            min_relative_gain=.15, max_teacher_error=float(np.quantile(good, .5)),
            replay_fraction=.8, learning_rate=base_cfg.learning_rate / 2)
    if include_preference:
        variants["reflective_preference"] = replace(base_cfg, rounds=1,
            preference_weight=.25, preference_margin=.05,
            replay_fraction=.75, learning_rate=base_cfg.learning_rate / 2)
    if include_alignment:
        variants["reflective_aligned"] = replace(base_cfg, rounds=1,
            teacher_alignment_steps=8, teacher_alignment_lr=.02,
            teacher_alignment_anchor=.5, teacher_alignment_radius=.1,
            learning_rate=base_cfg.learning_rate / 2)
    if include_unfiltered:
        variants["reflective_last"] = replace(base_cfg, rounds=1,
            restore_best=False)
    matched = tuple(replace(e, accepted=bool(e.accepted and e.initial_feasible and e.final_feasible))
                    for e in cached.examples)
    matched_count = sum(e.accepted for e in matched)
    if include_initial_control and matched_count and matched_count != int(len(good)):
        variants["reflective_matched"] = replace(base_cfg, rounds=1)
    if include_verified_grammar and data.domain == "artificial":
        # Not a generic teacher: an independent exact grammar gate is a
        # deliberately labelled extra source of supervised information.
        variants["grammar_verified"] = replace(base_cfg, rounds=1,
            replay_fraction=.75, learning_rate=base_cfg.learning_rate / 2)
    for arm, cfg in variants.items():
        model = NodeField.load(data.model_path, device=settings.device)
        print(f"{data.domain}: validating {arm}", flush=True)
        t0 = time.perf_counter()
        extra = {}
        if arm == "grammar_verified":
            from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar

            def verifier(condition, candidates):
                checker = ArtificialGrammar(ArtificialCondition.from_vector(condition))
                return np.array([checker(c.graph) for c in candidates], float)
            extra["verifier"] = verifier
        result = model.learn_from_experiments(data.teacher_conditions,
            data.batches(model, batch_size=settings.batch_size, seed=settings.seed),
            settings=cfg, use_feasibility=settings.use_feasibility,
            cached_examples=matched if arm == "reflective_matched" else cached.examples,
            verbose=1, **extra,
            validation_batches=data.batches(model, validation=True, batch_size=settings.batch_size))
        wall = time.perf_counter() - t0
        model.to(settings.generation_device)
        report["training"][arm] = dict(settings=asdict(cfg), wall_seconds=wall,
            statistics=result.statistics, rounds=[asdict(r) for r in result.rounds],
            history=list(result.history), teacher=_teacher_diagnostics(model, data, result))
        report["evaluations"][arm] = [evaluate_stages(model, data, panel="validation",
            seed=settings.validation_seed, draws=settings.validation_draws,
            use_feasibility=settings.use_feasibility)]
        model.save(Path(save_dir) / data.domain / f"{arm}.pkl")
        print(summarize(report["evaluations"], data.domain).to_string(index=False), flush=True)
        _write_json(report_path, report)
        del model
    if include_initial_control and matched_count:
        from nodefield.training.experimental_learning import encode_teacher_batch, _fit_student
        arm = "initial_only"
        cfg = replace(base_cfg, rounds=1)
        model = NodeField.load(data.model_path, device=settings.device)
        print(f"{data.domain}: matched first-draw control, {matched_count} paired feasible labels", flush=True)
        frozen = [m for m in (model.head, model.context, model.head_transform)
                  if isinstance(m, torch.nn.Module)]
        for m in frozen:
            m.eval().requires_grad_(False)
        # Historical random/unrefined synthetic control. No quality acceptance
        # is claimed for initial graphs; instead they are the exact paired
        # counterparts of the accepted, both-feasible improved examples.
        t0 = time.perf_counter()
        initial_batch = encode_teacher_batch(model, [e for e in matched if e.accepted], initial=True)
        h, before, after, best, restored = _fit_student(
            model, initial_batch, None,
            data.batches(model, batch_size=settings.batch_size, seed=settings.seed),
            data.batches(model, validation=True, batch_size=settings.batch_size),
            cfg, 1, 1)
        wall = time.perf_counter() - t0
        model.to(settings.generation_device)
        report["training"][arm] = dict(settings=asdict(cfg), wall_seconds=wall,
            statistics=dict(optimizer_steps=len(h), teacher_count=matched_count,
                            matched_reflective_arm="reflective" if matched_count == len(good) else "reflective_matched"),
            rounds=[dict(round=1, validation_before=before, validation_after=after,
                         best_step=best, restored_best=restored, optimizer_steps=len(h))],
            history=h, teacher=[])
        report["evaluations"][arm] = [evaluate_stages(model, data, panel="validation",
            seed=settings.validation_seed, draws=settings.validation_draws,
            use_feasibility=settings.use_feasibility)]
        model.save(Path(save_dir) / data.domain / f"{arm}.pkl")
        print(summarize(report["evaluations"], data.domain).to_string(index=False), flush=True)
        _write_json(report_path, report)
        del model
    # Keep reflective selection independent of the nonreflection controls.
    report["validation_selected_reflective"] = max(
        (arm for arm in report["evaluations"] if arm.startswith("reflective")),
        key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    report["validation_selected"] = max(report["evaluations"],
        key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    _write_json(report_path, report)
    return report


def run_artificial_observer_ablation(model_path, report_path, *, save_dir,
                                    search_budget=24, workers=4, high_only=False):
    """Fresh paired teachers with the same optional generic node relabel moves.

    Both teachers start from the same original checkpoint and use identical
    raw conditions, random proposal draws, local budget, replay and optimizer
    settings. Only the score guiding search differs. The exact-grammar arm is
    an explicitly task-aware oracle upper bound, not a generic method.
    """
    from nodefield import ExperimentalLearningSettings
    from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar

    report = load_report(report_path)
    if report["domain"] != "artificial":
        raise ValueError("This independent grammar experiment needs artificial graphs")
    if any(e["panel"] == "test" for values in report["evaluations"].values() for e in values):
        raise ValueError("Cannot tune observers after the held-out evaluation starts")
    settings = ReflectionStudySettings(**report["settings"])
    data = prepare_data(model_path, settings=settings)
    base = ExperimentalLearningSettings(**report["training"]["reflective"]["settings"])

    def verifier(condition, candidates):
        checker = ArtificialGrammar(ArtificialCondition.from_vector(condition))
        return np.array([checker(c.graph) for c in candidates], float)

    variants = ({"grammar_objective_high": "verifier"} if high_only else
                {"reflective_relabel": "scorer", "grammar_objective": "verifier"})
    # A broader-budget exploratory upper bound uses one request per balanced
    # original training class, instead of several requests for each class.
    teacher_conditions = (data.teacher_conditions[:len(data.manifest["dataset"]["train_classes"])]
                          if high_only else data.teacher_conditions)
    for arm, objective in variants.items():
        if arm in report["evaluations"]:
            continue
        model = NodeField.load(data.model_path, device=settings.device)
        cfg = replace(base, rounds=1, search_budget=search_budget,
                      teacher_relabel_nodes=True, teacher_workers=workers,
                      teacher_objective=objective)
        print(f"artificial: fresh paired observer-ablation {arm}", flush=True)
        tick = time.perf_counter()
        result = model.learn_from_experiments(teacher_conditions,
            data.batches(model, batch_size=settings.batch_size, seed=settings.seed),
            settings=cfg, use_feasibility=settings.use_feasibility,
            verifier=verifier if objective == "verifier" else None,
            verbose=1,
            validation_batches=data.batches(model, validation=True, batch_size=settings.batch_size))
        wall = time.perf_counter() - tick
        model.to(settings.generation_device)
        report["training"][arm] = dict(settings=asdict(cfg), wall_seconds=wall,
            statistics=result.statistics, rounds=[asdict(r) for r in result.rounds],
            history=list(result.history), teacher=_teacher_diagnostics(model, data, result))
        report["evaluations"][arm] = [evaluate_stages(model, data, panel="validation",
            seed=settings.validation_seed, draws=settings.validation_draws,
            use_feasibility=settings.use_feasibility)]
        model.save(Path(save_dir) / data.domain / f"{arm}.pkl")
        _write_json(report_path, report)
        print(summarize(report["evaluations"], data.domain).to_string(index=False), flush=True)
        del model
    report["validation_selected_reflective"] = max(
        (arm for arm in report["evaluations"] if arm.startswith("reflective")),
        key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    report["validation_selected"] = max(report["evaluations"],
        key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    # Older development reports recorded the acceptance verifier in the
    # "feedback" field. Recover the original learned score from the shared
    # default cache, retaining the independent acceptance error explicitly.
    default_teacher = {r["query"]: r for r in report["training"]["reflective"]["teacher"]}
    if "grammar_verified" in report["training"]:
        for r in report["training"]["grammar_verified"]["teacher"]:
            if "initial_acceptance_error" not in r:
                r["initial_acceptance_error"] = r["initial_feedback"]
                r["final_acceptance_error"] = r["final_feedback"]
                original = default_teacher[r["query"]]
                r["initial_feedback"] = original["initial_feedback"]
                r["final_feedback"] = original["final_feedback"]
    if high_only:
        report["observer_high_budget"] = dict(search_budget=search_budget,
            workers=workers, teacher_queries=len(teacher_conditions))
    else:
        report["observer_ablation"] = dict(search_budget=search_budget, workers=workers,
            controls=variants, actual_grammar_only_for_verifier=True)
    _write_json(report_path, report)
    return report


def run_second_round(model_path, report_path, *, save_dir, csv_path=None, workers=4):
    """Refresh a new teacher from the validation-selected first-round student.

    This is genuinely on-policy: no first-round synthetic target is reused.
    The same original training-only requests are sampled by the updated
    backbone under a fresh seed, then corrected and verified again. A matched
    second real-only continuation uses the same extra update budget.
    """
    from nodefield import ExperimentalLearningSettings
    report = load_report(report_path)
    if any(e["panel"] == "test" for values in report["evaluations"].values() for e in values):
        raise ValueError("Do not continue training after opening the held-out panel")
    settings = ReflectionStudySettings(**report["settings"])
    data = prepare_data(model_path, settings=settings, csv_path=csv_path)
    selected = report.get("validation_selected_reflective", "reflective")
    if selected == "reflective_round2":
        raise ValueError("A second round has already been run")
    report["validation_selected_round1"] = selected
    for arm, source in (("real_only_round2", "real_only"), ("reflective_round2", selected)):
        if arm in report["evaluations"]:
            continue
        model = NodeField.load(Path(save_dir) / data.domain / f"{source}.pkl",
                               device=settings.device)
        source_config = ExperimentalLearningSettings(**report["training"][source]["settings"])
        cfg = replace(source_config, rounds=1, seed=source_config.seed + 1,
                      teacher_workers=workers)
        print(f"{data.domain}: new on-policy continuation {source} → {arm}", flush=True)
        tick = time.perf_counter()
        result = model.learn_from_experiments(data.teacher_conditions,
            data.batches(model, batch_size=settings.batch_size, seed=settings.seed + 1),
            settings=cfg, use_feasibility=settings.use_feasibility, verbose=1,
            validation_batches=data.batches(model, validation=True, batch_size=settings.batch_size))
        wall = time.perf_counter() - tick
        model.to(settings.generation_device)
        source_steps = report["training"][source]["statistics"]["optimizer_steps"]
        report["training"][arm] = dict(settings=asdict(cfg), source_arm=source,
            cumulative_optimizer_steps=source_steps + result.statistics["optimizer_steps"],
            wall_seconds=wall, statistics=result.statistics, rounds=[asdict(r) for r in result.rounds],
            history=list(result.history), teacher=_teacher_diagnostics(model, data, result))
        report["evaluations"][arm] = [evaluate_stages(model, data, panel="validation",
            seed=settings.validation_seed, draws=settings.validation_draws,
            use_feasibility=settings.use_feasibility)]
        model.save(Path(save_dir) / data.domain / f"{arm}.pkl")
        _write_json(report_path, report)
        print(summarize(report["evaluations"], data.domain).to_string(index=False), flush=True)
        del model
    report["validation_selected_reflective"] = max(
        (arm for arm in report["evaluations"] if arm.startswith("reflective")),
        key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    report["validation_selected"] = max(report["evaluations"],
        key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    _write_json(report_path, report)
    return report


def run_molecular_support_objective(model_path, report_path, *, save_dir, csv_path=None,
                                    teacher_count=384, workers=4):
    """Test a feasibility-first teacher on the original training-side requests.

    A hard-valid but support-rejected initial graph may have lower raw
    descriptor discrepancy than a support-accepted repair. Since the former
    could not be returned by the configured generation API, teacher objective
    first orders Boolean support and then orders the same exact discrepancy.
    No hidden target or threshold relaxation is used.
    """
    from nodefield import ExperimentalLearningSettings
    report = load_report(report_path)
    if report["domain"] != "molecular":
        raise ValueError("This support experiment needs the molecular adapter")
    if any(e["panel"] == "test" for values in report["evaluations"].values() for e in values):
        raise ValueError("Cannot tune teacher support after opening the held-out panel")
    settings = ReflectionStudySettings(**report["settings"])
    data = prepare_data(model_path, settings=settings, csv_path=csv_path)
    arm = "reflective_support"
    model = NodeField.load(data.model_path, device=settings.device)
    estimator = model.ensure_feasibility()
    config = ExperimentalLearningSettings(**report["training"]["reflective"]["settings"])
    config = replace(config, rounds=1, teacher_objective="verifier",
                     teacher_draws=3, search_budget=12, teacher_workers=workers,
                     replay_fraction=.9, learning_rate=5e-5,
                     min_gain=1e-6, min_relative_gain=0., max_teacher_error=None)

    def support_first(condition, candidates):
        cost = model._score(condition, candidates)
        accepted = np.asarray(estimator.predict([c.graph for c in candidates]), dtype=bool)
        # All unsupported graphs have cost >=1; all supported graphs <1.
        # The within-group ordering remains exact descriptor discrepancy.
        return cost / (1 + cost) + (~accepted).astype(float)

    q = data.teacher_conditions[:teacher_count]
    tick = time.perf_counter()
    result = model.learn_from_experiments(q,
        data.batches(model, batch_size=settings.batch_size, seed=settings.seed),
        settings=config, use_feasibility=True, verifier=support_first, verbose=1,
        validation_batches=data.batches(model, validation=True, batch_size=settings.batch_size))
    wall = time.perf_counter() - tick
    model.to(settings.generation_device)
    report["training"][arm] = dict(settings=asdict(config), wall_seconds=wall,
        objective="Boolean feasibility first, then exact descriptor",
        statistics=result.statistics, rounds=[asdict(r) for r in result.rounds],
        history=list(result.history), teacher=_teacher_diagnostics(model, data, result))
    report["evaluations"][arm] = [evaluate_stages(model, data, panel="validation",
        seed=settings.validation_seed, draws=settings.validation_draws,
        use_feasibility=settings.use_feasibility)]
    model.save(Path(save_dir) / data.domain / f"{arm}.pkl")
    report["validation_selected_reflective"] = max(
        (name for name in report["evaluations"] if name.startswith("reflective")),
        key=lambda name: _validation_key(report["evaluations"][name][0], data.domain))
    report["validation_selected"] = max(report["evaluations"],
        key=lambda name: _validation_key(report["evaluations"][name][0], data.domain))
    _write_json(report_path, report)
    print(summarize(report["evaluations"], data.domain).to_string(index=False), flush=True)
    return report


def merge_validation_variants(report_path, supplemental_path):
    """Add independently executed, identically partitioned validation arms.

    The held-out panel must not have been opened. Match checkpoint, study
    settings and every validation condition/seed/stage before selecting a
    model. The source report's test panel and training data are untouched.
    """
    report, supplemental = load_report(report_path), load_report(supplemental_path)
    if any(e["panel"] == "test" for values in report["evaluations"].values() for e in values):
        raise ValueError("Cannot merge validation variants after held-out evaluation starts")
    if (report["domain"], report["checkpoint"]) != (supplemental["domain"], supplemental["checkpoint"]):
        raise ValueError("Supplemental validation checkpoint differs")
    for key in ("seed", "replay_count", "teacher_count", "validation_count", "batch_size",
                "validation_seed", "validation_draws", "device", "generation_device",
                "use_feasibility"):
        if report["settings"][key] != supplemental["settings"][key]:
            raise ValueError(f"Supplemental validation has mismatched {key}")

    def signature(evaluations):
        return [(r["query"], r["seed"], r["stage"], r["reference"])
                for e in evaluations for r in e["rows"]]
    baseline = signature(report["evaluations"]["baseline"])
    for arm, values in supplemental["evaluations"].items():
        if arm in report["evaluations"] or any(e["panel"] != "validation" for e in values):
            raise ValueError(f"Unexpected supplemental arm {arm}")
        if signature(values) != baseline:
            raise ValueError(f"Supplemental validation panel differs for {arm}")
    report["training"].update(supplemental["training"])
    report["evaluations"].update(supplemental["evaluations"])
    report.setdefault("merged_validation_variants", []).extend(supplemental["evaluations"])
    if "source_settings_arm" in supplemental:
        report["residual_transfer_source_settings"] = supplemental["source_settings_arm"]
    report["validation_selected_reflective"] = max(
        (arm for arm in report["evaluations"] if arm.startswith("reflective")),
        key=lambda arm: _validation_key(report["evaluations"][arm][0], report["domain"]))
    report["validation_selected"] = max(report["evaluations"],
        key=lambda arm: _validation_key(report["evaluations"][arm][0], report["domain"]))
    _write_json(report_path, report)
    return report
