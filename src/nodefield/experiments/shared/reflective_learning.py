"""Paired held-out evaluation of learning from verified graph feedback.

The public NodeField reflection API owns learning. This experiment runner
assembles matched continuation arms, validation-only selection and held-out
tests. The data and independent evaluation helpers are separate modules.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import pickle
import time
import numpy as np
import torch

from nodefield import NodeField
from .reflection_study_data import PINNED_RUNS, REPORT_FOLDER, ReflectionStudySettings, prepare_data
from .reflection_study_evaluation import (
    graph_json, graph_from_json, evaluate_stages, table_from_result,
    summarize, paired_comparison, load_report, _write_json,
    _teacher_diagnostics, _validation_key,
)

from .reflection_study_ablations import (
    tune_cached_teacher, run_artificial_observer_ablation, run_second_round,
    run_molecular_support_objective, merge_validation_variants,
)

__all__ = [
    "PINNED_RUNS", "REPORT_FOLDER", "ReflectionStudySettings", "prepare_data",
    "evaluate_stages", "graph_json", "graph_from_json", "table_from_result",
    "summarize", "paired_comparison", "load_report",
    "run_study", "tune_cached_teacher", "run_artificial_observer_ablation", "run_second_round",
    "run_molecular_support_objective", "merge_validation_variants", "finish_study",
]

def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}


def run_study(model_path, report_path, *, settings=ReflectionStudySettings(),
              csv_path=None, save_dir=None, development_only=False):
    """Compare unchanged, real-only continued, and verified reflection models.

    Validation first. Test is used once, with the prespecified settings and
    fixed draws/seeds for every arm. All models keep the original graph head,
    planner, descriptor and condition map. Only backbone weights are changed.
    """
    from nodefield import ExperimentalLearningSettings

    data = prepare_data(model_path, settings=settings, csv_path=csv_path)
    domain = data.domain
    base = NodeField.load(data.model_path, device=settings.generation_device)
    test_arms = {}
    evaluations = {}
    training = {}
    evaluations["baseline"] = [evaluate_stages(base, data, panel="validation",
        seed=settings.validation_seed, draws=settings.validation_draws,
        use_feasibility=settings.use_feasibility)]
    test_arms["baseline"] = _state(base)
    del base
    # The control receives the same number of optimizer updates and same
    # fitted coordinates as the reflective model; no extra teacher generation.
    for arm in ("real_only", "reflective"):
        model = NodeField.load(data.model_path, device=settings.device)
        cfg = ExperimentalLearningSettings(rounds=settings.rounds,
            teacher_draws=1 if arm == "real_only" else settings.teacher_draws,
            search_budget=0 if arm == "real_only" else settings.search_budget,
            steps_per_round=settings.steps, learning_rate=settings.learning_rate,
            batch_size=settings.batch_size,
            replay_fraction=1. if arm == "real_only" else settings.replay_fraction,
            min_gain=settings.min_gain, seed=settings.seed)
        print(f"{domain}: training {arm}", flush=True)
        t0 = time.perf_counter()
        result = model.learn_from_experiments(data.teacher_conditions,
            data.batches(model, batch_size=settings.batch_size, seed=settings.seed),
            settings=cfg, use_feasibility=settings.use_feasibility, verbose=1,
            validation_batches=data.batches(model, validation=True, batch_size=settings.batch_size))
        wall = time.perf_counter() - t0
        if save_dir is not None and arm == "reflective":
            cache_path = Path(save_dir) / domain / "verified_teacher.pkl"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as out:
                pickle.dump(result, out, protocol=pickle.HIGHEST_PROTOCOL)
        model.to(settings.generation_device)
        training[arm] = dict(settings=asdict(cfg), wall_seconds=wall,
            statistics=result.statistics, rounds=[asdict(r) for r in result.rounds],
            history=list(result.history), teacher=_teacher_diagnostics(model, data, result))
        evaluations[arm] = [evaluate_stages(model, data, panel="validation",
            seed=settings.validation_seed, draws=settings.validation_draws,
            use_feasibility=settings.use_feasibility)]
        test_arms[arm] = _state(model)
        if save_dir is not None:
            model.save(Path(save_dir) / domain / f"{arm}.pkl")
        # Persist partial validation progress so a slow experiment can be
        # resumed/reported without losing completed work.
        print(summarize(evaluations, domain).to_string(index=False), flush=True)
        del model
    selected = max(evaluations, key=lambda arm: _validation_key(evaluations[arm][0], domain))
    report = dict(domain=domain, checkpoint=data.model_path.name, manifest=data.manifest,
                  settings=asdict(settings), teacher_ids=data.teacher_ids,
                  training=training, validation_selected=selected, validation_selected_reflective="reflective",
                  evaluations=evaluations)
    _write_json(report_path, report)
    if development_only:
        return report
    report["test_arms"] = list(test_arms)
    # All three comparisons retained, even if the student is not selected.
    # Selection is reported separately from held-out measurement.
    for arm, state in test_arms.items():
        model = NodeField.load(data.model_path, device=settings.generation_device)
        model.backbone.load_state_dict(state)
        for seed in settings.test_seeds:
            evaluations[arm].append(evaluate_stages(model, data, panel="test", seed=seed,
                draws=settings.evaluation_draws, use_feasibility=settings.use_feasibility,
                workers=settings.evaluation_workers))
        _write_json(report_path, report)
        del model
    report["test_completed"] = True
    _write_json(report_path, report)
    print(summarize(evaluations, domain).to_string(index=False), flush=True)
    return report


def finish_study(model_path, report_path, *, save_dir, csv_path=None, all_arms=False,
                 test_seeds=None, evaluation_workers=None):
    """Freeze development selection and evaluate held-out graphs exactly once."""
    report = load_report(report_path)
    settings = ReflectionStudySettings(**report["settings"])
    if report.get("test_completed"):
        raise ValueError("The held-out evaluation has already been completed")
    if test_seeds is not None or evaluation_workers is not None:
        if any(e["panel"] == "test" for values in report["evaluations"].values() for e in values):
            raise ValueError("Cannot change held-out settings after test evaluation starts")
        settings = replace(settings,
            test_seeds=settings.test_seeds if test_seeds is None else tuple(test_seeds),
            evaluation_workers=settings.evaluation_workers if evaluation_workers is None else evaluation_workers)
        report["settings"] = asdict(settings)
    data = prepare_data(model_path, settings=settings, csv_path=csv_path, encode=False)
    if "validation_selected_reflective" not in report:
        report["validation_selected_reflective"] = max(
            (arm for arm in report["evaluations"] if arm.startswith("reflective")),
            key=lambda arm: _validation_key(report["evaluations"][arm][0], data.domain))
    student = report["validation_selected_reflective"]
    chosen = list(report["evaluations"]) if all_arms else ["baseline", "real_only", student]
    matched_control = report["training"].get("initial_only", {}).get("statistics", {})
    if not all_arms and matched_control.get("matched_reflective_arm") == student:
        chosen.append("initial_only")
    # A predeclared optional independent-verifier upper bound, never used to
    # choose the generic student. This arm is scientifically separate.
    if not all_arms and "grammar_verified" in report["evaluations"]:
        chosen.append("grammar_verified")
    if not all_arms and "grammar_objective" in report["evaluations"]:
        chosen.append("grammar_objective")
        if ("grammar_objective_high" in report["evaluations"]
                and _validation_key(report["evaluations"]["grammar_objective_high"][0], data.domain)
                > _validation_key(report["evaluations"]["grammar_objective"][0], data.domain)):
            chosen.append("grammar_objective_high")
        if "reflective_relabel" not in chosen:
            # Match the stronger-search learned observer to its exact-oracle
            # counterpart, even if another generic student won validation.
            chosen.append("reflective_relabel")
    if not all_arms and "reflective_round2" in report["evaluations"]:
        for extra in (report["validation_selected_round1"], "reflective_round2", "real_only_round2"):
            if extra not in chosen:
                chosen.append(extra)
    if (not all_arms and "reflective_support" in report["evaluations"]
            and "reflective_support" not in chosen
            and _validation_key(report["evaluations"]["reflective_support"][0], data.domain)
            >= _validation_key(report["evaluations"]["real_only"][0], data.domain)):
        chosen.append("reflective_support")
    report["test_arms"] = chosen
    _write_json(report_path, report)
    print(f"{data.domain}: validation selected {student}; test arms {chosen}", flush=True)
    report.setdefault("test_model_sha256", {})
    for arm in chosen:
        path = data.model_path if arm == "baseline" else Path(save_dir) / data.domain / f"{arm}.pkl"
        file = path / "model.pkl" if path.is_dir() else path
        actual_hash = hashlib.sha256(file.read_bytes()).hexdigest()
        known_hash = report["test_model_sha256"].setdefault(arm, actual_hash)
        if actual_hash != known_hash:
            raise ValueError(f"Test model checkpoint changed for {arm}")
        model = NodeField.load(path, device=settings.generation_device)
        complete = {e["seed"] for e in report["evaluations"][arm] if e["panel"] == "test"}
        for seed in settings.test_seeds:
            if seed in complete:
                continue
            report["evaluations"][arm].append(evaluate_stages(model, data,
                panel="test", seed=seed, draws=settings.evaluation_draws,
                use_feasibility=settings.use_feasibility, workers=settings.evaluation_workers))
            _write_json(report_path, report)
        del model
    report["test_completed"] = True
    _write_json(report_path, report)
    print(summarize(report["evaluations"], data.domain).to_string(index=False), flush=True)
    for reference in ("baseline", "real_only"):
        print(paired_comparison(report["evaluations"], data.domain,
              score_arm=student, reference_arm=reference).to_string(index=False), flush=True)
    return report


def _main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=tuple(PINNED_RUNS))
    p.add_argument("--run-root", type=Path)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--save-dir", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--generation-device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=251225)
    p.add_argument("--replay", type=int, default=3072)
    p.add_argument("--teacher", type=int, default=384)
    p.add_argument("--validation", type=int, default=24)
    p.add_argument("--test", type=int)
    p.add_argument("--teacher-draws", type=int, default=3)
    p.add_argument("--search-budget", type=int, default=12)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--replay-fraction", type=float, default=.75)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--min-gain", type=float, default=1e-6)
    p.add_argument("--validation-draws", type=int, default=4)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--no-feasibility", action="store_true")
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--finish", action="store_true")
    p.add_argument("--include-last", action="store_true")
    p.add_argument("--verify-grammar", action="store_true")
    p.add_argument("--alignment-only", action="store_true")
    p.add_argument("--include-alignment", action="store_true")
    p.add_argument("--observer-ablation", action="store_true")
    p.add_argument("--observer-high", action="store_true")
    p.add_argument("--second-round", action="store_true")
    p.add_argument("--support-objective", action="store_true")
    p.add_argument("--merge-validation", type=Path)
    p.add_argument("--teacher-workers", type=int, default=4)
    p.add_argument("--evaluation-workers", type=int)
    p.add_argument("--test-all-arms", action="store_true")
    p.add_argument("--test-seeds", type=int, nargs="+")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("high")
    cfg = ReflectionStudySettings(seed=a.seed, replay_count=a.replay, teacher_count=a.teacher,
        validation_count=a.validation, test_count=a.test, teacher_draws=a.teacher_draws,
        search_budget=a.search_budget, steps=a.steps, batch_size=a.batch_size,
        replay_fraction=a.replay_fraction, learning_rate=a.learning_rate, min_gain=a.min_gain,
        validation_draws=a.validation_draws, evaluation_draws=a.draws, rounds=a.rounds,
        evaluation_workers=a.evaluation_workers or 1,
        device=a.device, generation_device=a.generation_device,
        use_feasibility=False if a.no_feasibility else None)
    if a.model_path is None and a.run_root is None:
        p.error("Pass --run-root or --model-path")
    model_path = a.model_path or (a.run_root / PINNED_RUNS[a.domain])
    if a.tune:
        tune_cached_teacher(model_path, a.report, save_dir=a.save_dir,
                            csv_path=a.csv, include_unfiltered=a.include_last,
                            include_verified_grammar=a.verify_grammar,
                            include_light=not a.alignment_only, include_quality=not a.alignment_only,
                            include_preference=not a.alignment_only, include_initial_control=not a.alignment_only,
                            include_alignment=a.alignment_only or a.include_alignment)
    elif a.observer_ablation or a.observer_high:
        run_artificial_observer_ablation(model_path, a.report, save_dir=a.save_dir,
                                        search_budget=a.search_budget, workers=a.teacher_workers,
                                        high_only=a.observer_high)
    elif a.second_round:
        run_second_round(model_path, a.report, save_dir=a.save_dir,
                         csv_path=a.csv, workers=a.teacher_workers)
    elif a.support_objective:
        run_molecular_support_objective(model_path, a.report, save_dir=a.save_dir,
                                        csv_path=a.csv, teacher_count=a.teacher,
                                        workers=a.teacher_workers)
    elif a.merge_validation is not None:
        merge_validation_variants(a.report, a.merge_validation)
    elif a.finish:
        finish_study(model_path, a.report, save_dir=a.save_dir,
                     csv_path=a.csv, all_arms=a.test_all_arms, test_seeds=a.test_seeds,
                     evaluation_workers=a.evaluation_workers)
    else:
        run_study(model_path, a.report, settings=cfg,
                  csv_path=a.csv, save_dir=a.save_dir, development_only=a.development_only)


if __name__ == "__main__":
    _main()
