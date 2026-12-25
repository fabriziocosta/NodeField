"""Training-side diagnosis of the reflection teacher, without student fitting.

Compare the fitted learned reverse readout and an explicitly supplied exact
artificial-grammar verifier under matched generic edit budgets. The grammar
oracle is a separate diagnostic/upper-bound arm, never a domain-specific
graph constructor. No validation or test conditions are used.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from nodefield import NodeField, ExperimentalLearningSettings
from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar
from nodefield.training.experimental_learning import _backbone_digest
from nodefield.training.experimental_learning_teacher import _teacher_examples


PINNED_RUN = "20261224T234143-2e6314"
EXPECTED_SHA256 = "31ec480ce85948ab155e3dba6ede66b9dba21f1760aaf4f664b3cc4270552014"
DEFAULT_MODEL = Path(".artifacts/runs/artificial") / PINNED_RUN / "model.pkl"
CLASS_SEED = 271828
TEACHER_SEED = 9783
DRAW_COUNT = 3
CLASS_COUNT = 48
BATCH_SIZE = 16


@dataclass(frozen=True)
class TeacherArm:
    objective: str
    relabel: bool
    budget: int

    @property
    def name(self):
        return f"{self.objective}_{int(self.relabel)}_{self.budget}"


DEFAULT_ARMS = (
    TeacherArm("scorer", False, 12),
    TeacherArm("verifier", False, 24),
    TeacherArm("verifier", True, 24),
    TeacherArm("verifier", True, 48),
    TeacherArm("scorer", True, 96),
    TeacherArm("verifier", True, 96),
)


def exact_grammar_error(condition, candidates):
    """Independent actual-graph score, insensitive to graph metadata."""
    checker = ArtificialGrammar(ArtificialCondition.from_vector(condition))
    return np.asarray([checker.error(c.graph).total for c in candidates], dtype=float)


def training_conditions(model, *, count=CLASS_COUNT, seed=CLASS_SEED):
    """Use only the saved source model's condition-disjoint training classes."""
    metadata = model._loaded_provenance
    if not metadata or metadata.get("domain") != "artificial":
        raise ValueError("Use a fitted artificial NodeField with saved split metadata")
    classes = np.asarray(metadata["train_classes"], dtype=np.float32)
    forbidden = {tuple(q) for key in ("heldout_classes", "validation_classes")
                 for q in metadata.get(key, [])}
    if len(set(map(tuple, classes))) != len(classes):
        raise ValueError("Expected distinct source training classes")
    if set(map(tuple, classes)) & forbidden:
        raise ValueError("Sweep requires condition-disjoint source training classes")
    if not 1 <= count <= len(classes):
        raise ValueError("count must fit the source model's distinct training classes")
    rng = np.random.default_rng(seed)
    return classes[rng.choice(len(classes), count, replace=False)]


def summarize(arm, rows, elapsed):
    """Aggregate measured paired graphs only; report failures separately."""
    paired = [r for r in rows if r["error_before"] is not None]

    def avg(key):
        return float(np.mean([r[key] for r in paired])) if paired else None

    return dict(
        objective=arm.objective, relabel=arm.relabel, budget=arm.budget, n=len(paired),
        proxy_before=avg("proxy_before"), proxy_after=avg("proxy_after"),
        error_before=avg("error_before"), error_after=avg("error_after"),
        exact_before=sum(r["error_before"] == 0 for r in paired),
        exact_after=sum(r["error_after"] == 0 for r in paired),
        improved=sum(r["error_after"] < r["error_before"] for r in paired),
        worsened=sum(r["error_after"] > r["error_before"] for r in paired),
        accepted=sum(r["accepted"] for r in rows),
        attempts=sum(r["attempts"] for r in rows),
        evals=sum(r["evals"] for r in rows), seconds=elapsed,
    )


def run_arm(model_path, arm, *, count=CLASS_COUNT, class_seed=CLASS_SEED,
            teacher_seed=TEACHER_SEED, teacher_draws=DRAW_COUNT,
            batch_size=BATCH_SIZE, verbose=0, return_graphs=False):
    """Reload the unchanged checkpoint and evaluate one bounded teacher arm."""
    model = NodeField.load(model_path, device="cpu")
    model.head.eval()
    model.context.eval()
    model.backbone.eval()
    conditions = training_conditions(model, count=count, seed=class_seed)
    cfg = ExperimentalLearningSettings(
        teacher_draws=teacher_draws, teacher_workers=1,
        search_budget=arm.budget, teacher_objective=arm.objective,
        teacher_relabel_nodes=arm.relabel, batch_size=batch_size, seed=teacher_seed,
    )
    digest = _backbone_digest(model)
    start = time.monotonic()
    # Deliberately stop after actual-graph teacher search/verification.
    # Calling NodeField.reflect here would fit a student and confound this
    # diagnosis of the quality of the proposed pseudo-targets.
    records = _teacher_examples(
        model, conditions, cfg, 1, candidate_filter=None,
        verifier=exact_grammar_error if arm.objective == "verifier" else None,
        verbose=verbose,
    )
    if digest != _backbone_digest(model):
        raise AssertionError("Teacher-only search modified the frozen proposer")
    rows = []
    for row in records:
        if row.initial is None:
            before = after = None
        else:
            before, after = map(float, exact_grammar_error(row.condition, [row.initial, row.final]))
        record = dict(
            q=row.condition.tolist(), error_before=before, error_after=after,
            proxy_before=row.initial_score, proxy_after=row.final_score,
            accepted=row.accepted, attempts=row.teacher_attempts,
            evals=row.teacher_graph_evaluations,
        )
        # Optional topology records enable stronger replay diagnostics; the
        # original six-arm measurement retained numeric per-class records.
        if return_graphs:
            for key, candidate in (("initial_graph", row.initial), ("final_graph", row.final)):
                record[key] = None if candidate is None else dict(
                    nodes=[[int(u), dict(d)] for u, d in candidate.graph.nodes(data=True)],
                    edges=[[int(u), int(v), dict(d)] for u, v, d in candidate.graph.edges(data=True)],
                )
        rows.append(record)
    return dict(summary=summarize(arm, rows, time.monotonic() - start), rows=rows)


def matching_initial_scores(runs):
    """Check that recorded query order and both measured baselines match.

    Identical scoring is necessary but not sufficient to establish graph
    identity. The original report stored score rows, not graph identities;
    an optional graph-bearing rerun can additionally check exact isomorphism.
    """
    rows = [r["rows"] for r in runs.values()]
    if not rows:
        return False
    first = rows[0]
    return all(
        len(candidate) == len(first)
        and all(
            a["q"] == b["q"]
            and a["error_before"] == b["error_before"]
            and (
                a["proxy_before"] == b["proxy_before"]
                or a["proxy_before"] is not None and b["proxy_before"] is not None
                and np.isclose(a["proxy_before"], b["proxy_before"], rtol=1e-7, atol=1e-8)
            )
            for a, b in zip(first, candidate)
        )
        for candidate in rows
    )


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run_sweep(model_path, output, *, arms=DEFAULT_ARMS, count=CLASS_COUNT,
              class_seed=CLASS_SEED, teacher_seed=TEACHER_SEED,
              teacher_draws=DRAW_COUNT, batch_size=BATCH_SIZE, verbose=0,
              return_graphs=False):
    """Persist all per-class measurements, checking identical source baselines."""
    model_path = Path(model_path)
    actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = NodeField.load(model_path, device="cpu")
    source = model._loaded_provenance
    # Validate the training-only panel even before running the first arm.
    conditions = training_conditions(model, count=count, seed=class_seed)
    del model
    report = dict(
        checkpoint=model_path.parent.name, checkpoint_sha256=actual_sha,
        source_training_classes=len(source["train_classes"]), source_split=source["split"],
        class_count=count, class_seed=class_seed, teacher_seed=teacher_seed,
        teacher_draws=teacher_draws, batch_size=batch_size, teacher_workers=1,
        device="cpu", conditions=conditions.tolist(), runs={},
    )
    for arm in arms:
        result = run_arm(
            model_path, arm, count=count, class_seed=class_seed, teacher_seed=teacher_seed,
            teacher_draws=teacher_draws, batch_size=batch_size, verbose=verbose,
            return_graphs=return_graphs,
        )
        report["runs"][arm.name] = result
        report["matching_initial_scores"] = matching_initial_scores(report["runs"])
        write_report(output, report)
        print(json.dumps(result["summary"], allow_nan=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=CLASS_COUNT)
    parser.add_argument("--class-seed", type=int, default=CLASS_SEED)
    parser.add_argument("--teacher-seed", type=int, default=TEACHER_SEED)
    parser.add_argument("--teacher-draws", type=int, default=DRAW_COUNT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--arm", action="append", choices=[arm.name for arm in DEFAULT_ARMS],
                        help="Run selected arms rather than all six (repeatable)")
    parser.add_argument("--include-graphs", action="store_true")
    parser.add_argument("--allow-other-checkpoint", action="store_true",
                        help="Permit explicitly labeled exploratory runs with another checkpoint")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256 and not args.allow_other_checkpoint:
        raise ValueError("Checkpoint differs from the recorded teacher-sweep source; "
                         "pass --allow-other-checkpoint for an exploratory run")
    arms = tuple(a for a in DEFAULT_ARMS if args.arm is None or a.name in args.arm)
    result = run_sweep(
        args.checkpoint, args.output, arms=arms, count=args.count,
        class_seed=args.class_seed, teacher_seed=args.teacher_seed,
        teacher_draws=args.teacher_draws, batch_size=args.batch_size,
        verbose=int(args.verbose), return_graphs=args.include_graphs,
    )
    print(f"Measured starting scores match across arms: {result['matching_initial_scores']}")


if __name__ == "__main__":
    main()
