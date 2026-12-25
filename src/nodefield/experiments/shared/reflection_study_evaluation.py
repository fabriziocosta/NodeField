"""Independent realized-graph metrics for a matched reflection study.

The teacher's own readout is recorded separately from exact structural
correctness; failures and repeated draw seeds have explicit accounting.
"""
from __future__ import annotations

from pathlib import Path
from contextlib import ExitStack
import gzip
import json
import os
import time
import networkx as nx
import numpy as np
import pandas as pd

def graph_json(graph):
    if graph is None:
        return None
    return {"nodes": [[int(u), dict(d)] for u, d in graph.nodes(data=True)],
            "edges": [[int(u), int(v), dict(d)] for u, v, d in graph.edges(data=True)]}


def graph_from_json(value):
    if value is None:
        return None
    g = nx.Graph()
    g.add_nodes_from((u, d) for u, d in value["nodes"])
    g.add_edges_from((u, v, d) for u, v, d in value["edges"])
    return g


def _reference_graph(domain, example):
    if domain == "artificial":
        return example
    from nodefield.domains.molecular.features import typed_graph
    return typed_graph(example.atoms, example.adjacency)


def _reference_id(domain, example):
    if domain == "artificial":
        return tuple(map(int, example.graph["training_condition"][:4]))
    return example.smiles


def _candidate_metrics(model, domain, q, candidate, *, reference=None, training_identities=None):
    row = model.domain_adapter.evaluate(q, candidate)
    row["decoded"] = candidate is not None
    row["graph"] = graph_json(None if candidate is None else candidate.graph)
    if domain == "molecular":
        if reference is not None:
            row["exact"] = row.get("smiles") == reference.smiles and row["valid"]
        row["training_novel"] = bool(row["valid"] and row["smiles"] not in (training_identities or set()))
    return row


_DECODER = None


def _initialize_decode_worker(payload):
    import cloudpickle
    import torch
    global _DECODER
    torch.set_num_threads(1)
    _DECODER = cloudpickle.loads(payload)


def _decode_worker(proposal):
    return _DECODER(proposal)


def evaluate_stages(model, data, *, panel, seed, draws, use_feasibility=None,
                    verbose=True, workers=1, rank_candidates=True, include_unranked=False):
    """Evaluate one proposal and its same-budget selected portfolio.

    Stage "initial" is the first decoded graph, *before* optional learned
    rejection (validity and Boolean acceptance are reported separately).
    Stage "final" is the best condition-scored graph from exactly the
    requested number of draws, after optional feasibility and graph refiner.
    It is not selected by independent grammar error or reference identity.
    For feedback ablations, rank_candidates=False takes the first accepted
    candidate instead. include_unranked records that counterfactual from the
    same accepted portfolio without any extra decode.
    """
    if workers < 1:
        raise ValueError("Evaluation workers must be positive")
    if panel == "validation":
        q, examples = data.validation_conditions, data.validation_examples
    elif panel == "test":
        q, examples = data.test_conditions, data.test_examples
    else:
        raise ValueError("Choose validation or test")
    filter_ = model._resolve_candidate_filter(None, use_feasibility)
    start = time.perf_counter()
    pools = [[] for _ in q]
    raw_pools = [[] for _ in q]
    first = [None for _ in q]
    first_accepted = [False for _ in q]
    raw_decoded = np.zeros(len(q), int)
    accepted_count = np.zeros(len(q), int)
    with ExitStack() as stack:
        executor = None
        if workers > 1:
            import cloudpickle
            from joblib.externals.loky import ProcessPoolExecutor
            executor = stack.enter_context(ProcessPoolExecutor(
                max_workers=min(workers, len(q)), initializer=_initialize_decode_worker,
                initargs=(cloudpickle.dumps(model.decoder),),
                env={name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                            "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
            ))
        for draw in range(draws):
            proposals = model.propose(q, seed=seed + draw)
            decoded = ([model.decoder(p) for p in proposals] if executor is None
                       else executor.map(_decode_worker, proposals))
            candidates = [model._validate_candidate(c, p) for p, c in zip(proposals, decoded)]
            valid_indices = [i for i, c in enumerate(candidates) if c is not None]
            decisions = model._accepted([candidates[i] for i in valid_indices], filter_)
            decisions_by_index = dict(zip(valid_indices, map(bool, decisions)))
            raw_decoded += [c is not None for c in candidates]
            for i in valid_indices:
                raw_pools[i].append(candidates[i])
            if draw == 0:
                first = candidates
                first_accepted = [decisions_by_index.get(i, False) for i in range(len(q))]
            for i, keep in decisions_by_index.items():
                if keep:
                    pools[i].append(candidates[i])
                    accepted_count[i] += 1
    rows = []
    for i, (condition, example, initial, pool) in enumerate(zip(q, examples, first, pools)):
        first_row = _candidate_metrics(model, data.domain, condition, initial,
              reference=example, training_identities=data.training_identities)
        first_row["accepted"] = first_accepted[i]
        first_row["feedback"] = (float(model._score(condition, [initial])[0])
                                 if initial is not None else None)
        final = None
        if pool:
            scores = model._score(condition, pool)
            best = int(np.argmin(scores)) if rank_candidates else 0
            final = model._refine_candidate(condition, pool[best], filter_, score=scores[best])
        final_row = _candidate_metrics(model, data.domain, condition, final,
              reference=example, training_identities=data.training_identities)
        final_row["accepted"] = final is not None
        final_row["feedback"] = float(model._score(condition, [final])[0]) if final is not None else None
        if data.domain == "molecular":
            # Diagnostic only: choose from the same hard-valid draws before
            # Boolean support filtering. Never return this ungated graph in
            # place of the actual gated output.
            raw_pool = raw_pools[i]
            raw_best = (raw_pool[int(np.argmin(model._score(condition, raw_pool))) if rank_candidates else 0]
                        if raw_pool else None)
            raw_metrics = model.domain_adapter.evaluate(condition, raw_best)
            final_row.update(ungated_valid=bool(raw_metrics["valid"]),
                             ungated_cosine=raw_metrics["cosine"],
                             ungated_relative_l2=raw_metrics["relative_l2"])
        stages = [("initial", first_row), ("final", final_row)]
        if include_unranked:
            unranked = _candidate_metrics(model, data.domain, condition, pool[0] if pool else None,
                reference=example, training_identities=data.training_identities)
            unranked["accepted"] = bool(pool)
            unranked["feedback"] = float(model._score(condition, [pool[0]])[0]) if pool else None
            stages.append(("unranked", unranked))
        for stage, metrics in stages:
            rows.append(dict(panel=panel, seed=seed, query=i, stage=stage,
                             reference=_reference_id(data.domain, example),
                             raw_decoded=int(raw_decoded[i]), accepted_count=int(accepted_count[i]),
                             draws=1 if stage == "initial" else draws, **metrics))
    elapsed = time.perf_counter() - start
    if verbose:
        print(f"{data.domain} {panel} seed {seed}: {len(q)} requests × {draws} draws in {elapsed:.1f} s", flush=True)
    return {"rows": rows, "elapsed": elapsed, "draws": draws, "panel": panel, "seed": seed,
            "workers": workers,
            "references": [graph_json(_reference_graph(data.domain, e)) for e in examples]}


def _teacher_diagnostics(model, data, result):
    """Evaluate realized teacher examples independently, only after selection."""
    rows = []
    for j, example in enumerate(result.examples):
        q = np.asarray(example.condition, np.float32)
        row = {"example": j, "round": example.round,
               "initial_feedback": example.initial_score,
               "final_feedback": example.final_score,
               "initial_acceptance_error": example.initial_error,
               "final_acceptance_error": example.final_error, "accepted": example.accepted,
               "query": example.query, "initial_feasible": getattr(example, "initial_feasible", None),
               "final_feasible": getattr(example, "final_feasible", None),
               "teacher_attempts": example.teacher_attempts,
               "teacher_graph_evaluations": example.teacher_graph_evaluations}
        for stage, c in (("initial", example.initial), ("final", example.final)):
            metrics = _candidate_metrics(model, data.domain, q, c, training_identities=data.training_identities)
            if data.domain == "molecular":
                metrics["exact"] = bool(metrics["valid"] and metrics["smiles"] == data.teacher_ids[example.query])
            # Keep actual graph examples for notebook visualization; full teacher
            # matrices and model artifacts remain local.
            if j >= 48:
                metrics.pop("graph", None)
            row.update({f"{stage}_{k}": v for k, v in metrics.items()})
        rows.append(row)
    return rows


def table_from_result(evaluations):
    return pd.DataFrame([dict(model=arm, **row)
                         for arm, values in evaluations.items()
                         for e in values for row in e["rows"]])


def summarize(evaluations, domain):
    """Keep failures in all-request correctness/cosine denominators."""
    frame = table_from_result(evaluations)
    rows = []
    for (arm, panel, stage), g in frame.groupby(["model", "panel", "stage"], sort=False):
        row = dict(model=arm, panel=panel, stage=stage, requests=len(g),
                   decoded=int(g.decoded.sum()), accepted=int(g.accepted.sum()),
                   feedback=g.feedback.mean(), exact=int(g.exact.fillna(False).sum()))
        if domain == "molecular":
            row.update(valid=int(g.valid.fillna(False).sum()),
                       mean_cosine=g.cosine.fillna(0).mean(),
                       mean_relative_l2_valid=g.relative_l2.mean(),
                       training_novel=int(g.training_novel.fillna(False).sum()))
            if stage == "final" and "ungated_valid" in g and g.ungated_valid.notna().all():
                row.update(ungated_valid=int(g.ungated_valid.sum()),
                           ungated_mean_cosine=g.ungated_cosine.fillna(0).mean(),
                           ungated_relative_l2_valid=g.ungated_relative_l2.mean())
        else:
            row["mean_structural_error"] = g.structural_error.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison(evaluations, domain, *, panel="test", reference_arm="baseline",
                      score_arm="reflective", seed=914, bootstrap=2000):
    """Query-cluster paired bootstrap; repeated draw seeds are not independent."""
    frame = table_from_result(evaluations)
    frame = frame[frame.panel == panel].copy()
    if domain == "molecular":
        frame["cosine_all"] = frame.cosine.fillna(0.)
        metrics = ("cosine_all", "relative_l2", "accepted", "exact")
        if "ungated_cosine" in frame:
            # Initial rows have no ungated portfolio. Fill only hard decode
            # failures for final rows of completed diagnostic evaluations;
            # historical evaluations lacking the diagnostic remain missing.
            has = frame.ungated_valid.notna()
            frame["ungated_cosine_all"] = np.where(has, frame.ungated_cosine.fillna(0.), np.nan)
            metrics += ("ungated_cosine_all", "ungated_relative_l2")
    else:
        metrics = ("structural_error", "accepted", "exact")
    out = []
    rng = np.random.default_rng(seed)
    for stage in ("initial", "final"):
        s = frame[frame.stage == stage]
        for metric in metrics:
            p = s.pivot(index=["query", "seed"], columns="model", values=metric)
            if not {reference_arm, score_arm}.issubset(p.columns):
                continue
            v = p[[reference_arm, score_arm]].dropna().astype(float)
            diff = (v[score_arm] - v[reference_arm]).groupby(level="query").mean().to_numpy()
            if not len(diff):
                continue
            stats = diff[rng.integers(0, len(diff), size=(bootstrap, len(diff)))].mean(1)
            out.append(dict(stage=stage, metric=metric, comparison=f"{score_arm} − {reference_arm}",
                            paired_queries=len(diff), mean_difference=float(diff.mean()),
                            ci_low=float(np.quantile(stats, .025)), ci_high=float(np.quantile(stats, .975))))
    return pd.DataFrame(out)


def _write_json(path, report):
    def safe(x):
        if isinstance(x, dict):
            return {str(k): safe(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [safe(v) for v in x]
        if isinstance(x, np.ndarray):
            return safe(x.tolist())
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(pending, "wt", encoding="utf8") as out:
            json.dump(safe(report), out, separators=(",", ":"), allow_nan=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def load_report(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def _validation_key(evaluation, domain):
    """Choose on independent realized graph quality, never test results."""
    rows = [r for r in evaluation["rows"] if r["stage"] == "final"]
    if domain == "molecular":
        return float(np.mean([r.get("cosine") or 0. for r in rows]))
    return -float(np.mean([r["structural_error"] for r in rows]))
