"""Matched comparison of two rooted feature kernels versus one additive kernel."""
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import argparse
import json

import numpy as np
import torch

from nodefield.domains.molecular.study import MolecularStudy, molecular_corpus
from nodefield.experiments.runner import (
    ExperimentConfig, prepare_experiment, prepare_validation_batches, evaluate_candidates,
)
from nodefield.pipeline import TrainingSettings, GenerationSettings


def compare(csv, output, *, train_count=2048, heldout_count=64, validation_count=128,
            head_steps=500, node_steps=1500, workers=4, device="mps", seed=914, arms=None):
    torch.set_num_threads(2)
    corpus = molecular_corpus(csv, train_count=train_count, heldout_count=heldout_count,
                              validation_count=validation_count, min_size=10, max_size=20,
                              seed=seed, streaming=False)
    queries = list(corpus.heldout())
    config = ExperimentConfig("root_representation_comparison", capacity=20, embedding_dim=32,
                               width=64, layers=2, batch_size=32,
                               representation_examples=train_count, cache_encoded=True,
                               context_mode="sum", device=device, seed=seed,
                               training=TrainingSettings(head_steps=head_steps, node_steps=node_steps,
                                                         validation_interval=100, seed=seed),
                               generation=GenerationSettings(draws=4, latent_noise=.015, seed=seed))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = dict(config=asdict(config), dataset=corpus.provenance,
                   queries=[c.smiles for c in queries], inference_device="cpu", arms={})
    variants = {
        "dual_32_32": {"local_from_root": False},
        "root_64": {"root_only": True},
        "shared_32_32": {"local_from_root": True},
        "root_node_64": {"root_only": True, "root_graph_weight": 0.},
        "root_joint_64": {"root_only": True, "root_graph_weight": .5},
        "root_task_64": {"root_only": True, "root_graph_weight": .5, "root_projection_steps": 500},
    }
    for name in (arms or variants):
        print(name, flush=True)
        study = MolecularStudy(workers=workers, **variants[name])
        t = perf_counter()
        model, batches = prepare_experiment(study, corpus, config)
        validation = prepare_validation_batches(study, corpus, config)
        prep = perf_counter() - t
        t = perf_counter()
        history = model.fit(batches, validation_batches=validation, verbose=1)
        train_s = perf_counter() - t
        # MPS attention dropout is unsupported in no-grad inference; run both
        # trained models on CPU with precisely the same stochastic draw policy.
        model.backbone.cpu()
        model.head.cpu()
        model.context.cpu()
        model.device = torch.device("cpu")
        model.save(output / f"{name}.pkl")
        q = study.conditions(queries)
        t = perf_counter()
        candidates = model.generate(q, seed=seed)
        evaluation = evaluate_candidates(study, q, candidates, perf_counter()-t)
        rows = evaluation["rows"]
        # Invalid or undecoded requests stay visible in the denominator.
        valid = [r for r in rows if r["valid"]]
        result = dict(preparation_seconds=prep, training_seconds=train_s,
                      node_dim=study.node_dim, local_dim=study.local_dim,
                      raw_identity_error=study.raw.identity_error,
                      projected_identity_error=study.raw.projected_identity_error,
                      valid=len(valid), requests=len(rows),
                      cosine=float(np.mean([r["cosine"] for r in valid])) if valid else None,
                      relative_l2=float(np.mean([r["relative_l2"] for r in valid])) if valid else None,
                      exact=sum(r["smiles"] == c.smiles for r,c in zip(rows,queries)),
                      history=history, evaluation=evaluation)
        results["arms"][name]=result
        (output/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        print({k:v for k,v in result.items() if k not in ("history","evaluation")}, flush=True)
        del model, batches, validation, study, candidates
        if device == "mps":
            torch.mps.empty_cache()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=2048)
    parser.add_argument("--heldout-count", type=int, default=64)
    parser.add_argument("--validation-count", type=int, default=128)
    parser.add_argument("--head-steps", type=int, default=500)
    parser.add_argument("--node-steps", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=914)
    parser.add_argument("--arms", nargs="+", choices=["dual_32_32", "root_64", "shared_32_32", "root_node_64", "root_joint_64", "root_task_64"])
    compare(**vars(parser.parse_args()))
