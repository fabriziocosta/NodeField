"""Bounded large sparse-graph stress tests, not a generative model benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np

from nodefield import connected_probability_initialization, reencode_adjacency


def encode(matrices):
    """Cheap deterministic local features for isolating search overhead."""
    a = matrices != 0
    degree = a.sum(-1)
    neighboring_degree = np.einsum("bij,bj->bi", a, degree, optimize=True)
    return np.stack([degree / 4., neighboring_degree / 16.], axis=-1)


def stress(seed, n, evaluations=128):
    rng = np.random.default_rng(seed)
    truth = nx.barabasi_albert_graph(n, 2, seed=seed)
    target = encode(nx.to_numpy_array(truth, dtype=np.int8, weight=None)[None])[0]
    probs = rng.uniform(.05, .95, size=(n, n))
    t = time.perf_counter()
    initial = connected_probability_initialization(probs, truth.number_of_edges())
    initializer_seconds = time.perf_counter() - t
    t = time.perf_counter()
    report = reencode_adjacency(initial, target, encode, max_evaluations=evaluations,
                               max_iterations=10, batch_size=16,
                               neighbors_per_state=32, beam_width=2,
                               allow_node_reassignment=False, seed=seed)
    elapsed = time.perf_counter() - t
    g = nx.from_numpy_array(report.adjacency)
    assert nx.is_connected(g) and len(g) == n and g.number_of_edges() == truth.number_of_edges()
    assert report.evaluated <= evaluations and report.final_loss <= report.initial_loss
    assert np.isclose(report.final_loss, ((encode(report.adjacency[None])[0] - target) ** 2).mean())
    return dict(seed=seed, nodes=n, edges=truth.number_of_edges(),
                initializer_seconds=initializer_seconds, total_seconds=elapsed,
                initial_loss=report.initial_loss, final_loss=report.final_loss,
                removal_fraction=1-report.final_loss/report.initial_loss if report.initial_loss else 0.,
                evaluated=report.evaluated, proposed=report.stats.proposed,
                encoder_seconds=report.stats.objective_seconds,
                proposal_seconds=report.stats.proposal_seconds,
                stop_reason=report.stats.stop_reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[128, 256, 512])
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 29])
    p.add_argument("--evaluations", type=int, default=128)
    a = p.parse_args()
    results = []
    for n in a.sizes:
        for seed in a.seeds:
            row = stress(seed, n, a.evaluations)
            print(row, flush=True)
            results.append(row)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
