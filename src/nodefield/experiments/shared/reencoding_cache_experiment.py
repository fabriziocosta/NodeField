"""Cold, paired NSPPK encoder-cache benchmarks, including a no-reuse control."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from nodefield.reconstruction.reencoding_cache import IsomorphicEncoderCache
from nodefield.experiments.shared.reencoding_nsppk_experiment import graph_atlas


def random_connected_graph(n, rng):
    # Random labelled tree plus n//2 distinct non-tree edges.
    g = nx.from_prufer_sequence(rng.integers(0, n, n - 2))
    missing = list(nx.non_edges(g))
    for i in rng.choice(len(missing), size=n // 2, replace=False):
        g.add_edge(*missing[int(i)])
    nx.set_node_attributes(g, "n", "label")
    nx.set_edge_attributes(g, "e", "label")
    return g


def to_graph(a):
    g = nx.from_numpy_array(a)
    nx.set_node_attributes(g, "n", "label")
    nx.set_edge_attributes(g, "e", "label")
    return g


def benchmark(seed=31, n=7, n_shapes=12, repetitions=10, timing_repeats=3):
    """Compare exact matching cache and direct kernel calls on identical inputs."""
    from nsppk import NodeNSPPK
    rng = np.random.default_rng(seed)
    total = n_shapes * repetitions
    if n == 7:
        pool = list(graph_atlas().values())
        ids = rng.permutation(len(pool))
        train = [pool[i] for i in ids[:24]]
        unique = [pool[i] for i in ids[24:24 + total]]
        if len(unique) != total:
            raise ValueError("Requested more unique seven-node shapes than available.")
    else:
        train = [random_connected_graph(n, rng) for _ in range(24)]
        unique = [random_connected_graph(n, rng)]
        # Enforce actual distinct topology rather than assuming random labels
        # guarantee a different graph. Exact isomorphism is only among hash peers.
        groups = {nx.weisfeiler_lehman_graph_hash(unique[0], node_attr="label", edge_attr="label"): [unique[0]]}
        while len(unique) < total:
            g = random_connected_graph(n, rng)
            h = nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="label")
            if any(nx.is_isomorphic(g, old) for old in groups.get(h, [])):
                continue
            groups.setdefault(h, []).append(g)
            unique.append(g)
    vectorizer = NodeNSPPK(radius=1, distance=2, connector=0, nbits=10,
                          dense=False, parallel=False).fit(train)
    svd = TruncatedSVD(32, random_state=seed).fit(sparse.vstack(vectorizer.transform(train)))

    def encode(matrices):
        return np.stack([svd.transform(x) for x in vectorizer.transform([to_graph(a) for a in matrices])])

    repeated = []
    for graph in unique[:n_shapes]:
        a = nx.to_numpy_array(graph, dtype=int, weight=None)
        for _ in range(repetitions):
            p = rng.permutation(n)
            repeated.append(a[np.ix_(p, p)])
    rng.shuffle(repeated)
    unique = [nx.to_numpy_array(g, dtype=int, weight=None) for g in unique]
    rng.shuffle(unique)
    rows = []
    for scenario, matrices in (("repeated", repeated), ("unique", unique)):
        b = np.stack(matrices)
        # Warm imports/BLAS/vectorizer on a small input, but construct a
        # fresh cold cache for every measured trial. Alternate run order.
        encode(b[:2])
        timed = {"plain": [], "cached": []}
        cpu = {"plain": [], "cached": []}
        difference = 0.
        for trial in range(timing_repeats):
            cache = IsomorphicEncoderCache(encode, max_entries=128)
            outputs = {}
            order = ("plain", "cached") if (seed + trial) % 2 else ("cached", "plain")
            for method in order:
                fn = encode if method == "plain" else cache
                c0, t0 = time.process_time(), time.perf_counter()
                outputs[method] = fn(b)
                timed[method].append(time.perf_counter() - t0)
                cpu[method].append(time.process_time() - c0)
            difference = max(difference, float(np.abs(outputs["plain"] - outputs["cached"]).max()))
            if not np.allclose(outputs["plain"], outputs["cached"], rtol=1e-10, atol=1e-12):
                raise AssertionError("Equivariant cache does not reproduce the actual NSPPK encoding.")
            info = asdict(cache.cache_info())
        plain_wall, cached_wall = np.median(timed["plain"]), np.median(timed["cached"])
        plain_cpu, cached_cpu = np.median(cpu["plain"]), np.median(cpu["cached"])
        rows.append(dict(
            seed=seed, nodes=n, scenario=scenario, n_shapes=n_shapes if scenario == "repeated" else total,
            plain_seconds=float(plain_wall), cached_seconds=float(cached_wall),
            speedup=float(plain_wall/cached_wall),
            plain_cpu_seconds=float(plain_cpu), cached_cpu_seconds=float(cached_cpu),
            cpu_speedup=float(plain_cpu/cached_cpu),
            timing_repeats=timing_repeats, wall_trials=timed, cpu_trials=cpu,
            max_absolute_difference=difference, **info,
        ))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 42, 59])
    p.add_argument("--sizes", nargs="+", type=int, default=[7, 12, 24])
    p.add_argument("--shapes", type=int, default=12)
    p.add_argument("--repetitions", type=int, default=10)
    p.add_argument("--timing-repeats", type=int, default=3)
    a = p.parse_args()
    results = []
    for n in a.sizes:
        for seed in a.seeds:
            rows = benchmark(seed, n, a.shapes, a.repetitions, a.timing_repeats)
            print(rows, flush=True)
            results.extend(rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
