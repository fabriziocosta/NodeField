# Re-encoding with the actual NSPPK representation

This experiment complements the [graph-family](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/shared/05_reencoding_graphs.ipynb)
and [molecular](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/08_molecular_reencoding.ipynb)
benchmarks. It uses NodeField's maintained fitted graph-generator facade
and actual [NSPPK 3.7.1](https://github.com/fabriziocosta/NSPPK/tree/d4cd995628a799a6106e416963e28801a8cd67e0)
node features, rather than an invented degree/triangle feature vector.

## Protocol

- **Population:** the NetworkX Graph Atlas, all 339 connected, non-isomorphic
  seven-vertex graphs containing 7–10 edges. All vertices/edges have the
  same category. No target graph IDs are included in the condition.
- **Fitting:** three independent seeds (31, 43, 59); each stratified by
  edge count and triangle count, holding out approximately 25% of graph
  identities before fitting. NodeNSPPK radius=1, distance=2, connector=0,
  nbits=10; training-only SVD to 32 dimensions, followed by fitted
  NodeField numerical scaling. Graph condition is triangle count plus
  the normal hard node/edge count fields. Score-field training uses 16
  epochs; conditional mixture 1,000 steps; separate topology head 500
  steps. The initial ILP uses categorical degree likelihood and exact
  edge count.
- **Generated samples:** 20 per seed, four at each requested triangle count
  0–4 and fixed seven nodes/nine edges. The five reconstruction arms use
  the same frozen node draws and starting graph. The initializer only
  sees generated embeddings and requested properties, not a target
  atlas shape.
- **Known-graph diagnostic:** 10 randomly held-out identities per seed;
  reconstruct their known, fixed node embeddings and a second copy
  with independent Gaussian jitter of standard deviation .025 in the
  scaled space. This is inverse-problem evaluation, not freely generated
  graph prediction.
- **Methods:** initial learned/ILP decoder; previous re-encoder;
  new modular feature-only search; the same with a cold per-graph
  exact-isomorphism encoder cache; condition-aware search at weight 8;
  the same with caching. All search arms have 128 candidate evaluations,
  20 iterations, beam 2, and no edge/degree prior term in the reconstruction
  objective. The node groups are homogeneous, allowing assignment.
- **Oracle:** only after fitting and drawing proposals, compute the best
  embedding (or embedding+condition) loss among every graph in the
  complete atlas with the requested edge count, using optimal bipartite
  assignment of node features. The catalogue is used for evaluation,
  not retrieval during optimization. Exact graph identity is checked by
  isomorphism; low feature error alone is insufficient.
- **Metrics:** retained connected/count validity, graph identity for the
  known-graph diagnostics, exact triangle conditioning and mean absolute
  error, novelty relative to the training shapes, scaled node MSE, gap
  to the exhaustive objective minimum, and candidate/physical encoding
  counts and wall time. Timings are CPU observations and dependent on
  encoder, graph size, contention and budget.

The [notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/shared/06_reencoding_nsppk.ipynb) displays
the archived rows and figures by default, and provides the reproducible
rerun commands. Raw results and plots are under
[experiments/nsppk_reencoding](nsppk_reencoding).

## Measured graph reconstruction and conditional generation

Across 3 independent model seeds the final run produced 60 generated graph requests, 30 held-out clean requests, and 30 noisy requests. All requested graphs were valid under exact node count, edge count, and connectivity constraints. Cache-on and cache-off modular searches agree in node MSE and triangle count; caching is an engineering optimization, not a different reconstruction objective.

The key result: exact triangle conditioning goes from 31.7% at initialization, to 30.0% with feature-only refinement, to **100.0%** with explicit conditioning. The embedding objective and graph condition are not equivalent. On known held-out clean graphs, exact identity goes from 93.3% to 100.0%; on noisy embeddings it goes from 86.7% to 100.0%. An explicitly weighted condition may sacrifice embedding agreement to obtain the requested structure.

| Task | Method | Draws | Valid | Exact triangle count | Triangle MAE | Exact topology | Node MSE | Mean oracle gap | Mean evaluated | Mean physical encodes | Mean refine s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generated | initial | 60 | 100.0% | 31.7% | 0.8833 | — | 0.0206 | 0.0085 | 0.0 | 0.0 | 0.000 |
| generated | legacy | 60 | 100.0% | 30.0% | 0.9000 | — | 0.0124 | 0.0002 | 128.0 | 128.0 | 0.820 |
| generated | optimized | 60 | 100.0% | 30.0% | 0.8833 | — | 0.0122 | 0.0001 | 128.0 | 128.0 | 0.879 |
| generated | cached | 60 | 100.0% | 30.0% | 0.8833 | — | 0.0122 | 0.0001 | 128.0 | 44.6 | 0.507 |
| generated | steered | 60 | 100.0% | 100.0% | 0.0000 | — | 0.0158 | 0.0004 | 128.0 | 128.0 | 0.786 |
| generated | steered_cached | 60 | 100.0% | 100.0% | 0.0000 | — | 0.0158 | 0.0004 | 128.0 | 41.7 | 0.540 |
| heldout_clean | initial | 30 | 100.0% | 93.3% | 0.1000 | 93.3% | 0.0011 | 0.0011 | 0.0 | 0.0 | 0.000 |
| heldout_clean | legacy | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0000 | 0.0000 | 127.9 | 127.9 | 0.692 |
| heldout_clean | optimized | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0000 | 0.0000 | 5.3 | 5.3 | 0.036 |
| heldout_clean | cached | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0000 | 0.0000 | 5.3 | 2.5 | 0.046 |
| heldout_clean | steered | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0000 | 0.0000 | 5.3 | 5.3 | 0.037 |
| heldout_clean | steered_cached | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0000 | 0.0000 | 5.3 | 2.5 | 0.031 |
| heldout_noisy | initial | 30 | 100.0% | 90.0% | 0.1333 | 86.7% | 0.0027 | 0.0020 | 0.0 | 0.0 | 0.000 |
| heldout_noisy | legacy | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0006 | -0.0000 | 128.0 | 128.0 | 0.746 |
| heldout_noisy | optimized | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0006 | -0.0000 | 128.0 | 128.0 | 0.895 |
| heldout_noisy | cached | 30 | 100.0% | 100.0% | 0.0000 | 100.0% | 0.0006 | -0.0000 | 128.0 | 38.5 | 0.319 |
| heldout_noisy | steered | 30 | 100.0% | 100.0% | 0.0000 | 96.7% | 0.0012 | 0.0006 | 128.0 | 128.0 | 1.104 |
| heldout_noisy | steered_cached | 30 | 100.0% | 100.0% | 0.0000 | 96.7% | 0.0012 | 0.0006 | 128.0 | 36.0 | 0.603 |

The generated graphs do not have a paired ground-truth identity; the exact-topology column is blank. Novelty (relative to the training atlas identities) is recorded in the raw rows. It is not enough to match the requested triangle count: the model may still overproduce a few specific shapes. The full catalogue is used only to score objective regret and exact topology, not as a lookup during decoding. Actual physical encoder calls are measured separately from evaluated matrices.

![Triangle requests and outcomes](nsppk_reencoding/conditioning.svg)

![Training shapes and paired generated outputs](nsppk_reencoding/examples.svg)

![Known graph inversions](nsppk_reencoding/reconstruction.svg)

![Search time / physical encoding costs](nsppk_reencoding/search_cost.svg)

## Cache microbenchmark: exact reuse, not approximate graph hashing

For each of three seeds and each graph size 7, 12, and 24, we compared
120 requests comprising 12 distinct graph shapes with ten randomized
vertex permutations each, against a control with 120 genuinely distinct
shapes. The actual NSPPK encoder and fitted SVD were identical for the
plain and cache trials. Each timing used a cold cache and three alternating
order trials; median CPU times are less sensitive to overlapping jobs than
single wall-time measurements.

| Vertices | Underlying encodes on 120 repeated requests | Median CPU speedup across seeds | Underlying encodes on 120 unique requests |
|---:|---:|---:|---:|
| 7 | 12 | 3.83x | 120 |
| 12 | 12 | 2.45x | 120 |
| 24 | 12 | 2.39x | 120 |

The maximum absolute error between cached and direct features was **0.0**
over every tested request. The cache's physical encoding count declined
90% in repeated-shape conditions; the CPU improvement is smaller because
exact isomorphism and remapping themselves take time. The no-reuse
control saved no encodes; its timing variations do not establish a general
speedup. This is why caching is deliberately opt-in.

![Encoder cache microbenchmark](nsppk_reencoding/cache_benchmark.svg)

## Additional large-graph engineering stress

The small NSPPK atlas is not a scaling benchmark. In a separate stress
test we initialized connected sparse preferential-attachment graphs with
random edge probabilities and matched the fixed degree/neighbour-degree
vectors of independently specified graphs. This deliberately cheap
encoder isolates search overhead; it is **not** an actual NSPPK or
generative-model run. There are three independent seeds per size, an
exact hard count, fixed node slots, batch size 16 and budget 128.

| Vertices | Edges | Median initialization time | Median search time | Mean initial MSE removed |
|---:|---:|---:|---:|---:|
| 128 | 252 | 0.008 s | 0.22 s | 6.45% |
| 256 | 508 | 0.007 s | 0.46 s | 2.79% |
| 512 | 1,020 | 0.055 s | 2.97 s | 1.61% |

All nine returned graphs preserved connectivity and edge count, respected
the evaluation budget, and had independently re-encoded reported losses.
This establishes bounded operation beyond the previous hard size limit of
64, not high-fidelity generation at 512 vertices. A tiny budget and random
initializer permit only a few useful edits relative to a large graph.

The implementation uses compact numeric nonedge arrays and packed bitset
reachability above 96 vertices. A paired internal engineering check
against the earlier dense-BFS/Python-nonedge implementation on the same
nine stress inputs returned identical adjacencies, objective values and
candidate/rejection counts. Median CPU speed ratios were 1.75x, 3.41x and
1.82x at 128, 256 and 512 vertices respectively; individual timings varied.
These are optimization checks within the new algorithm, **not** a
comparison against the old released 64-node re-encoder.

Reproduce the final stress run:

```bash
python -m nodefield.experiments.shared.reencoding_large_stress \
  --output artifact/reencoding_large_stress.json
```

The [raw stress measurements](nsppk_reencoding/large_stress.json)
and [internal parity check](nsppk_reencoding/large_optimization_parity.json)
are archived separately from the actual NSPPK experiment.


### Test coverage

The final focused test run covers the generic solver, typed NetworkX adapter, constraint and cache parity, exact probability initializer, synthetic and molecular experiment helpers and actual NSPPK benchmark: **61 passed**. The broader dependency-limited suite reported 406 passes, one skip and 13 failures. The same 13 named failures were independently reproduced on the unchanged parent checkout. Five suites requiring unavailable optional ecosystem dependencies were excluded from this broader rerun. These figures do not constitute a clean full-suite pass.
