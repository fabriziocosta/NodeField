# Exact NSPPK extraction scaling with molecular size

## Method

Use the fixed, 16k-trained NSPPK projection and node standardizer, so the only changed quantity is the implementation of feature extraction. Benchmarks on the Mac in `py312`, CPU, native BLAS threadpool limited to 1, using the deterministic scaffold-disjoint size-stratified ZINC cohort from `src/conditional_node_field_graph_generator/experiments/molecular_size_cohort.py`. Held-out timings are paired on 96 actual molecules (12 in each of 8 size bins, 6–38 heavy atoms), two repeated timings collapsed per molecule before bin aggregation. Training-style feature preparation is paired on 512 distinct training molecules (64 per bin), separate from the held-out molecules. Reference and optimized calls are randomly interleaved on the same molecule; both include construction of the typed NetworkX graph. The stream benchmark resets memoization at the beginning of a pass over a randomized molecule order; cold resets it before every molecule. There is no cache of entire molecules and no training/reconstruction quality extrapolation to larger sizes.

- **Graph-only:** original `NSPPK.transform` vs exact fast raw graph descriptor.
- **Graph and nodes:** original separate graph and fitted-node transforms vs a shared exact local/root extraction yielding both the raw graph descriptor and standardized 96-dimensional node embeddings. This measures the work repeatedly done for candidate graph re-embedding during generation.
- **Data preparation:** original separate local/root feature calculation, projected node rows and graph root-sum vs shared extraction, preserving even the raw local/root matrices. This measures the feature preparation portion of training, not a neural training step.

## What changed

The reference encoder constructs source provenance node sets, induced edge sets and shortest-path unions for each radius pair even when no feature archive is requested. For this fixed discrete unweighted molecular root descriptor, those sets are not part of the count output. Compute one bounded BFS per root, track equal-length predecessor unions using integer bitsets, prepare neighborhood and edge hashes once, and compute the connector signature once per pair. Preserve the identical feature mask, bin collisions, node/degree counts, shortest-path semantics and feature order. The local and root views share preparation, and the raw graph descriptor is exactly the sum of all root rows. Raw graph-only mode avoids creating the node-by-feature sparse matrix. Deterministic bounded caches memoize hash values, not learned features or whole held-out graphs; nonstandard kernel settings fall back to the original estimator.

The installed historical `NodeNSPPK` local-wrapper ABI shifts the positional argument into `sigma=1`. This is an existing part of the trained representation, not something to silently fix during an efficiency study. A one-time schema probe distinguishes actual Gaussian-weighted from unweighted local behavior. The optimized path preserves the actual local weighted sums bit-for-bit, including the floating-point accumulation order.

## Results: mean ms per graph, paired reference → optimized (stream memoization)

| Heavy atoms | Mean atoms (heldout) | Graph only (heldout) | Graph + projected nodes (heldout) | Training feature preparation (training) |
|---|---:|---:|---:|---:|
| 6-12 | 10.7 | 10.69 → 2.86 (3.74×) | 24.88 → 4.06 (6.13×) | 13.76 → 3.91 (3.52×) |
| 13-16 | 15.1 | 17.75 → 4.19 (4.24×) | 40.98 → 5.75 (7.13×) | 19.37 → 5.03 (3.85×) |
| 17-20 | 19.2 | 22.90 → 5.16 (4.44×) | 52.22 → 7.12 (7.34×) | 25.41 → 6.31 (4.03×) |
| 21-24 | 22.6 | 31.86 → 6.15 (5.18×) | 64.20 → 8.36 (7.68×) | 31.28 → 7.47 (4.19×) |
| 25-28 | 26.4 | 34.13 → 7.02 (4.86×) | 76.05 → 9.26 (8.22×) | 40.85 → 8.73 (4.68×) |
| 29-32 | 30.1 | 41.41 → 8.20 (5.05×) | 91.90 → 10.76 (8.54×) | 46.33 → 10.28 (4.51×) |
| 33-36 | 33.7 | 46.09 → 8.79 (5.24×) | 104.57 → 11.82 (8.85×) | 56.57 → 11.52 (4.91×) |
| 37-38 | 37.0 | 54.76 → 10.14 (5.40×) | 128.86 → 12.80 (10.07×) | 61.01 → 12.26 (4.98×) |

Over all 96 held-out conditions, graph-only speedup is **4.94×**, and graph + nodes **8.35×**, using per-molecule median latency aggregated across the repeated timings. With cold hash caches, the respective speedups are **4.70×** and **8.58×**. Over the 512 actual training molecules, feature-preparation speedup is **4.50×** (18.85 s → 4.19 s total). These are single-thread paired component measurements; machine-wide throughput under other simultaneous tasks will differ.

The measured log-log slopes (fit to eight size-bin mean atom counts and mean latencies) are:

| Component | Reference slope | Optimized slope |
|---|---:|---:|
| Graph only (heldout stream) | 1.28 | 0.99 |
| Graph + projected nodes (heldout stream) | 1.26 | 0.92 |
| Training feature preparation (training stream) | 1.28 | 0.99 |

Thus feature extraction is now approximately linear in heavy-atom count across this observed range. This agrees with the use of fixed radii/distances and bounded-valence molecular graphs: the number of local pairs visited per root is bounded by the maximum degree and fixed cutoff, although the constant can grow with local branching. It does **not** prove that all NodeField generation is linear: graph topology assignment, feasibility tests, global attention and search have their own complexity. It is a local measurement on 6–38-heavy-atom ZINC molecules, not an asymptotic fit on all graphs.

## Exactness and reproducibility

All 1,280 paired calls returned exactly equal feature arrays (maximum absolute difference **0**, including the actual saved projected node rows), on old fitted 16k evaluation-model pickle. Unit checks cover cycles, branches, multiple equally short paths, nonconsecutive/relabelled nodes, disconnected/tiny graphs, fallback kernels, and fitted projection equivalence. Eight initial focused tests pass. The original `NSPPK.transform` is retained, and `CombinedRootNodeKernel.reference_transform` / `StructuralRootKernel.reference_transform` expose the explicit previous pipeline so future benchmarks cannot accidentally compare two optimized paths.

```sh
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_feature_scaling \
  --cohort .artifacts/molecular_size_scaling/cohort.json.gz \
  --repeats 2 --train-per-bin 64
python -m pytest -q tests/test_molecular_fast_nsppk.py tests/test_molecular_additive_nsppk.py
```

Machine-readable outputs are in `.artifacts/molecular_size_scaling/features/`: `feature_timings.csv`, `feature_summary.csv`, `feature_total.csv`, `feature_size_exponents.csv`, and `feature_metadata.json` (including cache statistics and exactness checks). The notebook reads these results rather than recomputing feature timing on open.

## Supplemental stress beyond 38 heavy atoms (actual larger molecules)

RDKit bundles the NCI first-5K SMILES collection. Filtering to the same neutral supported elements/valences and unique canonical molecular graphs yielded 55 molecules with 39–122 heavy atoms. These are **feature-extraction stress cases only**, not larger-molecule generation or training-quality results. Sample counts in the largest bins are deliberately explicit.

| NCI heavy atoms | Molecules | Mean atoms | Graph only, ms | Graph + nodes, ms |
|---|---:|---:|---:|---:|
| 39–48 | 43 | 42.6 | 89.04 → 10.03 (8.87×) | 186.67 → 15.60 (11.97×) |
| 49–64 | 9 | 51.8 | 111.88 → 14.37 (7.79×) | 236.82 → 18.20 (13.02×) |
| 65–95 | 2 | 78.0 | 157.17 → 21.92 (7.17×) | 342.30 → 25.45 (13.45×) |
| 96–128 | 1 | 122.0 | 284.22 → 26.90 (10.57×) | 582.85 → 31.10 (18.74×) |

Every tested raw graph descriptor and actual projected node array is exactly equal (max difference 0). Machine-readable `large_feature_timings.csv` and `large_feature_summary.csv` are alongside the ZINC files. The single 122-node case is a useful stress check, not a statistically representative benchmark of 122-node molecules.

## Incremental root updates after a known local graph edit (opt-in, not default)

A root feature depends on a bounded ball: target distance ≤4 plus radius-2 neighborhood code plus one edge of extended node context, hence radius 7. An edge edit cannot alter a root whose old and new dependency neighborhoods avoid the edited edge endpoints. A multi-source BFS from all changed endpoints in the **union** of the old and new graphs safely overestimates affected roots, including new shortest-path shortcuts. Recompute only affected root rows and replace their contributions in the additive graph sum and fitted node rows; if at least 80% of roots are affected, fall back to the full optimized encoder. This exploits only the actual candidate search's known starting graph and fixed atom inventory, never a hidden target structure.

Stress test: 43 actual ZINC/NCI anchor molecules, 16 chemistry-valid candidates each from the same `RewireMoves` implementation used in graph reconstruction (first eight edited from the original anchor, second eight edited from one of the first valid moves), two feature modes. The 1,376 paired candidate encodings are **all exactly equal**, compared to the already optimized full encoder, max absolute difference 0. Include initial anchor-encoding time in amortized latency. Typical search edits touch dispersed endpoints so the conservative affected ball spans 90–100% of small molecule roots. No meaningful additional gain at ZINC sizes; graph-only also gains little for larger structures. Keep this implementation opt-in because it is not a default speedup at the present 6–38 heavy-atom task.

| NCI heavy atoms | Anchors | Affected-root fraction | Graph-only additional amortized speedup | Graph + nodes additional amortized speedup |
|---|---:|---:|---:|---:|
| 39–48 | 4 | 0.81 | 0.99× | 1.24× |
| 49–64 | 4 | 0.88 | 1.00× | 1.04× |
| 65–95 | 2 | 0.63 | 1.06× | 1.15× |
| 96–128 | 1 | 0.59 | 1.06× | 1.28× |

This negative control matters: merely making an update theoretically local does not speed up a real molecular search unless the dependency region is a small fraction of the graph. For larger, elongated graphs or targeted spatially-local changes the incremental approach may become better; more distant moves, multiple edits and dense local neighborhoods reduce its benefit. At the current size, removing redundant provenance and sharing features are the dominant reliable improvements.

Reproduce both the larger-molecule and incremental stress checks with:

```sh
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_incremental_scaling
python -m pytest -q tests/test_molecular_fast_nsppk.py tests/test_molecular_incremental_nsppk.py tests/test_molecular_additive_nsppk.py
```

Eleven focused tests pass, including exact equality after adding a shortcut, deleting a bond, changing a bond type, unchanged anchor reuse, and nonstandard-kernel fallback. Additional machine-readable artifacts: `incremental_candidate_timings.csv`, `incremental_anchor_timings.csv`, `incremental_summary.csv`, `incremental_metadata.json`.

## Additional exact pair-tuple memoization and graph-count aggregation (opt-in ablation)

After the large provenance-removal gain, the optimized graph-only profile on the 122-heavy-atom NCI graph still spent substantial time looping through pairs, materializing individual hash codes and merging a `Counter` per root. Two further options address those costs while preserving every feature occurrence:

- `aggregate_graph=True`: count all graph-only feature occurrences in bounded chunks with `numpy.bincount`, then write the exact node and degree count coordinates. Avoid materializing or merging a root histogram when it is not requested.
- `pair_batch=True`: additionally memoize the full tuple of 18 masked feature IDs (3 × 3 radii × 2 connector modes) for each exact pair of rooted codes, distance and connector signature, using a bounded 8,192-entry LRU. Prehash each path component once per source, then accumulate the exact same tuple. For graph-only this includes the aggregate-count path. For node+graph this keeps the per-root histogram intact.

This is a second comparison against the **already optimized** encoder above, not again against the original slow reference. It uses independent ZINC (96) and NCI (55) real graphs under cold and stream cache conditions, plus 43 anchors with the same class of valid discrete molecular graph moves and a separate memory check. Each method has its own deterministic cache stream; cache cold resets memoization before each graph. Across 6,675 timed outcomes, all feature arrays and projected rows compare exactly (maximum absolute difference 0).

| Dataset and stream | Graph-only aggregate | Graph-only pair + aggregate | Graph + nodes pair cache |
|---|---:|---:|---:|
| ZINC independent, cold | 1.10× | 1.01× | 0.99× |
| ZINC independent, stream | 1.09× | 1.07× | 1.00× |
| ZINC repeated valid search edits | 1.13× | 1.18× | 1.06× |
| NCI independent, cold | 1.12× | 1.14× | 1.02× |
| NCI independent, stream | 1.14× | 1.26× | 1.08× |
| NCI repeated valid search edits | 1.20× | 1.40× | 1.11× |

At 122 heavy atoms specifically (one NCI anchor with 16 valid edits), graph-only pair + aggregate is 1.59× faster than the already optimized full encoder, and graph+nodes pair memoization is 1.19× faster. In a separate 17-request Python `tracemalloc` stress test, graph-only tracked peak was 6.37 MiB for the initial optimized encoder, 7.78 MiB for aggregate-only and 9.70 MiB for pair + aggregate; graph+node tracked peak was 8.57 → 10.78 MiB. The pair cache reached 3,730 entries of its 8,192 bound. These are Python-tracked allocations rather than native or GPU memory.

**Interpretation:** graph-only aggregate counts provide a consistent additional gain even for independent/cold graphs at the current size. The larger tuple cache is most useful in repeated local search, particularly large graphs; adding it to independent small-molecule node feature preparation gives no meaningful benefit. Keep the ablation options separate to avoid needlessly expanding cache memory and to maintain reproducible comparisons with the first optimization.

```sh
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_pair_batch_scaling
```

Artifacts `pair_batch_timings.csv`, `pair_batch_summary.csv`, `pair_batch_total.csv`, `pair_batch_memory.csv`, and `pair_batch_metadata.json` are in `.artifacts/molecular_size_scaling/features/`. Twelve focused feature tests pass, including the new optional modes.

### Final production default and preserved v1 comparisons

After the original paired end-to-end decoder/budget experiments completed, activate graph-only aggregate counting as the public default; `fast_graph_transform(..., aggregate_graph=False, pair_batch=False)` explicitly reproduces v1. Repeated graph-only search can opt into `pair_batch=True` for the measured v2 sequence gain; independent local/node feature preparation retains v1 because its tuple-cache gain was not compelling. The earlier tables and end-to-end timing studies remain labelled v1 and have not been retrospectively edited.

A direct independent-graph v2 rerun against original NSPPK on the same 96 held-out ZINC cases is in `features/v2/` and `features/v2_repeat3/`. The first two-pass run had an isolated 108-ms scheduling spike in one small optimized case, so repeat three passes and take the per-molecule median before size-bin aggregation. The three-pass v2 comparison gives 5.18× overall stream speedup and 5.33× cold speedup, with zero feature difference over 384 paired calls. Mean stream graph latency by size is 11.29 → 2.92 ms at 6–12 atoms and 57.73 → 10.08 ms at 37–38 atoms; optimized observed size slope 0.97 versus original 1.27. Because this was measured in a later process alongside other experiments, use the paired v2/v1 ablation rather than dividing latency across runs when attributing the additional improvement.

```sh
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_feature_scaling --graph-version v2 --graph-only \
  --repeats 3 --out .artifacts/molecular_size_scaling/features/v2_repeat3
```
