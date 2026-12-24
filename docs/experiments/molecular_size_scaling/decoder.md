# Molecular decoding and exact re-embedding: size scaling

## What was measured

All measurements used the Mac's existing `py312` environment, one numerical-library thread per worker and two independent CPU workers unless noted. Timings are wall time per request under the reported parallel workload, not hardware-independent complexity guarantees. They include the bounded search, but exclude model loading, training, reference-only evaluation/display, or the independent descriptor measurement after a search. The main controlled re-embedding benchmark deliberately disables early termination on exact target attainment to compare **64 actual candidate evaluations** per arm.

Separate the following because "larger molecules" can mean different experiments:

- **Actual learned generation:** saved proposal packets from the previous 30k best learned joint set model (12 requests with 11–20 heavy atoms) and from the expanded real ZINC training experiment (96 independent scaffold-held-out conditions, 12 per 6–38 bin). Each packet contains only generated nodes, inferred atom/bond inventory, learned typed-pair probabilities and the supplied NSPPK descriptor. There is no reference adjacency in decoding or refinement.
- **Oracle computation diagnostic:** 48 additional real ZINC molecules (6 per 6–38 bin). Their true training-fitted node coordinates and atom inventories are supplied to the same frozen typed head, isolating downstream computational scaling from generator extrapolation. This is **not** a vector-only generation-quality claim.
- **Much larger real molecular diagnostic:** seven molecules selected from the installed NCI first-5K dataset, at 40, 46, 50, 52, 66, 90 and 122 heavy atoms. These also use oracle node coordinates and atom inventory. The set generator has not been trained on molecules of these populations. Results diagnose typed initialization and search computational cost only.

## Exact optimizations

### V1: sparse typed constraints, shared NSPPK roots and direct feasibility

1. **MILP assembly.** The all-pair typed solver still sees every unordered pair and has exactly the same feasible graph set and soft cost. The pair-exclusivity block is vectorized into CSR; incidences are grouped once, not searched at every node; new connectivity/no-good inequalities are appended without rebuilding the static block. Impossible bond orders are fixed by atom valence (and hard degree, where supplied). These are implied bounds, not a score change. The default retains full graph search and verifies chemical validity and connectivity.
2. **Exact candidate encoding.** For the jointly projected additive NSPPK node and graph representation, build each typed graph once and derive both the node rows and raw graph descriptor from the same raw-root extraction. The fast graph-only path does not materialize unnecessary node rows. The old reference graph kernel and separate root/local transforms are retained for regression checks.
3. **Exact feasibility.** The fitted AbstractGraph forbidden-feature stack used to build a sparse node-by-feature matrix for every estimator and candidate, sum its node rows, then take a dot product with the learned forbidden-feature mask. For unit scalar molecular attributes, the same result is a sum over interpretation nodes: mapped base-node population times the forbidden status of the interpretation label. The bias and degree columns retain their original override semantics. A generic fallback retains arbitrary attributes/estimators.

### V2: specialized exact standard decomposition and cached graph-only pairs

Recognize the concrete five standard demo estimators, not merely their names. Enumerate radius-bounded valence/structural neighborhoods without constructing multiple copied AbstractGraph levels; use the same cycle basis; generate only overlapping cycle pairs and triangles for the distance-zero cycle-composition feature; the Kekulé molecular aromatic-label filter is empty by construction. Compute exactly the installed fast graph hash on induced node/edge signatures using bounded caches of immutable hash inputs. Preserve upstream hash-based deduplication, original labels or neutral labels as appropriate, and reserved feature columns. A runtime hash-schema guard and explicit operator/schema guards fall back to the generic direct or upstream implementation for unsupported graphs, attributes or estimators.

The graph-only beam search enables the feature-side exact aggregated raw descriptor and bounded pair-tuple cache (see the feature report). The node+raw path keeps the shared root/local extraction. V2 is now the maintained default for the known molecular schema following paired regression; V1 remains explicit via `feasibility_specialized=False, pair_batch=False, aggregate_graph=False`, and the original reference via `optimized=False` on `raw_search_result`.

**Exact component validation:** 282 actual valid decoded/re-embedded ZINC graphs and 55 real larger NCI graphs, 337 in total, each with all five fitted estimators (1,685 component counts, 496 nonzero). Every count matches the original sparse matrix method; maximum absolute difference is zero. Total component timing for these fixed graphs was 17.25 s reference, 4.84 s V1 generic direct, 0.225 s specialized V2; the final level uses warmed, bounded exact hash caches. This is a feasibility-only microbenchmark, not a 77x end-to-end claim.

| Fitted estimator | Original sparse seconds | V1 direct seconds | V2 specialized seconds |
|---|---:|---:|---:|
| Valence neighborhoods | 4.756 | .884 | .060 |
| Unlabeled structure neighborhoods | 7.317 | 1.966 | .115 |
| Cycles | 1.396 | .173 | .020 |
| Cycle compositions | 1.899 | .705 | .023 |
| Aromatic-label filter | 1.882 | 1.108 | .007 |

## Fixed-budget search: exact original versus V1

On 60 independent requests (48 oracle ZINC, 12 actual saved learned proposals), 2 objectives and 2 implementations, **all 240 search outcomes have identical initial objective encodings, identical final adjacencies and identical complete beam traces**. All used exactly 64 candidate evaluations. Every initial graph was obtained by the original all-pair MILP, then held fixed for both search arms. The optimized all-pair solver also returned the identical valid starting adjacency on 60/60 requests under the same 4 s solver budget; sparse candidate restriction is studied separately below.

Median wall time per request (seconds), oracle computation cohort:

| Heavy atom bin | Mean N | Raw-only reference | Raw-only V1 | Node+raw reference | Node+raw V1 |
|---|---:|---:|---:|---:|---:|
| 6–12 | 11.3 | 2.471 | .422 | 3.670 | .488 |
| 13–16 | 15.0 | 4.154 | .762 | 5.738 | .755 |
| 17–20 | 19.2 | 5.065 | 1.031 | 7.579 | 1.002 |
| 21–24 | 22.7 | 7.042 | 1.510 | 10.396 | 1.533 |
| 25–28 | 26.5 | 6.327 | 1.366 | 8.100 | 1.225 |
| 29–32 | 29.5 | 7.438 | 1.614 | 11.547 | 1.658 |
| 33–36 | 33.7 | 7.928 | 1.695 | 11.242 | 1.737 |
| 37–38 | 37.0 | 10.372 | 2.246 | 13.653 | 2.334 |

Median *paired speedup* (reference time divided by optimized time for each independent request, then median and 5,000-query percentile bootstrap 95% CI):

- 48 oracle requests: raw-only **4.78x** [4.59, 4.95], node+raw **6.82x** [6.61, 7.25].
- 12 saved actual learned 30k packets: raw-only **5.40x** [5.13, 5.66], node+raw **7.08x** [6.38, 7.53]. In the 17–20 bin, node+raw median 6.851 → 1.077 s, *identical* graph outcome.

The original cProfile identified feasibility and repeated NSPPK graph/node encodings as nearly all generation-refinement cost. Inference of a typed pair matrix or solving a well-conditioned small graph was a minor fraction. These are exact implementation improvements, not changes to the search budget, chemistry checks or quality objective.

## V2 paired replay on actual expanded learned requests

On another 32 actual expanded-model requests (4 per bin), both V1 and V2 used the identical saved learned starting adjacency and seed, **all 128 search outcomes had exactly equal traces and final adjacencies**. Per-request paired speedup of V2 over V1: raw-only **3.23x** [3.01, 3.43], node+raw **2.36x** [2.32, 2.64]. This comparison uses the V1 implementation as the reference, not the original slow implementation; do not multiply speedups from different cohorts as if directly paired.

| Heavy atom bin | Raw-only V1 (s) | Raw-only V2 (s) | Node+raw V1 (s) | Node+raw V2 (s) |
|---|---:|---:|---:|---:|
| 6–12 | .427 | .177 | .394 | .178 |
| 13–16 | .616 | .263 | .650 | .322 |
| 17–20 | .748 | .281 | .810 | .322 |
| 21–24 | 1.227 | .356 | 1.068 | .451 |
| 25–28 | 1.305 | .363 | 1.189 | .459 |
| 29–32 | 1.528 | .487 | 1.629 | .628 |
| 33–36 | 2.041 | .556 | 2.048 | .761 |
| 37–38 | 2.191 | .592 | 2.169 | .762 |

## Approximate typed initialization: tradeoff between speed and quality

The all-pair MILP is still a combinatorial solver with O(N²) candidate pairs and no polynomial runtime guarantee. Here 'all-pair' means no candidate-pair screening; its 2.5% MIP tolerance and time budget mean it is not a certificate of global optimum. Exactness refers to the hard count/chemistry constraints and the separately validated feature implementation. All-pair feature scores, dense probability matrix and adjacency also remain O(N²). The following opt-in methods address the expensive discrete solve independently from transformer and encoder improvements.

- **Screened top-8:** keep the union of each node's eight highest inferred allowed bond scores and a maximum-score spanning tree, reducing the MILP candidate variables to O(Nk) after full pair scoring. The restricted candidate graph is connected, but the chosen solution still obeys exact connectivity, chemistry and N/E. Screening is approximate and does not guarantee the original global optimum. If no valid incumbent exists, reserve roughly 35% of the shared solver time for a full-pair fallback.
- **Constructive:** build a connected valence-feasible single-bond spanning tree with component-capacity protection; add required cycles; greedily upgrade bond orders under remaining valence capacities and the same soft edge/degree/bond-count scores. Six deterministic seeded restarts. Every accepted graph has exact inferred N/E and passes chemistry. It is an approximate initializer, never an equivalence claim.

All **96** expanded-model learned requests, with the same generated node rows and inferred inventory and 64 V1 exact node+raw search evaluations, independently initialized by each method:

| Initializer | Valid exact N/E / 96 | All-request cosine (invalid=0) | Paired-valid relative raw L2 vs all pairs | Median paired init speedup | Median paired total speedup |
|---|---:|---:|---:|---:|---:|
| All-pair MILP | 94 | .869 | .4562 | 1x | 1x |
| Screened top-8 | 95 | .877 | .4574 | 1.62x [1.46, 1.82] | 1.04x [1.03, 1.07] |
| Constructive | 96 | .872 | .5053 | 43.05x [36.85, 57.02] | 1.09x [1.06, 1.11] |

Paired-valid L2 delta screened +.0012, 95% CI [−.0011, +.0036]: no clear degradation in this sample. Constructive +.0491 [.0258, .0774]: worse reconstruction despite the two recovered valid requests. The strongest quality tradeoff occurs in the smallest bin (cosine .811 constructive vs .887 full). Use the constructive method as a fallback or very-large-graph stress proposal, not a replacement for valid higher-quality exact decoding. A separate diagnostic replay recorded full-pair fallback in **1/96** screened requests (the failing 37-heavy-atom request), and constructive generated valid graphs for all96 without needing a backup.

For the largest learned ZINC bin (37 heavy atoms, 12 requests), all-pair median initialization was .9745 s, screened .2038 s and constructive .0041 s. Median end-to-end initializer+64-eval refinement (V1) 3.33 / 2.55 / 2.72 s; paired screened init speedup 3.72x [3.50, 5.21] and total 1.30x [1.14, 1.47]. Both MILP variants valid 11/12, constructive 12/12. Screening retained ~198 of 666 pairs (median) at N=37. These are learned-molecule results, distinct from the larger oracle stress.

## Opt-in adaptive policy: maintain good small-molecule decoding, recover large failures

The adaptive initializer uses all-pair MILP for N≤20, screened top-8 for N>20 (including the reserved full-pair fallback), and calls the constructive method only when that solver did not return an exact-N/E chemically valid incumbent. The constructive fallback cannot weaken the required counts or chemistry. The existing all-pair decoder stays the default; set a proposal's `decode_policy='adaptive'` to select this policy in the common evaluation entry point, or directly call `solve_adaptive_typed_graph`. Initial records retain solver mode, candidate-pair count, MILP calls, full fallback, constructive reason and separate runtime.

**Matched V2 evaluation on all 96 actual expanded learned molecular requests.** Both all-pairs and adaptive receive exactly the same 64 node+raw candidate budget when initialization succeeds. Adaptive preserves all 36 small-molecule initial adjacencies (N≤20), including the original search results. It recovered one screen-valid 33–36 request and one constructive-fallback 37-node request. Validated 96/96 exact N/E and chemically valid versus 94/96 for all pairs.

| Heavy atom bin | All-pair valid / 12 | Adaptive valid / 12 | All-pair median init s | Adaptive median init s | All-pair median total s | Adaptive median total s |
|---|---:|---:|---:|---:|---:|---:|
| 6–12 | 12 | 12 | .017 | .019 | .186 | .181 |
| 13–16 | 12 | 12 | .031 | .031 | .259 | .262 |
| 17–20 | 12 | 12 | .055 | .056 | .299 | .293 |
| 21–24 | 12 | 12 | .075 | .042 | .373 | .347 |
| 25–28 | 12 | 12 | .155 | .066 | .498 | .416 |
| 29–32 | 12 | 12 | .177 | .091 | .698 | .639 |
| 33–36 | 11 | 12 | .232 | .135 | .916 | .782 |
| 37–38 | 11 | 12 | .869 | .188 | 1.523 | .942 |

Over all 96 requests, all-request cosine improves numerically .8687 → .8862 (paired delta +.0175, 95% CI [−.0008,+.0443]; recovered valid requests contribute). On the 94 paired valid requests raw relative L2 .4562 → .4572 (delta +.0010, CI [−.0013,+.0034]), no established degradation. Median paired total speedup is 1.055x [1.036,1.105] overall, 1.131x [1.101,1.187] for N>20, and **1.692x [1.181,2.138]** in the 37-node bin. In that largest learned bin, all-request cosine .8153 → .8859, while paired-valid raw L2 .4631 → .4712 (delta +.0081, CI [−.0097,+.0247]). This is a good opt-in compromise between the all-pair and unconditionally constructive options.

Exactly one screened path (request 85, n=37, 186 of 666 pairs) exhausted its shared screened/full solve after 11 MILP calls in 4.007 s. The constructive fallback then took .0036 s, restored exact N/E and validity, and its 64-eval node+raw refinement took .652 s. The fallback is a safety net for validity, not a promise that an already exhausted solver budget becomes fast. Its actual final cosine was .876 and raw L2 .523; learned feasibility violations fell from 187 to 55, so chemical validity does not imply zero learned motif violations. The other 95 adaptive queries did not call the constructive method.

The adaptive policy is intentionally opt-in; larger extrapolation beyond the trained dataset is evaluated only through the following oracle diagnostic.

## Real NCI molecules up to 122 atoms: computation only

The 7 molecules are actual molecular structures, but this stress test deliberately supplies their true node vectors and atom inventory to the frozen typed head. The generator has not learned to propose 122-node vectors. The typed head's upper-triangle implementation reduces 122-node CPU prediction from 7.69 to 4.91 ms (maximum absolute probability difference 1.9e-9 on that graph); the integer solve is much more important.

| N | Dense pairs | Screened pairs | All-pair seconds | Screened seconds | Constructive seconds | All/screen/construct valid |
|---:|---:|---:|---:|---:|---:|---|
| 40 | 780 | 206 | 3.145 | 1.227 | .0032 | yes / yes / yes |
| 46 | 1,035 | 254 | 4.011 | 4.008 | .0031 | no / no / yes |
| 50 | 1,225 | 300 | 4.010 | 2.607 | .0035 | no / yes / yes |
| 52 | 1,326 | 329 | 2.944 | .507 | .0044 | yes / yes / yes |
| 66 | 2,145 | 348 | 4.018 | 4.029 | .0040 | no / no / yes |
| 90 | 4,005 | 644 | 4.033 | 4.365 | .0116 | no / no / yes |
| 122 | 7,381 | 909 | 5.910 | 5.980 | .0191 | no / no / yes |

All-pair valid 2/7, screened 3/7 and constructive 7/7 exact N/E, chemically valid; time limit nominally 4 s, larger HiGHS assembly/presolve can exceed it in wall time. Screened full fallback was invoked at N=46,66,90,122, and did not cure the failure in those cases. Therefore a cheap constructive escape path becomes essential in this extreme regime. This is a small selected stress set and cannot estimate population validity.

For each real NCI graph choose a single valid initializer (full, screened or constructive) and hold it fixed. Both exact V1 and V2 implementations process the same 64-candidate budget for both objectives. **All 28 paired search outcomes had identical final adjacency and complete beam trace.**

| N | Node+raw V1 (s) | Node+raw V2 (s) | Raw-only V1 (s) | Raw-only V2 (s) |
|---:|---:|---:|---:|---:|
| 40 | 1.877 | .440 | 1.627 | .270 |
| 46 | 2.275 | .600 | 2.219 | .533 |
| 50 | 2.296 | .642 | 1.997 | .353 |
| 52 | 3.412 | .519 | 3.755 | .343 |
| 66 | 2.845 | .680 | 2.768 | .344 |
| 90 | 7.097 | 1.551 | 6.922 | 1.030 |
| 122 | 16.859 | 2.230 | 19.910 | 1.771 |

These are highly variable sparse chemical topologies, not controlled replicas of one topology at every N. The bounded score and move generation scale far better than unconstrained integer optimization. The optimized per-candidate extractor works on bounded local neighborhoods and cycle intersections rather than constructing large sparse provenance matrices. The dense probability/adjacency representation and set transformer are still quadratic, and Hungarian alignment is still a potentially cubic operation. A fixed number of candidate evaluations is not a fixed quality guarantee as N increases. The 122-node stress result is evidence for computational feasibility given an oracle proposal, not evidence for molecular generation accuracy at that size.

## Reproduction

From the project root, with its fitted artifacts and the `py312` environment:

```shell
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_decoder_scaling --per-bin 6 --learned-per-bin 4 --workers 2
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_constructive --per-bin 12 --workers 2
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_constructive --per-bin 12 --workers 2 --decode-only \
  --output .artifacts/molecular_size_scaling/decoder/constructive_decode_diagnostics
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_feasibility_scaling --workers 2 --per-bin 4
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_large_decoder --workers 2
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_adaptive_decoder --workers 2
python -m conditional_node_field_graph_generator.experiments.summarize_molecular_decoder_scaling
```

Result directory: `.artifacts/molecular_size_scaling/decoder/` contains `measurements.csv`, `paired_search_speedups.csv`, `constructive/measurements.csv`, `constructive/paired_comparison.csv`, `constructive_decode_diagnostics/measurements.csv`, `v2/component_validation.csv`, `v2/measurements.csv`, `v2/paired_speedups.csv`, `nci_large/measurements.csv`, and `adaptive/{measurements,summary,paired_comparison}.csv`. The original solver benchmark extracts the exact baseline implementation from commit `f2ffac1`; the original encoder uses installed reference transforms. Benchmarks write per-request partial JSONL incrementally before final tables. Bootstrap uncertainty is paired at the independent query level; all-request cosine imputes failed requests as zero; raw L2 is compared only on paired valid requests.

The compact derived CSV results are also preserved in `docs/experiment_results/molecular_size_scaling/decoder_results/` for rendering without rerunning these timing experiments. The final targeted regression suite passed 35 tests (decoder, typed chemistry, root optimization, additive NSPPK and exact feasibility/search tests).
