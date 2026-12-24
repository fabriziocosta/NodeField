# Molecular-size scalability: exact acceleration and bounded approximate generation

**Result:** full conditioning-only generation was extended from 20 to 38 heavy-atom slots. Exact feature extraction, training and reconstruction-search optimizations make this substantially cheaper. The remaining large-size bottlenecks are the all-pair graph initializer, the quadratic neural interactions, and the cost of finding a good discrete graph under a finite search budget. We measured them separately rather than inferring end-to-end scaling from transformer forward time.

The main rendered view is [Notebook 16 — molecular size scaling](../../../notebooks/experiments/16_molecular_size_scaling.ipynb). Companion reports: [features](features.md), [training](training.md), [decoder](decoder.md), [learned pair screening](pair_screening.md), [matching](matching.md).

## 1. Cohort and actual learned model

- Full cached ZINC corpus: approximately 249k SMILES, 38-heavy-atom maximum. The old experiment was explicitly restricted to 20.
- New training pool: 16,084 unique real molecules, 6–38 heavy atoms; 6,000 smaller examples sampled from the existing 30k training set, 10,084 larger examples. The joint-set model is warm-started from the 30k realization-aware checkpoint; the union of training identities is 40,084 and novelty is checked against that union.
- Held-out size challenge: 96 queries, 12 per nominal stratum. Actual tested sizes 7–37; bin 37–38 contains 12 molecules of size 37. Every query scaffold is disjoint from both training pools and from the other test queries. The new model truly produces variable-size node sets from the raw NSPPK condition; the query supplies exact N/E as count coordinates and a trained head predicts atom/bond inventory. No target molecular graph is supplied to the generator or graph solver.
- A second *fresh* challenge excludes all training and all first/earlier query scaffold groups. It contains 42 queries (six per seven strata), actual sizes 10–34; no unused eligible scaffold-disjoint 37–38 queries remained in the corpus. This is independent confirmation, not a claim for the extreme-size stratum.
- The fitted NSPPK projections and original typed decoder (trained on up to 20 atoms) were held fixed in the primary expanded generator experiment. A separate decoder adaptation and additional matched realization-training continuations were evaluated.

Training geometry: 256-wide four-layer Transformer with eight attention heads, 38 learned slots, 96 node-vector coordinates (32 local, 64 additive-root). Slot-table expansion compensates for the N/E normalization so deterministic original-size outputs match within 1.43e-6. MPS training ran 1,600 shared matching steps plus 1,600 per continuation arm. Realization-aware model train-development RMSE .6537 and exact decoder loss .9151; original extended checkpoint before adaptation .7152/1.2738. These are training-development metrics, not generated-graph accuracy.

## 2. Exact feature acceleration and training costs

Feature identity is tested on raw graph, local, root and projected vectors. The implementation shares rooted computations, avoids unnecessary provenance construction, preserves the fitted parameter/hash conventions, and uses bounded exact caches. It falls back to the reference kernel for unsupported configurations.

| Whole 16,084-graph preparation (6 workers) | Reference | Optimized |
|---|---:|---:|
| Encoding seconds | 140.26 | **33.22** |
| Graphs/second | 114.67 | **484.17** |
| All saved arrays, including floats | Exact | Exact |

This is a **4.22×** whole-cohort preparation speedup; identical training tensors were independently compared with the saved input. In the independent 96-query one-thread study, v1 graph+node encoding is **8.35×** faster; final v2 graph-only encoding is **5.18×** faster (stream) and **5.33×** cold. The graph-only empirical log-log slope goes from 1.27 to .97; the v1 joint graph/node slope goes from 1.26 to .92. On 55 valid NCI molecules of 39–122 atoms, joint encoding speedup ranges up to 18.74×. These are sparse fixed-radius molecular feature costs, not universal worst-case complexity claims.

At training time, eliminate padded slots and duplicate ordered pair features. For truly unordered bonds the expensive typed MLP only needs to evaluate one triangle; degree contributions are accumulated at both endpoints. Exact mathematical loss and gradient equivalence is verified. Same-length buckets preserve uniform marginal graph sampling and avoid padding, but change the stochastic batch grouping, not necessarily the exact original optimization trace. The previous full-width API and checkpoints remain compatible.

| Heavy atoms | Dense cap38 MPS B64 complete step | Cropped upper | Speedup |
|---:|---:|---:|---:|
| 10 | 55.13 ms | 24.63 ms | 2.24× |
| 16 | 60.09 | 25.07 | 2.40× |
| 22 | 57.21 | 32.54 | 1.76× |
| 28 | 65.74 | 36.15 | 1.82× |
| 34 | 65.87 | 41.84 | 1.57× |
| 38 | 65.37 | 45.04 | 1.45× |

B64 rare sizes 10 and 38 require repeated timing examples, since their distinct training populations are small; this fixes computational shape, not effective sample size. MPS live allocations after realization fall from ~732 to 133 MiB at N=10; at N=38 they fall from ~733 to 590 MiB. Live allocations are not a measured peak. Population-weighted approximate step-time improvement 1.85×. Synthetic B8 256-node MPS step (separate shape benchmark) 233→179 ms; optional recomputation/checkpointing saves memory at an additional compute cost. See [training report](training.md).

## 3. Actual generation costs and chemistry

Neural inference from the 96 real queries (CPU, two threads, six interleaved repetitions, deterministic):

| Execution mode | ms/graph |
|---|---:|
| Legacy padded singles, dense pair head | 3.577 |
| Padded singles, upper pair head | 3.155 |
| Size-cropped singles | 2.548 |
| Same-size active batches | **1.317** |

Every mode assigns the same per-query atom labels (96/96 identical); maximum node-vector numerical difference is 2.67e-5 from floating-point batching. This is 2.72× neural inference improvement, but this neural part is already tiny compared with graph construction/search. It is measured given a supplied descriptor, excluding creation of the reference descriptor.

### Exact generation search

Independent reference-vs-v1 decoder timing on 60 requests (48 oracle size stress, 12 saved learned requests) produced 240 search outcomes with exact initial encodings, final adjacency and whole beam trace. Node+raw search at 37 atoms in the oracle stratum is 13.65→2.33 s; the learned n≈18.5 stratum 6.85→1.08 s. An independent 16-request *actual expanded learned* replay with the same initial graphs and 64 evaluations was also bitwise identical; median paired warm-workload speedup 18.28× (8.07–23.83× individual), while the controlled independent decoder workload was generally about 6–7×. These are workload-specific wall timings, not a universal factor.

V2 further accelerates exact feasibility for recognized molecular abstract-graph operators and graph-only repeated feature aggregation. All 337 tested graphs × five fitted feasibility estimators matched their reference totals; 32 actual learned requests × both objectives × v1/v2 had identical final adjacency and complete traces. At 37 atoms, median node+raw 64-evaluation v1→v2 time is 2.17→.762 s. Unknown operators/attribute conventions use the general/reference path.

On 32 actual learned valid starts at three budgets, the fast search spends the saved compute on fidelity:

| Candidate-graph evaluations | Mean refinement time | Mean cosine | Mean raw relative L2 ↓ |
|---:|---:|---:|---:|
| 64 | 0.680 s | .8754 | .4839 |
| 128 | 1.358 s | .8821 | .4705 |
| 256 | 2.743 s | .8906 | .4519 |

These are independent bounded searches; the trajectories at distinct budgets are not necessarily nested. The 16-case paired reference arm verifies exact 64-evaluation correspondence. The valid-start budget study excludes invalid initial graphs.

### Condition-only learned quality (64-candidate node+raw search)

| Model/configuration | Queries | Valid novel exact N/E | All-request cosine | Raw L2 (valid) |
|---|---:|---:|---:|---:|
| Original 30k, small matched subset | 36 | 36 | .8794 | .4695 |
| Expanded, fixed typed head | 96 | 94 | .8685 | .4568 |
| Expanded, adapted typed head | 96 | 93 | .8599 | .4608 |
| Expanded, extra exact realization continuation | 96 | **96** | .8844 | .4663 |
| Expanded, extra sampled realization continuation | 96 | 94 | .8697 | .4546 |
| Fresh confirmation, exact continuation | 42 | **42** | .8926 | .4428 |
| Fresh confirmation, sampled continuation | 42 | 42 | .8856 | .4659 |
| Fresh confirmation, exact continuation + adaptive decode | 42 | 42 | .8918 | .4443 |

All-request cosine treats invalid attempts as zero. Raw L2 is measured only on valid graphs, so the .4546 from the sampled model must not be mistaken for higher overall quality. Independently rechecked chemistry, novelty against both training pools, exact node/edge counts, cosine and raw relative L2 with the original graph NSPPK kernel; errors below 7e-8 for cosine and 4e-8 for L2. The 96-query expanded fixed model has valid-only cosine .8870, including .8874 on its valid 37-atom outcomes; size effects predominantly arise from some invalid solver starts. The extra exact continuation gives 12/12 valid at 37 atoms. No claim of conditional generation quality beyond the tested population range.

Typed head adaptation improved exact decoder supervision on train-development (.915→.784), but did **not** improve actual all-request reconstruction. Keep the original frozen head in the recommended learned model.

## 4. Adaptive initializer: an actual large-size efficiency improvement

At large molecule size, the typed graph initializer's constrained discrete search increasingly dominates. The optional adaptive policy uses full typed predictions; at N≤20 it attempts all pairs, above 20 it tests plausible top-8 incident pairs with a reserved full fallback, and if no valid exact-N/E graph exists it uses a valence-constrained constructive fallback. It preserves the old default in legacy workflows. Final re-embedding remains the V2 exact objective.

Matched 96 actual expanded learned requests (same node vectors and 64 evaluation budget, v2):

| | Full all-pair | Adaptive |
|---|---:|---:|
| Valid exact-N/E and novel | 94/96 | **96/96** |
| All-request cosine | .8687 | .8862 |
| Relative raw L2 paired valid change | — | +.0010 (95% CI −.0013 to +.0034) |
| 37-atom median initialization | .869 s | .188 s |
| 37-atom median total generation | 1.523 s | .942 s |

The median per-query total speedup at 37 atoms is 1.69× (CI 1.18–2.14), above 20 atoms 1.13×. One request uses full screened fallback and then constructive fallback, rescuing the only remaining invalid start at 37 atoms. On the fresh confirmation cohort (exact continuation, 42 independent requests, 10–34 atoms) both routes generate all 42; paired raw L2 difference +.0015 (CI −.0004 to +.0041), cosine −.0008 (CI −.0024 to +.0003). Median per-query end-to-end speedup above 20 atoms 1.12×; very small cases have no screening advantage. This is the practical recommendation for growing molecules in the trained size range. Report time limits and fallback attempts separately: the rare fallback can first spend the full MILP time.

For seven actual NCI graphs n=40,46,50,52,66,90,122 **using oracle node coordinates/atom inventories** to stress computation, 4s-limited all-pair solves valid 2/7, screened MILP 3/7, constructive 7/7. At n=122 both MILP routes timed out (~5.9s including overhead); constructive took 19ms. On the same valid oracle-start graph, 64 candidate V2 node+raw re-embedding at n122 takes 2.23s vs 16.86s with v1. Exact counts/valence do not guarantee descriptor fidelity: constructive-only decoding loses raw reconstruction accuracy, particularly in smaller actual learned molecules. Therefore use constructive as fallback, not as a replacement for accurate graph solving. NCI results are computational stress only, not evidence that the 38-slot model generates large molecules.

## 5. Scaling beyond the actual molecular training range

- **Sampled realization (optional):** all true bonds and K·N uniform nonbonds, weighted by inverse inclusion probability. Edge existence BCE is unbiased; nonlinear estimated degree/count consistency penalties are not exact. At synthetic N256/B8, exact upper 163.90→94.98ms sampled, live post-forward MPS memory 2028→544MiB, expensive pair slots 261,120→10,240. At ≤64 nodes time savings are small or negative. Matched real continued training (1600 steps each) took 75.22s exact and 69.24s sampled. Fresh 42-query paired relative L2 sampled−exact +.0231 (CI +.0023 to +.0545), so retain the exact objective at these molecular sizes. Sampled training is a useful experimental memory/computation option only for larger sizes.
- **Learned cheap pair ranker (optional):** trained from frozen node contexts with a 32-dimensional symmetric score. Real held-out K6 retains ~99.9% teacher top-E predictions but ~88.3% aligned true edges; constraints sometimes need lower-ranked pairs. At synthetic n128 B8 the packed screened typed head is 9.95→6.01ms, n256 B8 35.69→10.99ms, expensive pairs 261,120→9,694. At actual n≤38 the cheap head itself is slower, despite reducing MILP work; dense-head screening is the stronger practical candidate. 96 actual initial K6/K8 learned proposals each reach 95/96 valid, same aggregate count as dense in that distinct replay, with different failures. Independent 32-query refined comparison has no established fidelity loss. Keep learned screening opt-in; do not assume it scales in trained accuracy outside 38 atoms.
- **Sparse move sampling:** rank/select avoids materializing all absent-pair indices. Uniform sampling retains the exact seeded sequence; targeted weights have the same distribution but a different seed trace. Synthetic sparse graph N4096, 96 bounded moves: 108.5→36.6ms, traced temporary allocation 456→1.4MiB; the dense adjacency itself and its scan remain quadratic. At actual NCI n122 it saves temporary memory but slows timing, so the automatic crossover is conservatively 512 nodes, override supported. This is move-proposal stress, not an end-to-end molecule test.
- **Incremental rooted feature updates:** exact but the conservative dependency region covers 90–100% of roots for most ZINC molecules. No useful latency improvement there; keep opt-in at substantially larger N. Pair hash caching and specialized feasibility yield the useful exact acceleration instead.

## 6. Complexity and recommendation

**Empirical training law (fixed batch size):** on the real active-size B64 measurements from 10–38 atoms, the log-log fitted exponent is .48 (25→45 ms). This is a finite-size, overhead-dominated regime, not an asymptotic claim. On controlled larger synthetic B8 shapes, 64→256 nodes, exact realization steps go from 17.3 to 163.9 ms (estimated exponent 1.62), and sampled realization from 17.7 to 95.0 ms (exponent 1.21). A useful theoretical model is fixed overhead + linear node work + quadratic attention/pair-head work + worst-case cubic assignment.

**Matching controls.** Exact NumPy+SciPy Hungarian remains default. Real N38 B64 3.17ms current vs 3.18ms GPU-distances, 8.01ms sparse K8. At synthetic B8 N512 composed real node-pair sets, exact 76.3ms vs sparse K8 103.7ms with 6/8 fallbacks. Row/column norm cancellation is mathematically objective-preserving and reduces some ambiguous 512-node matches (79.0→48.5ms), but it changes tied permutations that determine adjacency supervision, so it remains experimental. [Full matching report](matching.md).

For bounded-degree molecular graphs with fixed NSPPK radius/distance, feature extraction empirically grows close to linearly after optimization. A search capped at K candidate evaluations therefore has a near-linear feature component in N at fixed K, but validity/assignment/solver costs and fidelity requirements can increase. Full set attention and typed all-pair scoring remain O(N²); Hungarian correspondence has O(N³) worst-case cost, and MILP is combinatorial. Cropping and upper triangles improve constants and memory; sparse approximate objectives reduce expensive MLP work but are not exact replacements. Train and measure on larger molecule populations before promising learned generation quality there.

**Recommended current configuration:** 38-slot expanded realization-aware set generator, exact cropped size-bucket training, upper-triangle typed head, V2 exact NSPPK/feasibility, adaptive initializer for larger trained molecules, and configurable re-embedding budgets. Keep exact realization training at the present molecular sizes; the sampled loss and learned pair ranker are optional for much larger populations. The core unsupervised conditioning remains the raw NSPPK vector, not a supplied molecular scaffold.

## Reproducibility and persisted artifacts

Run from the repository in py312. Local results live at `.artifacts/molecular_size_scaling/` (large raw datasets/checkpoints/timing CSVs are intentionally ignored by git); the notebook contains rendered figures and results. Reference/v1/v2 timings are retained separately. The suite of focused molecular/re-encoding tests is reported in the final validation section, and the individual reports document their own independent checks and flags.

Representative commands:

```bash
python -m conditional_node_field_graph_generator.experiments.molecular_size_cohort
python -m conditional_node_field_graph_generator.experiments.molecular_set_training_data --source .artifacts/molecular_nsppk_additive_fresh_16k --cohort .artifacts/molecular_size_scaling/cohort.json.gz --out .artifacts/molecular_size_scaling/expanded_model --size 16084 --capacity 38 --workers 6
python -m conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline expand
python -m conditional_node_field_graph_generator.experiments.molecular_joint_set_generator --source .artifacts/molecular_nsppk_additive_fresh_16k --scaler-path .artifacts/molecular_field_energy_16k/scalers.pkl --dataset .artifacts/molecular_size_scaling/expanded_model --output .artifacts/molecular_size_scaling/expanded_model --width 256 --layers 4 --heads 8 --batch-size 64 --base-steps 1600 --extra-steps 1600 --device mps --warm-start .artifacts/molecular_size_scaling/expanded-warm-start.pt
python -m conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline benchmark --model-dir .artifacts/molecular_size_scaling/expanded_model --out .artifacts/molecular_size_scaling/expanded_model_benchmark
python -m conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline evaluate --model-dir .artifacts/molecular_size_scaling/expanded_model --out .artifacts/molecular_size_scaling/generation_expanded_adaptive --limit-per-bin 12 --workers 6 --budget 64 --decode-policy adaptive
python -m conditional_node_field_graph_generator.experiments.validate_molecular_size_generation .artifacts/molecular_size_scaling/generation_expanded_adaptive
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_budget_scaling --per-bin 4 --baseline-per-bin 2
```

For stochastic multiple draws, the maintained `conditional_node_field_graph_generator.experiments.evaluate_molecular_joint_set` accepts expanded checkpoint capacity, optional `--crop-inference`, an explicit `--decode-policy adaptive`, and a warm-start training cohort for correct novelty. The previous cap20 fixed-shape stochastic residual/refinement controls retain their historical shape. The deterministic scaling pipeline batches requests by equal active size.

### Dataset size extrapolation (fixed mean molecule size and epochs)

For average approximately 24 heavy atoms, use the observed weighted 33–47ms B64 training step. A complete pass is `ceil(M/64)` optimizer steps for M examples (size buckets sample uniformly in expectation). At fixed epochs this scales approximately linearly with the number of training graphs. Approximate neural training times, excluding feature preparation, inventory fitting and evaluation:

| Graphs | 1 epoch | 20 epochs | 100 epochs |
|---:|---:|---:|---:|
| 1,000 | 0.5–0.8 s | 11–15 s | ~1 min |
| 10,000 | 5–7 s | 1.7–2.5 min | 9–12 min |
| 100,000 | 52–73 s | 17–25 min | 1.4–2 h |

Feature preparation extrapolates to ~2s, 21s, and 3.5min at 484 graphs/s with six workers; inventory fitting and validation incur their own costs. These are estimates, not measured 100k training runs, and larger mean graph size changes the step cost. Retained padded arrays motivate disk-backed ragged graph storage as cohorts/capacity increase.

### Validation

The full molecular/re-encoding regression suite completed **144 passed, 2 skipped** (unavailable bundled PubChem fixtures). The maintained joint-set evaluation entry point additionally completed a smoke run on two 25+ atom real queries, with active-size cropping and adaptive graph policy. Notebook 16 was rendered on py312 with 62 outputs, no error cells. The compact [machine-readable summary](summary.json) records the measured results independently of the large ignored artifacts.

**Additional direct measurements:** 100k unique real ZINC graphs prepared into a 1.78 GB streamed packed dataset in 136.25s. The production single-objective adaptive run generated 100/100 valid novel exact-N/E molecules in 20.98s of parallel reconstruction, plus 0.117s of batched proposal/inventory work. See [packed.md](packed.md).

The actual 100k one-epoch-equivalent realization run subsequently completed: 1,547 B64 MPS updates in 77.94s, with a one-off 326.70s inventory fit and 11.28s conditioning-array setup. The newly continued checkpoint preserved 100/100 valid novel exact-N/E on the same 100 queries, .8864 cosine/.4652 raw L2, no statistically demonstrated fidelity difference from the prior expanded checkpoint after one extra epoch. See [packed.md](packed.md).
