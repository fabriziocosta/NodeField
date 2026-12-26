# Molecular needle search: the cost–accuracy Pareto frontier

[Notebook 08](../../../../notebooks/archive/molecular/08_needle_search_pareto.ipynb) extends [notebook 07](../pca_cma_needle/README.md). It studies larger budgets and more efficient actual-graph edits. The success metric is a **real generated molecule strictly closer in raw NSPPK cosine distance to the hidden needle than the nearest deliberately removed real neighbor**. Exact non-isomeric molecular identity is measured separately.

## Protocol

- Same trained ZINC checkpoint 20261225T013706-48e207, SHA256 5d4ab7eee75c04f2e80ed77937364f563f657b45fd006d573288ab7a2d3bdd54, 13,722 training molecules and 10–18 heavy-atom size range. No model weights are refitted on the test set.
- Original 30 confirmation targets and five development targets are precisely those from notebook 07 (seeds 271828 and 914). The fresh 20-target panel uses seed 202733, excluding all 35 earlier original-pool targets. The expanded 1,000-molecule panel uses the same ten predetermined needles from notebook 07, outside the original 100. K=20; hide the closest m=5. Initial nearest-neighbor retrieval is benchmark setup, not adaptive-query spending.
- The standard high-budget policy requests 12 new unique molecular samples per block, 128 blocks, and at most ten raw proposals per requested slot. Requested-slot prefixes 96, 384, 768 and 1,536 illustrate the budget trade-off. Actual unique, chemically valid and Boolean-feasible molecule queries can be fewer than the cap. Larger-batch controls preserve the same 1,536-slot maximum. Old notebook-07 CMA and hybrid references ran only at 96 slots; repeated points for these short-run references are their measured final results, not extrapolations.
- No hidden target descriptor, hidden nearest-neighbor distance, or hidden molecule enters the proposal or stopping algorithm. The simulated oracle receives actual re-embedded molecular graphs. All initial visible and scored or considered canonical identities are deduplicated. Feasibility is unchanged: the same molecular Boolean support estimator requires no tunable threshold. Exact identity is audited post hoc with canonical non-isomeric SMILES.
- Search cost counts raw edit/decoder attempts, actual scalar oracle queries and wall time separately. Learned-oracle screening also incurs descriptor encodings for unscored candidates. Measured wall times arise from concurrently executing experiments on the same Mac, so proposal counts and actual oracle calls give a more hardware-independent comparison. Adjusted-time curves add hypothetical external-oracle latency (0, 0.01, 0.1 or 1 second per query).
- Requested-slot and observed-patience prefixes include only completed blocks. Actual oracle-count prefixes conservatively charge the entire containing batch's raw proposals and time. Time-cut curves consider only completed blocks. Exhausted searches remain in the denominator. A retrospective known-zero stop is legal because zero is the lower bound of the nonnegative metric, independently of the unknown hidden-neighbor threshold; it does not prove graph identity.

## Search policies

1. **Original local-only**: repeatedly draw edge rewires around the best three graphs, respecting their fixed atom inventory and number of bonds. It can reach a plateau due to repeats or unreachable composition.
2. **Persistent greedy and explore**: keep an exhaustive randomized typed-edge move stream for each parent. Parent expansion is not reset each block. The explore mode penalizes repeatedly expanded states and prefers diverse parent inventories.
3. **Variable structure**: also permit generic atom-label substitution, bond addition/deletion, leaf insertion/deletion and edge subdivision/contraction within the training size range. These are graph operations, not hand-coded molecular motifs. Sanitize each candidate once and use its canonical molecular identity; hard valence/connectivity and learned feasibility still apply. This can reach previously unavailable atom/edge inventories.
4. **Learned oracle ranking**: estimate cosine similarity as a linear function of normalized raw NSPPK descriptors using a bounded ridge fit to actual observed descriptors and scalar oracle scores. The initial prior is the visible centroid. Re-embed a larger candidate pool, rank by the predictor, query a mix of promising and exploratory actual candidates, and retain unscored candidates for subsequent blocks.
5. **Delayed feasibility**: perform the same hard chemical checks on every raw edit, but rank chemically valid candidates before the expensive learned Boolean gate. Test the gate only on candidates chosen for oracle evaluation, with replacement from the reserve when a candidate is rejected. Every externally scored graph still passes the identical Boolean check.
6. **Neural-seeded hybrid**: use two small CMA-ES generation blocks (training-only PCA, single raw draws) then persistent variable graph search. Additional development controls test posterior-uncertainty acquisition, surrogate-conditioned restarts upon stagnation, and 24/48-slot block sizes. These changes reuse the fitted NodeField, not a target-specific retraining.
7. **Stopping**: optional actual known-zero and observed-score patience stops; full-budget runs leave these disabled so retrospective operating points can be compared without hidden-threshold leakage.

## Efficiency checks

A 512-graph validation microbenchmark compared the old graph-to-RDKit validation plus a second canonical-identity conversion with the new direct, one-sanitization path. Canonical identities were identical; old times 0.093/0.089 s and new 0.062/0.059 s (about 1.5× for this component, not the entire search). The exact graph-only NSPPK pair-batched encoder gave only a small change (2.95 vs 2.90 s on 512 graphs; features exactly equal), so the existing optimized descriptor route is retained. Learned feasibility is more expensive than canonicalization, motivating the delayed-gate experiment.

## Measured search results

### Original edit-budget sweep and prior 96-slot references — 30 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 | 0.987 |
| local_only | 384 | 24 | 0 | 374.2 | 2050.7 | 18.5 | 0.916 |
| local_only | 1536 | 27 | 0 | 1234.6 | 11061.3 | 71.8 | 0.773 |
| cma_pca32_s0.25_96 | 96 | 19 | 0 | 78.1 | 810.9 | 98.4 | 0.961 |
| cma_pca32_s0.25_96 | 384 | 19 | 0 | 78.1 | 810.9 | 98.4 | 0.961 |
| cma_pca32_s0.25_96 | 1536 | 19 | 0 | 78.1 | 810.9 | 98.4 | 0.961 |
| cma_hybrid_pca16_s0.25_draw1_96 | 96 | 19 | 0 | 87.0 | 394.0 | 26.5 | 0.965 |
| cma_hybrid_pca16_s0.25_draw1_96 | 384 | 19 | 0 | 87.0 | 394.0 | 26.5 | 0.965 |
| cma_hybrid_pca16_s0.25_draw1_96 | 1536 | 19 | 0 | 87.0 | 394.0 | 26.5 | 0.965 |

[All cost/quality points](baseline_budget_summary.csv), [Pareto set](baseline_frontier.csv), [summary](baseline_summary.csv), [first-hit counts and times](baseline_first_crossing.csv), [per-round audit](baseline_rounds.csv.gz), [every scored molecule](baseline_candidates.csv.gz), [paired budget tests](baseline_paired_budget.csv).

### Development: basic policies — 5 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| persistent_greedy | 96 | 4 | 0 | 96.0 | 444.8 | 5.6 | 0.891 |
| persistent_greedy | 384 | 5 | 0 | 383.0 | 1811.8 | 25.1 | 0.826 |
| persistent_greedy | 1536 | 5 | 0 | 1471.8 | 8202.0 | 100.1 | 0.779 |
| persistent_explore | 96 | 4 | 0 | 96.0 | 416.4 | 6.1 | 0.924 |
| persistent_explore | 384 | 5 | 0 | 384.0 | 1460.8 | 22.7 | 0.836 |
| persistent_explore | 1536 | 5 | 0 | 1535.4 | 6123.6 | 86.7 | 0.680 |
| variable_greedy | 96 | 4 | 0 | 96.0 | 315.0 | 4.8 | 0.858 |
| variable_greedy | 384 | 5 | 0 | 384.0 | 1257.4 | 17.7 | 0.708 |
| variable_greedy | 1536 | 5 | 1 | 1536.0 | 5650.0 | 73.9 | 0.554 |
| variable_explore | 96 | 4 | 0 | 96.0 | 298.0 | 5.2 | 0.858 |
| variable_explore | 384 | 5 | 0 | 384.0 | 1181.4 | 19.9 | 0.765 |
| variable_explore | 1536 | 5 | 1 | 1536.0 | 5136.0 | 75.2 | 0.273 |
| variable_surrogate | 96 | 4 | 0 | 96.0 | 384.2 | 6.6 | 0.852 |
| variable_surrogate | 384 | 4 | 0 | 384.0 | 1272.6 | 21.8 | 0.770 |
| variable_surrogate | 1536 | 5 | 0 | 1536.0 | 5334.6 | 77.1 | 0.320 |
| fixed_surrogate | 96 | 5 | 0 | 96.0 | 519.2 | 7.8 | 0.870 |
| fixed_surrogate | 384 | 5 | 0 | 384.0 | 1737.2 | 26.8 | 0.753 |
| fixed_surrogate | 1536 | 5 | 0 | 1536.0 | 7478.0 | 106.3 | 0.669 |
| hybrid_persistent | 96 | 5 | 0 | 93.8 | 296.4 | 15.1 | 0.855 |
| hybrid_persistent | 384 | 5 | 0 | 381.8 | 1184.4 | 30.2 | 0.799 |
| hybrid_persistent | 1536 | 5 | 1 | 1533.8 | 5372.6 | 87.0 | 0.365 |
| hybrid_surrogate | 96 | 5 | 0 | 93.8 | 374.4 | 17.0 | 0.861 |
| hybrid_surrogate | 384 | 5 | 0 | 381.8 | 1227.2 | 32.9 | 0.821 |
| hybrid_surrogate | 1536 | 5 | 0 | 1533.8 | 5011.4 | 94.9 | 0.660 |

[All cost/quality points](development_budget_summary.csv), [Pareto set](development_frontier.csv), [summary](development_summary.csv), [first-hit counts and times](development_first_crossing.csv), [per-round audit](development_rounds.csv.gz), [every scored molecule](development_candidates.csv.gz), [paired budget tests](development_paired_budget.csv).

### Development: uncertainty and estimated-context restart — 5 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| variable_ucb | 96 | 4 | 0 | 96.0 | 392.8 | 7.2 | 0.827 |
| variable_ucb | 384 | 5 | 0 | 384.0 | 1270.2 | 22.8 | 0.760 |
| variable_ucb | 1536 | 5 | 1 | 1536.0 | 5420.0 | 81.8 | 0.326 |
| surrogate_restart | 96 | 4 | 0 | 96.0 | 392.8 | 6.5 | 0.827 |
| surrogate_restart | 384 | 5 | 0 | 384.0 | 1282.2 | 26.2 | 0.760 |
| surrogate_restart | 1536 | 5 | 1 | 1536.0 | 5549.6 | 138.5 | 0.326 |
| hybrid_ucb | 96 | 5 | 0 | 93.8 | 392.4 | 15.8 | 0.874 |
| hybrid_ucb | 384 | 5 | 0 | 381.8 | 1358.6 | 31.8 | 0.785 |
| hybrid_ucb | 1536 | 5 | 0 | 1533.8 | 5565.4 | 94.5 | 0.338 |
| variable_surrogate | 96 | 4 | 0 | 96.0 | 384.2 | 6.6 | 0.852 |
| variable_surrogate | 384 | 4 | 0 | 384.0 | 1272.6 | 21.8 | 0.770 |
| variable_surrogate | 1536 | 5 | 0 | 1536.0 | 5334.6 | 77.1 | 0.320 |
| variable_explore | 96 | 4 | 0 | 96.0 | 298.0 | 5.2 | 0.858 |
| variable_explore | 384 | 5 | 0 | 384.0 | 1181.4 | 19.9 | 0.765 |
| variable_explore | 1536 | 5 | 1 | 1536.0 | 5136.0 | 75.2 | 0.273 |

[All cost/quality points](extra_budget_summary.csv), [Pareto set](extra_frontier.csv), [summary](extra_summary.csv), [first-hit counts and times](extra_first_crossing.csv), [per-round audit](extra_rounds.csv.gz), [every scored molecule](extra_candidates.csv.gz), [paired budget tests](extra_paired_budget.csv).

### Development: batch size — 5 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| variable_surrogate | 96 | 4 | 0 | 96.0 | 384.2 | 6.6 | 0.852 |
| variable_surrogate | 384 | 4 | 0 | 384.0 | 1272.6 | 21.8 | 0.770 |
| variable_surrogate | 1536 | 5 | 0 | 1536.0 | 5334.6 | 77.1 | 0.320 |
| variable_surrogate_b24 | 96 | 4 | 0 | 96.0 | 474.4 | 9.0 | 0.852 |
| variable_surrogate_b24 | 384 | 5 | 0 | 384.0 | 1331.2 | 25.0 | 0.772 |
| variable_surrogate_b24 | 1536 | 5 | 1 | 1536.0 | 5358.8 | 87.1 | 0.401 |
| variable_surrogate_b48 | 96 | 5 | 0 | 96.0 | 754.8 | 12.4 | 0.885 |
| variable_surrogate_b48 | 384 | 5 | 0 | 384.0 | 1667.4 | 28.8 | 0.746 |
| variable_surrogate_b48 | 1536 | 5 | 1 | 1536.0 | 5720.4 | 89.9 | 0.347 |

[All cost/quality points](batch_budget_summary.csv), [Pareto set](batch_frontier.csv), [summary](batch_summary.csv), [first-hit counts and times](batch_first_crossing.csv), [per-round audit](batch_rounds.csv.gz), [every scored molecule](batch_candidates.csv.gz), [paired budget tests](batch_paired_budget.csv).

### Main paired confirmation — 30 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 | 0.987 |
| local_only | 384 | 24 | 0 | 374.2 | 2050.7 | 18.5 | 0.916 |
| local_only | 1536 | 27 | 0 | 1234.6 | 11061.3 | 71.8 | 0.773 |
| persistent_greedy | 96 | 19 | 0 | 95.8 | 455.6 | 6.4 | 0.987 |
| persistent_greedy | 384 | 25 | 0 | 382.5 | 1767.9 | 25.2 | 0.891 |
| persistent_greedy | 1536 | 27 | 0 | 1498.4 | 7976.8 | 100.9 | 0.806 |
| persistent_explore | 96 | 16 | 0 | 95.9 | 434.0 | 6.4 | 0.987 |
| persistent_explore | 384 | 26 | 0 | 383.5 | 1610.8 | 24.9 | 0.883 |
| persistent_explore | 1536 | 28 | 0 | 1530.9 | 6728.2 | 100.2 | 0.749 |
| variable_explore | 96 | 17 | 0 | 96.0 | 313.4 | 5.2 | 0.982 |
| variable_explore | 384 | 25 | 0 | 384.0 | 1265.1 | 20.3 | 0.885 |
| variable_explore | 1536 | 30 | 4 | 1536.0 | 5387.2 | 78.9 | 0.695 |
| variable_surrogate | 96 | 20 | 0 | 96.0 | 399.5 | 6.6 | 0.958 |
| variable_surrogate | 384 | 28 | 0 | 384.0 | 1373.0 | 21.5 | 0.815 |
| variable_surrogate | 1536 | 30 | 8 | 1536.0 | 5725.6 | 80.5 | 0.492 |
| hybrid_persistent | 96 | 21 | 0 | 91.0 | 322.6 | 17.3 | 0.951 |
| hybrid_persistent | 384 | 24 | 0 | 379.0 | 1259.9 | 33.4 | 0.853 |
| hybrid_persistent | 1536 | 29 | 3 | 1530.9 | 5427.5 | 94.0 | 0.682 |
| cma_pca32_s0.25_96 | 96 | 19 | 0 | 78.1 | 810.9 | 98.4 | 0.961 |
| cma_pca32_s0.25_96 | 384 | 19 | 0 | 78.1 | 810.9 | 98.4 | 0.961 |
| cma_pca32_s0.25_96 | 1536 | 19 | 0 | 78.1 | 810.9 | 98.4 | 0.961 |
| cma_hybrid_pca16_s0.25_draw1_96 | 96 | 19 | 0 | 87.0 | 394.0 | 26.5 | 0.965 |
| cma_hybrid_pca16_s0.25_draw1_96 | 384 | 19 | 0 | 87.0 | 394.0 | 26.5 | 0.965 |
| cma_hybrid_pca16_s0.25_draw1_96 | 1536 | 19 | 0 | 87.0 | 394.0 | 26.5 | 0.965 |
| variable_lazy | 96 | 20 | 0 | 96.0 | 355.4 | 5.8 | 0.968 |
| variable_lazy | 384 | 25 | 0 | 383.9 | 1345.5 | 22.1 | 0.855 |
| variable_lazy | 1536 | 29 | 5 | 1535.3 | 5712.0 | 86.2 | 0.453 |

[All cost/quality points](confirmation_budget_summary.csv), [Pareto set](confirmation_frontier.csv), [summary](confirmation_summary.csv), [first-hit counts and times](confirmation_first_crossing.csv), [per-round audit](confirmation_rounds.csv.gz), [every scored molecule](confirmation_candidates.csv.gz), [paired budget tests](confirmation_paired_budget.csv).

Non-dominated operating points across oracle calls, elapsed time and raw attempts (strict wins maximized):

| Policy | Rule | Budget/patience | Wins | Exact | Calls | Raw attempts | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| local_only | requested | 12 | 1 | 0 | 11.9 | 62.3 | 0.6 |
| local_only | zero_stop | 12 | 1 | 0 | 11.9 | 62.3 | 0.6 |
| local_only | requested | 24 | 6 | 0 | 23.9 | 115.4 | 1.1 |
| local_only | zero_stop | 24 | 6 | 0 | 23.9 | 115.4 | 1.1 |
| local_only | requested | 48 | 11 | 0 | 47.9 | 224.7 | 2.2 |
| local_only | zero_stop | 48 | 11 | 0 | 47.9 | 224.7 | 2.2 |
| local_only | requested | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 |
| local_only | zero_stop | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 |
| local_only | requested | 192 | 21 | 0 | 190.2 | 918.3 | 9.1 |
| local_only | zero_stop | 192 | 21 | 0 | 190.2 | 918.3 | 9.1 |
| local_only | patience | 8 | 24 | 0 | 342.8 | 1816.3 | 16.7 |
| persistent_greedy | requested | 12 | 2 | 0 | 12.0 | 59.5 | 0.8 |
| persistent_greedy | zero_stop | 12 | 2 | 0 | 12.0 | 59.5 | 0.8 |
| persistent_greedy | requested | 48 | 12 | 0 | 47.9 | 226.5 | 3.2 |
| persistent_greedy | zero_stop | 48 | 12 | 0 | 47.9 | 226.5 | 3.2 |
| persistent_greedy | requested | 96 | 19 | 0 | 95.8 | 455.6 | 6.4 |
| persistent_greedy | zero_stop | 96 | 19 | 0 | 95.8 | 455.6 | 6.4 |
| persistent_explore | requested | 96 | 16 | 0 | 95.9 | 434.0 | 6.4 |
| persistent_explore | zero_stop | 96 | 16 | 0 | 95.9 | 434.0 | 6.4 |
| persistent_explore | requested | 192 | 23 | 0 | 191.8 | 823.4 | 12.6 |
| persistent_explore | zero_stop | 192 | 23 | 0 | 191.8 | 823.4 | 12.6 |
| persistent_explore | patience | 8 | 24 | 0 | 316.3 | 1374.8 | 20.4 |
| variable_explore | requested | 12 | 0 | 0 | 12.0 | 40.0 | 0.7 |
| variable_explore | zero_stop | 12 | 0 | 0 | 12.0 | 40.0 | 0.7 |
| variable_explore | requested | 24 | 3 | 0 | 24.0 | 79.0 | 1.4 |
| variable_explore | zero_stop | 24 | 3 | 0 | 24.0 | 79.0 | 1.4 |
| variable_explore | requested | 48 | 10 | 0 | 48.0 | 159.6 | 2.7 |
| variable_explore | zero_stop | 48 | 10 | 0 | 48.0 | 159.6 | 2.7 |
| variable_explore | requested | 96 | 17 | 0 | 96.0 | 313.4 | 5.2 |
| variable_explore | zero_stop | 96 | 17 | 0 | 96.0 | 313.4 | 5.2 |
| variable_explore | requested | 192 | 23 | 0 | 192.0 | 621.0 | 10.3 |
| variable_explore | zero_stop | 192 | 23 | 0 | 192.0 | 621.0 | 10.3 |
| variable_surrogate | requested | 24 | 8 | 0 | 24.0 | 162.2 | 2.6 |
| variable_surrogate | zero_stop | 24 | 8 | 0 | 24.0 | 162.2 | 2.6 |
| variable_surrogate | requested | 384 | 28 | 0 | 384.0 | 1373.0 | 21.5 |
| variable_surrogate | zero_stop | 384 | 28 | 0 | 384.0 | 1373.0 | 21.5 |
| variable_surrogate | patience | 16 | 29 | 0 | 700.4 | 2543.2 | 37.3 |
| variable_surrogate | patience | 32 | 30 | 6 | 1280.4 | 4713.7 | 67.0 |
| hybrid_persistent | requested | 24 | 9 | 0 | 19.0 | 105.1 | 13.3 |
| hybrid_persistent | zero_stop | 24 | 9 | 0 | 19.0 | 105.1 | 13.3 |
| hybrid_persistent | requested | 48 | 17 | 0 | 43.0 | 177.9 | 14.7 |
| hybrid_persistent | zero_stop | 48 | 17 | 0 | 43.0 | 177.9 | 14.7 |
| hybrid_persistent | requested | 96 | 21 | 0 | 91.0 | 322.6 | 17.3 |
| hybrid_persistent | zero_stop | 96 | 21 | 0 | 91.0 | 322.6 | 17.3 |
| cma_pca32_s0.25_96 | requested | 12 | 6 | 0 | 9.1 | 102.5 | 12.2 |
| cma_pca32_s0.25_96 | zero_stop | 12 | 6 | 0 | 9.1 | 102.5 | 12.2 |
| cma_pca32_s0.25_96 | requested | 24 | 13 | 0 | 18.3 | 205.1 | 24.3 |
| cma_pca32_s0.25_96 | zero_stop | 24 | 13 | 0 | 18.3 | 205.1 | 24.3 |
| cma_pca32_s0.25_96 | requested | 48 | 16 | 0 | 37.7 | 408.6 | 50.7 |
| cma_pca32_s0.25_96 | zero_stop | 48 | 16 | 0 | 37.7 | 408.6 | 50.7 |
| cma_pca32_s0.25_96 | patience | 4 | 19 | 0 | 73.1 | 756.4 | 92.7 |
| cma_hybrid_pca16_s0.25_draw1_96 | requested | 12 | 6 | 0 | 9.5 | 52.7 | 7.2 |
| cma_hybrid_pca16_s0.25_draw1_96 | zero_stop | 12 | 6 | 0 | 9.5 | 52.7 | 7.2 |
| cma_hybrid_pca16_s0.25_draw1_96 | requested | 48 | 17 | 0 | 42.6 | 191.4 | 15.8 |
| cma_hybrid_pca16_s0.25_draw1_96 | zero_stop | 48 | 17 | 0 | 42.6 | 191.4 | 15.8 |
| cma_hybrid_pca16_s0.25_draw1_96 | patience | 4 | 19 | 0 | 84.3 | 382.6 | 26.1 |
| variable_lazy | requested | 12 | 3 | 0 | 12.0 | 80.9 | 0.9 |
| variable_lazy | zero_stop | 12 | 3 | 0 | 12.0 | 80.9 | 0.9 |
| variable_lazy | requested | 48 | 14 | 0 | 48.0 | 202.6 | 3.0 |
| variable_lazy | zero_stop | 48 | 14 | 0 | 48.0 | 202.6 | 3.0 |
| variable_lazy | requested | 96 | 20 | 0 | 96.0 | 355.4 | 5.8 |
| variable_lazy | zero_stop | 96 | 20 | 0 | 96.0 | 355.4 | 5.8 |
| variable_lazy | requested | 192 | 23 | 0 | 191.9 | 673.7 | 11.2 |
| variable_lazy | zero_stop | 192 | 23 | 0 | 191.9 | 673.7 | 11.2 |
| variable_lazy | patience | 4 | 22 | 0 | 164.0 | 570.5 | 9.6 |
| variable_lazy | patience | 8 | 26 | 0 | 319.5 | 1118.0 | 18.2 |

### Deferred feasibility comparison — 30 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 | 0.987 |
| local_only | 384 | 24 | 0 | 374.2 | 2050.7 | 18.5 | 0.916 |
| local_only | 1536 | 27 | 0 | 1234.6 | 11061.3 | 71.8 | 0.773 |
| variable_explore | 96 | 17 | 0 | 96.0 | 313.4 | 5.2 | 0.982 |
| variable_explore | 384 | 25 | 0 | 384.0 | 1265.1 | 20.3 | 0.885 |
| variable_explore | 1536 | 30 | 4 | 1536.0 | 5387.2 | 78.9 | 0.695 |
| variable_surrogate | 96 | 20 | 0 | 96.0 | 399.5 | 6.6 | 0.958 |
| variable_surrogate | 384 | 28 | 0 | 384.0 | 1373.0 | 21.5 | 0.815 |
| variable_surrogate | 1536 | 30 | 8 | 1536.0 | 5725.6 | 80.5 | 0.492 |
| variable_lazy | 96 | 20 | 0 | 96.0 | 355.4 | 5.8 | 0.968 |
| variable_lazy | 384 | 25 | 0 | 383.9 | 1345.5 | 22.1 | 0.855 |
| variable_lazy | 1536 | 29 | 5 | 1535.3 | 5712.0 | 86.2 | 0.453 |

[All cost/quality points](lazy_comparison_budget_summary.csv), [Pareto set](lazy_comparison_frontier.csv), [summary](lazy_comparison_summary.csv), [first-hit counts and times](lazy_comparison_first_crossing.csv), [per-round audit](lazy_comparison_rounds.csv.gz), [every scored molecule](lazy_comparison_candidates.csv.gz), [paired budget tests](lazy_comparison_paired_budget.csv).

Non-dominated operating points across oracle calls, elapsed time and raw attempts (strict wins maximized):

| Policy | Rule | Budget/patience | Wins | Exact | Calls | Raw attempts | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| local_only | requested | 12 | 1 | 0 | 11.9 | 62.3 | 0.6 |
| local_only | zero_stop | 12 | 1 | 0 | 11.9 | 62.3 | 0.6 |
| local_only | requested | 24 | 6 | 0 | 23.9 | 115.4 | 1.1 |
| local_only | zero_stop | 24 | 6 | 0 | 23.9 | 115.4 | 1.1 |
| local_only | requested | 48 | 11 | 0 | 47.9 | 224.7 | 2.2 |
| local_only | zero_stop | 48 | 11 | 0 | 47.9 | 224.7 | 2.2 |
| local_only | requested | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 |
| local_only | zero_stop | 96 | 17 | 0 | 95.4 | 446.5 | 4.5 |
| local_only | requested | 192 | 21 | 0 | 190.2 | 918.3 | 9.1 |
| local_only | zero_stop | 192 | 21 | 0 | 190.2 | 918.3 | 9.1 |
| local_only | patience | 8 | 24 | 0 | 342.8 | 1816.3 | 16.7 |
| variable_explore | requested | 12 | 0 | 0 | 12.0 | 40.0 | 0.7 |
| variable_explore | zero_stop | 12 | 0 | 0 | 12.0 | 40.0 | 0.7 |
| variable_explore | requested | 24 | 3 | 0 | 24.0 | 79.0 | 1.4 |
| variable_explore | zero_stop | 24 | 3 | 0 | 24.0 | 79.0 | 1.4 |
| variable_explore | requested | 48 | 10 | 0 | 48.0 | 159.6 | 2.7 |
| variable_explore | zero_stop | 48 | 10 | 0 | 48.0 | 159.6 | 2.7 |
| variable_explore | requested | 96 | 17 | 0 | 96.0 | 313.4 | 5.2 |
| variable_explore | zero_stop | 96 | 17 | 0 | 96.0 | 313.4 | 5.2 |
| variable_explore | requested | 192 | 23 | 0 | 192.0 | 621.0 | 10.3 |
| variable_explore | zero_stop | 192 | 23 | 0 | 192.0 | 621.0 | 10.3 |
| variable_surrogate | requested | 24 | 8 | 0 | 24.0 | 162.2 | 2.6 |
| variable_surrogate | zero_stop | 24 | 8 | 0 | 24.0 | 162.2 | 2.6 |
| variable_surrogate | requested | 384 | 28 | 0 | 384.0 | 1373.0 | 21.5 |
| variable_surrogate | zero_stop | 384 | 28 | 0 | 384.0 | 1373.0 | 21.5 |
| variable_surrogate | patience | 16 | 29 | 0 | 700.4 | 2543.2 | 37.3 |
| variable_surrogate | patience | 32 | 30 | 6 | 1280.4 | 4713.7 | 67.0 |
| variable_lazy | requested | 12 | 3 | 0 | 12.0 | 80.9 | 0.9 |
| variable_lazy | zero_stop | 12 | 3 | 0 | 12.0 | 80.9 | 0.9 |
| variable_lazy | requested | 48 | 14 | 0 | 48.0 | 202.6 | 3.0 |
| variable_lazy | zero_stop | 48 | 14 | 0 | 48.0 | 202.6 | 3.0 |
| variable_lazy | requested | 96 | 20 | 0 | 96.0 | 355.4 | 5.8 |
| variable_lazy | zero_stop | 96 | 20 | 0 | 96.0 | 355.4 | 5.8 |
| variable_lazy | requested | 192 | 23 | 0 | 191.9 | 673.7 | 11.2 |
| variable_lazy | zero_stop | 192 | 23 | 0 | 191.9 | 673.7 | 11.2 |
| variable_lazy | patience | 4 | 22 | 0 | 164.0 | 570.5 | 9.6 |
| variable_lazy | patience | 8 | 26 | 0 | 319.5 | 1118.0 | 18.2 |

### Fresh disjoint original-pool targets — 20 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 96 | 14 | 0 | 95.8 | 461.4 | 6.6 | 0.955 |
| local_only | 384 | 17 | 0 | 373.4 | 2172.6 | 26.2 | 0.869 |
| local_only | 1536 | 18 | 0 | 1164.7 | 11709.8 | 95.3 | 0.806 |
| variable_surrogate | 96 | 13 | 0 | 96.0 | 421.8 | 6.8 | 0.918 |
| variable_surrogate | 384 | 17 | 0 | 384.0 | 1442.4 | 22.1 | 0.794 |
| variable_surrogate | 1536 | 19 | 0 | 1536.0 | 5627.8 | 81.1 | 0.617 |
| variable_lazy | 96 | 13 | 0 | 96.0 | 357.4 | 5.5 | 0.913 |
| variable_lazy | 384 | 18 | 0 | 383.9 | 1381.5 | 21.0 | 0.781 |
| variable_lazy | 1536 | 19 | 1 | 1535.5 | 5702.6 | 82.8 | 0.695 |
| hybrid_persistent | 96 | 13 | 0 | 91.7 | 340.6 | 16.5 | 0.966 |
| hybrid_persistent | 384 | 17 | 0 | 379.6 | 1368.5 | 31.8 | 0.878 |
| hybrid_persistent | 1536 | 20 | 1 | 1531.7 | 5695.9 | 90.7 | 0.689 |

[All cost/quality points](fresh_budget_summary.csv), [Pareto set](fresh_frontier.csv), [summary](fresh_summary.csv), [first-hit counts and times](fresh_first_crossing.csv), [per-round audit](fresh_rounds.csv.gz), [every scored molecule](fresh_candidates.csv.gz), [paired budget tests](fresh_paired_budget.csv).

Non-dominated operating points across oracle calls, elapsed time and raw attempts (strict wins maximized):

| Policy | Rule | Budget/patience | Wins | Exact | Calls | Raw attempts | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| local_only | requested | 12 | 1 | 0 | 12.0 | 60.6 | 0.8 |
| local_only | zero_stop | 12 | 1 | 0 | 12.0 | 60.6 | 0.8 |
| local_only | requested | 48 | 11 | 0 | 48.0 | 227.6 | 3.3 |
| local_only | zero_stop | 48 | 11 | 0 | 48.0 | 227.6 | 3.3 |
| local_only | requested | 96 | 14 | 0 | 95.8 | 461.4 | 6.6 |
| local_only | zero_stop | 96 | 14 | 0 | 95.8 | 461.4 | 6.6 |
| local_only | requested | 192 | 16 | 0 | 189.3 | 991.4 | 13.1 |
| local_only | zero_stop | 192 | 16 | 0 | 189.3 | 991.4 | 13.1 |
| local_only | patience | 4 | 15 | 0 | 171.3 | 822.8 | 11.7 |
| local_only | patience | 8 | 17 | 0 | 369.1 | 2105.4 | 26.0 |
| variable_surrogate | requested | 12 | 7 | 0 | 12.0 | 115.5 | 1.9 |
| variable_surrogate | zero_stop | 12 | 7 | 0 | 12.0 | 115.5 | 1.9 |
| variable_surrogate | requested | 24 | 9 | 0 | 24.0 | 171.4 | 2.8 |
| variable_surrogate | zero_stop | 24 | 9 | 0 | 24.0 | 171.4 | 2.8 |
| variable_lazy | requested | 12 | 6 | 0 | 12.0 | 82.1 | 0.8 |
| variable_lazy | zero_stop | 12 | 6 | 0 | 12.0 | 82.1 | 0.8 |
| variable_lazy | requested | 24 | 7 | 0 | 24.0 | 122.1 | 1.5 |
| variable_lazy | zero_stop | 24 | 7 | 0 | 24.0 | 122.1 | 1.5 |
| variable_lazy | requested | 48 | 10 | 0 | 48.0 | 198.8 | 2.9 |
| variable_lazy | zero_stop | 48 | 10 | 0 | 48.0 | 198.8 | 2.9 |
| variable_lazy | requested | 96 | 13 | 0 | 96.0 | 357.4 | 5.5 |
| variable_lazy | zero_stop | 96 | 13 | 0 | 96.0 | 357.4 | 5.5 |
| variable_lazy | patience | 4 | 15 | 0 | 179.4 | 652.7 | 10.0 |
| variable_lazy | patience | 8 | 18 | 0 | 371.4 | 1336.8 | 20.1 |
| hybrid_persistent | requested | 12 | 2 | 0 | 10.0 | 50.5 | 5.8 |
| hybrid_persistent | zero_stop | 12 | 2 | 0 | 10.0 | 50.5 | 5.8 |
| hybrid_persistent | requested | 96 | 13 | 0 | 91.7 | 340.6 | 16.5 |
| hybrid_persistent | zero_stop | 96 | 13 | 0 | 91.7 | 340.6 | 16.5 |
| hybrid_persistent | requested | 192 | 16 | 0 | 187.7 | 661.0 | 21.5 |
| hybrid_persistent | zero_stop | 192 | 16 | 0 | 187.7 | 661.0 | 21.5 |
| hybrid_persistent | requested | 768 | 19 | 0 | 763.6 | 2753.5 | 51.7 |
| hybrid_persistent | zero_stop | 768 | 19 | 0 | 763.6 | 2753.5 | 51.7 |
| hybrid_persistent | zero_stop | 1536 | 20 | 1 | 1525.7 | 5663.2 | 90.4 |
| hybrid_persistent | patience | 8 | 17 | 0 | 308.2 | 1105.5 | 27.7 |

### Independent larger haystack — 10 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 96 | 3 | 0 | 95.4 | 490.2 | 6.7 | 1.069 |
| local_only | 384 | 5 | 0 | 369.7 | 2327.0 | 27.1 | 1.003 |
| local_only | 1536 | 8 | 0 | 1138.4 | 12185.6 | 97.5 | 0.735 |
| variable_surrogate | 96 | 4 | 0 | 96.0 | 405.0 | 6.7 | 1.091 |
| variable_surrogate | 384 | 6 | 0 | 384.0 | 1441.1 | 21.3 | 0.904 |
| variable_surrogate | 1536 | 10 | 1 | 1536.0 | 5833.0 | 77.7 | 0.537 |
| variable_lazy | 96 | 4 | 0 | 96.0 | 353.7 | 5.6 | 1.080 |
| variable_lazy | 384 | 6 | 1 | 383.4 | 1375.1 | 21.2 | 0.887 |
| variable_lazy | 1536 | 9 | 4 | 1530.9 | 6166.1 | 82.0 | 0.444 |
| cma_pca16_s0.25_96 | 96 | 4 | 0 | 81.9 | 802.6 | 100.9 | 1.098 |
| cma_pca16_s0.25_96 | 384 | 4 | 0 | 81.9 | 802.6 | 100.9 | 1.098 |
| cma_pca16_s0.25_96 | 1536 | 4 | 0 | 81.9 | 802.6 | 100.9 | 1.098 |
| cma_pca32_s0.25_96 | 96 | 3 | 0 | 83.3 | 799.6 | 98.5 | 1.176 |
| cma_pca32_s0.25_96 | 384 | 3 | 0 | 83.3 | 799.6 | 98.5 | 1.176 |
| cma_pca32_s0.25_96 | 1536 | 3 | 0 | 83.3 | 799.6 | 98.5 | 1.176 |

[All cost/quality points](large_budget_summary.csv), [Pareto set](large_frontier.csv), [summary](large_summary.csv), [first-hit counts and times](large_first_crossing.csv), [per-round audit](large_rounds.csv.gz), [every scored molecule](large_candidates.csv.gz), [paired budget tests](large_paired_budget.csv).

Non-dominated operating points across oracle calls, elapsed time and raw attempts (strict wins maximized):

| Policy | Rule | Budget/patience | Wins | Exact | Calls | Raw attempts | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| local_only | requested | 12 | 0 | 0 | 12.0 | 60.2 | 0.9 |
| local_only | zero_stop | 12 | 0 | 0 | 12.0 | 60.2 | 0.9 |
| local_only | requested | 96 | 3 | 0 | 95.4 | 490.2 | 6.7 |
| local_only | zero_stop | 96 | 3 | 0 | 95.4 | 490.2 | 6.7 |
| local_only | patience | 8 | 6 | 0 | 290.0 | 1797.2 | 21.8 |
| variable_surrogate | requested | 24 | 2 | 0 | 24.0 | 166.2 | 2.7 |
| variable_surrogate | zero_stop | 24 | 2 | 0 | 24.0 | 166.2 | 2.7 |
| variable_surrogate | zero_stop | 1536 | 10 | 1 | 1522.8 | 5772.9 | 77.1 |
| variable_surrogate | patience | 8 | 6 | 0 | 344.4 | 1320.2 | 19.4 |
| variable_surrogate | patience | 16 | 7 | 0 | 548.4 | 2072.3 | 29.5 |
| variable_surrogate | patience | 32 | 8 | 0 | 928.8 | 3520.1 | 48.2 |
| variable_lazy | requested | 12 | 1 | 0 | 12.0 | 82.1 | 0.8 |
| variable_lazy | zero_stop | 12 | 1 | 0 | 12.0 | 82.1 | 0.8 |
| variable_lazy | requested | 96 | 4 | 0 | 96.0 | 353.7 | 5.6 |
| variable_lazy | zero_stop | 96 | 4 | 0 | 96.0 | 353.7 | 5.6 |
| variable_lazy | zero_stop | 384 | 6 | 1 | 360.0 | 1202.9 | 19.6 |
| variable_lazy | zero_stop | 1536 | 9 | 4 | 1321.0 | 4674.2 | 68.7 |
| variable_lazy | patience | 4 | 5 | 1 | 151.2 | 553.9 | 8.6 |
| variable_lazy | patience | 16 | 7 | 1 | 564.7 | 1950.4 | 29.6 |
| cma_pca16_s0.25_96 | requested | 12 | 2 | 0 | 9.3 | 101.8 | 13.0 |
| cma_pca16_s0.25_96 | zero_stop | 12 | 2 | 0 | 9.3 | 101.8 | 13.0 |
| cma_pca16_s0.25_96 | requested | 24 | 3 | 0 | 19.3 | 202.2 | 25.6 |
| cma_pca16_s0.25_96 | zero_stop | 24 | 3 | 0 | 19.3 | 202.2 | 25.6 |
| cma_pca16_s0.25_96 | patience | 4 | 4 | 0 | 70.8 | 703.8 | 83.9 |
| cma_pca32_s0.25_96 | requested | 12 | 0 | 0 | 9.5 | 102.2 | 12.6 |
| cma_pca32_s0.25_96 | zero_stop | 12 | 0 | 0 | 9.5 | 102.2 | 12.6 |

### Extended budget and exact recovery — 12 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| variable_surrogate | 96 | 8 | 0 | 96.0 | 393.9 | 6.3 | 0.964 |
| variable_surrogate | 384 | 12 | 0 | 384.0 | 1371.3 | 20.3 | 0.761 |
| variable_surrogate | 1536 | 12 | 4 | 1536.0 | 5975.2 | 72.3 | 0.450 |
| variable_surrogate | 3072 | 12 | 8 | 3060.2 | 13772.8 | 144.1 | 0.000 |
| variable_lazy | 96 | 8 | 0 | 96.0 | 352.8 | 5.1 | 0.957 |
| variable_lazy | 384 | 10 | 0 | 384.0 | 1345.2 | 18.9 | 0.862 |
| variable_lazy | 1536 | 12 | 3 | 1535.9 | 5666.9 | 71.4 | 0.473 |
| variable_lazy | 3072 | 12 | 6 | 3065.0 | 12594.3 | 141.5 | 0.164 |

[All cost/quality points](extended_budget_summary.csv), [Pareto set](extended_frontier.csv), [summary](extended_summary.csv), [first-hit counts and times](extended_first_crossing.csv), [per-round audit](extended_rounds.csv.gz), [every scored molecule](extended_candidates.csv.gz), [paired budget tests](extended_paired_budget.csv).

Non-dominated operating points across oracle calls, elapsed time and raw attempts (strict wins maximized):

| Policy | Rule | Budget/patience | Wins | Exact | Calls | Raw attempts | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| variable_surrogate | requested | 24 | 2 | 0 | 24.0 | 158.2 | 2.5 |
| variable_surrogate | zero_stop | 24 | 2 | 0 | 24.0 | 158.2 | 2.5 |
| variable_surrogate | requested | 384 | 12 | 0 | 384.0 | 1371.3 | 20.3 |
| variable_surrogate | zero_stop | 384 | 12 | 0 | 384.0 | 1371.3 | 20.3 |
| variable_lazy | requested | 12 | 1 | 0 | 12.0 | 76.6 | 0.7 |
| variable_lazy | zero_stop | 12 | 1 | 0 | 12.0 | 76.6 | 0.7 |
| variable_lazy | requested | 48 | 6 | 0 | 48.0 | 194.9 | 2.6 |
| variable_lazy | zero_stop | 48 | 6 | 0 | 48.0 | 194.9 | 2.6 |
| variable_lazy | requested | 96 | 8 | 0 | 96.0 | 352.8 | 5.1 |
| variable_lazy | zero_stop | 96 | 8 | 0 | 96.0 | 352.8 | 5.1 |
| variable_lazy | patience | 4 | 9 | 0 | 159.0 | 556.7 | 8.3 |
| variable_lazy | patience | 8 | 11 | 0 | 327.0 | 1128.1 | 16.6 |

### Screening-width sensitivity — 12 needles

| Policy | Requested cap | Wins | Exact recoveries | Mean actual oracle calls | Mean raw attempts | Mean seconds | Median best/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 96 | 7 | 0 | 95.5 | 451.8 | 4.3 | 0.987 |
| local_only | 384 | 10 | 0 | 376.7 | 2077.2 | 17.5 | 0.937 |
| local_only | 1536 | 12 | 0 | 1242.8 | 11325.2 | 67.2 | 0.788 |
| variable_surrogate | 96 | 8 | 0 | 96.0 | 393.9 | 6.3 | 0.964 |
| variable_surrogate | 384 | 12 | 0 | 384.0 | 1371.3 | 20.7 | 0.761 |
| variable_surrogate | 1536 | 12 | 4 | 1536.0 | 5975.2 | 77.6 | 0.450 |
| variable_lazy | 96 | 8 | 0 | 96.0 | 352.8 | 5.8 | 0.957 |
| variable_lazy | 384 | 10 | 0 | 384.0 | 1345.2 | 21.8 | 0.862 |
| variable_lazy | 1536 | 12 | 3 | 1535.9 | 5666.9 | 82.9 | 0.473 |
| variable_lazy_wide | 96 | 7 | 0 | 96.0 | 432.5 | 6.3 | 0.974 |
| variable_lazy_wide | 384 | 11 | 0 | 384.0 | 1355.2 | 23.6 | 0.867 |
| variable_lazy_wide | 1536 | 11 | 0 | 384.0 | 1355.2 | 23.6 | 0.867 |
| fixed_surrogate | 96 | 8 | 0 | 96.0 | 537.0 | 8.2 | 0.962 |
| fixed_surrogate | 384 | 10 | 0 | 384.0 | 1897.6 | 28.1 | 0.851 |
| fixed_surrogate | 1536 | 10 | 0 | 384.0 | 1897.6 | 28.1 | 0.851 |

[All cost/quality points](screening_budget_summary.csv), [Pareto set](screening_frontier.csv), [summary](screening_summary.csv), [first-hit counts and times](screening_first_crossing.csv), [per-round audit](screening_rounds.csv.gz), [every scored molecule](screening_candidates.csv.gz), [paired budget tests](screening_paired_budget.csv).

## Findings and recommended operating points

**The frontier moves materially:** the oracle-ranked variable-structure search at 384 requested slots achieves 28/30 strict wins, 0 exact, 384 mean queries, 21.5 s, compared with 27/30 strict wins, 0 exact, 1235 mean queries, 71.8 s for the original edit search at its full 1,536-slot budget. This dominates the original full-budget operating point on strict wins, actual oracle calls, raw proposals, and observed time. Timing is concurrent and descriptive. At matched 384 actual queries, the 4 additional successes and no losses give a nominal two-sided paired sign-test p=0.125; the empirical frontier moves, but this small panel is not definitive statistical superiority.

| Operating point | Strict wins | Exact | Mean actual queries | Mean raw attempts | Seconds |
|---|---:|---:|---:|---:|---:|
| Original local, 96 | 17/30 | 0 | 95 | 447 | 4.5 |
| Original local, 384 | 24/30 | 0 | 374 | 2051 | 18.5 |
| Original local, full | 27/30 | 0 | 1235 | 11061 | 71.8 |
| Oracle-ranked, 96 | 20/30 | 0 | 96 | 400 | 6.6 |
| Oracle-ranked, 384 | 28/30 | 0 | 384 | 1373 | 21.5 |
| Oracle-ranked, 768 | 29/30 | 1 | 768 | 2720 | 41.2 |
| Variable structure without ranker | 30/30 | 4 | 1536 | 5387 | 78.9 |
| Oracle-ranked, full | 30/30 | 8 | 1536 | 5726 | 80.5 |
| Oracle-ranked, stop at observed zero | 30/30 | 8 | 1438 | 5221 | 75.2 |
| Oracle-ranked, 32-block patience | 30/30 | 6 | 1280 | 4714 | 67.0 |

The fixed-inventory search cannot change atom composition, bond count or molecular size; it exhausts neighborhoods and never obtained an exact identity on the 30 targets. In these 30 needles, the true atom-type multiset and bond count were absent from every visible seed, so exact identity was unreachable by fixed-inventory edits. Variable ranked search found the true inventory for 20/30 targets and the exact graph for 8/30; it explored a mean of 304 distinct atom/bond inventories, compared with 3 for the original local policy. Generic variable-inventory edits remove that limitation. The linear oracle surrogate helps prioritize graph candidates using actual accumulated oracle observations; it does not see the target or its embedding. Exact recovery remains much harder than merely beating the removed-neighbor threshold. Deferred feasibility economizes on some gate checks but adds encodings of candidates that may ultimately be rejected; it did not clearly improve the primary frontier. Neural-seeded hybrids were more expensive than local rank-guided search on this task.

The 32-block observed-score patience rule trades away two exact recoveries while retaining all 30 strict wins retrospectively. For an exact-recovery objective, stopping at observed numerical zero is preferable to short patience. The hidden threshold is used only for reporting, never as a stopping criterion.

### Additional paired panels

- **Fresh original-pool targets** (20/20 planned, all completed paired targets retained):
  - local_only: 18/20 strict wins, 0 exact, 1165 mean queries, 95.3 s.
  - variable_surrogate: 19/20 strict wins, 0 exact, 1536 mean queries, 81.1 s.
  - variable_lazy: 19/20 strict wins, 1 exact, 1536 mean queries, 82.8 s.
  - hybrid_persistent: 20/20 strict wins, 1 exact, 1532 mean queries, 90.7 s.
- **Larger 1,000-molecule haystack** (10/10 planned, all completed paired targets retained):
  - local_only: 8/10 strict wins, 0 exact, 1138 mean queries, 97.5 s.
  - variable_surrogate: 10/10 strict wins, 1 exact, 1536 mean queries, 77.7 s.
  - variable_lazy: 9/10 strict wins, 4 exact, 1531 mean queries, 82.0 s.
- **Higher-budget subset of the first original-pool needles** (12/12 planned, all completed paired targets retained):
  - variable_surrogate: 12/12 strict wins, 8 exact, 3060 mean queries, 144.1 s.
    At 1,536 in these same trajectories: 12/12 strict wins, 4 exact, 1536 mean queries, 72.3 s.
  - variable_lazy: 12/12 strict wins, 6 exact, 3065 mean queries, 141.5 s.
    At 1,536 in these same trajectories: 12/12 strict wins, 3 exact, 1536 mean queries, 71.4 s.
- **Screening sensitivity** (12/12 planned, all completed paired targets retained):
  - local_only: 10/12 strict wins, 0 exact, 377 mean queries, 17.5 s.
  - fixed_surrogate: 10/12 strict wins, 0 exact, 384 mean queries, 28.1 s.
  - variable_surrogate: 12/12 strict wins, 0 exact, 384 mean queries, 20.7 s.
  - variable_lazy: 10/12 strict wins, 0 exact, 384 mean queries, 21.8 s.
  - variable_lazy_wide: 11/12 strict wins, 0 exact, 384 mean queries, 23.6 s.

Increasing the screening pool or deferring the Boolean gate is not an automatic improvement: ranking itself requires vectorization and the reserve can already reuse work. The 24- and 48-slot batch controls and alternative acquisition/restart policies used only the five development needles; their estimates are exploratory, not evidence to replace the main policy.

### Fixed equal-budget portfolios (retrospective)
The following are preallocated equal splits over two independent measured trajectories, summing all oracle calls, attempts and elapsed time (even cross-policy duplicates). They are not a new shared-cache execution. No per-target routing is used.

| Policies | Total requested slots | Wins | Exact | Mean calls | Seconds |
|---|---:|---:|---:|---:|---:|
| variable_surrogate+variable_explore | 1536 | 30/30 | 1 | 1536 | 81.4 |
| variable_surrogate+variable_explore | 3072 | 30/30 | 9 | 3072 | 159.4 |
| variable_surrogate+variable_lazy | 1536 | 29/30 | 2 | 1536 | 84.7 |
| variable_surrogate+variable_lazy | 3072 | 30/30 | 12 | 3071 | 166.7 |
| variable_surrogate+hybrid_persistent | 1536 | 29/30 | 2 | 1531 | 94.9 |
| variable_surrogate+hybrid_persistent | 3072 | 30/30 | 10 | 3067 | 174.4 |

[All fixed-split results](confirmation_portfolio_summary.csv). An equal split at 1,536 is generally worse for exact recovery than a single uninterrupted ranked trajectory. The larger split budget is useful as a diversity comparison, rather than a claim of superiority to a single equally long run.

Extended runs reproduced the earlier first 1,536 candidate identities in 23/24 trajectories; any differences would prevent treating the earlier run as their exact prefix. The extended table itself always uses prefixes of the extended trajectories.

Completed new executions (including any unmatched executions at cutoff, excluding reused notebook-07 records): **433 independent policy/needle runs, 651,672 actual oracle-scored molecules and 2,992,178 raw proposals**. Molecule identities are unique within a run, not necessarily across policies. Paired result tables use complete matched targets, as indicated above.

[Reproduction manifest](run_configurations.json): serialized policy and search settings, seeds and target indices for every completed new run.

**Recommendation:** start with ranked variable-structure search and 384 slots for economical strict-neighbor improvement; use 1,536 and observed-zero stopping when exact graph recovery matters. A larger budget is justified if exact reconstruction is the objective and oracle queries are affordable. These are finite held-out benchmark results, not a guarantee for other molecular regions or a general biological oracle.
