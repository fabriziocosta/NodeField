# PCA-constrained CMA-ES for needle search

See [notebook 07](../../../../notebooks/archive/molecular/07_pca_cma_needle_search.ipynb) for executable settings and rendered results. This experiment follows the [original needle benchmark](../needle_search/README.md). It changes the conditioning search, not the trained NodeField.

## Protocol

- Checkpoint: ZINC molecular-memory run 20261225T013706-48e207, SHA256 5d4ab7eee75c04f2e80ed77937364f563f657b45fd006d573288ab7a2d3bdd54. The generator was fitted on 13,722 training molecules with 10–18 heavy atoms; held-out molecules have disjoint scaffolds.
- Fit 64 randomized PCA components on all 13,722 **training-only** raw NSPPK descriptors (2,048 dimensions), using seed 914. Reuse the same fitted directions for all 8/16/32/64 comparisons. No validation or test descriptor is used to fit PCA.
- For each test needle, rank other test molecules by the simulated cosine-distance oracle, remove the closest 5 of 20, and initialize at the rounded mean of the remaining 15. The hidden needle and removed molecules are not supplied to the optimizer. Initial neighbor retrieval is benchmark setup, not adaptive-query spending.
- Each ordinary search has 12 requested unique molecular samples per generation, eight generations, ten raw proposals per slot: at most 96 unique oracle calls and 960 raw proposal attempts. Every synthesized graph must pass chemical validity, the fitted Boolean feasibility estimator and global canonical graph deduplication, including against all visible seed graphs. A failed slot has no scalar fitness. The default generator starts with eight raw proposals per slot (retries up to the ten-proposal cap), and ranks surplus accepted graphs using its usual descriptor scorer against their *own proposed condition*; it does not query the hidden target during this ranking. The single-draw and two-draw ablations use smaller raw batches, retaining the same cap and oracle budget.
- Success is strictly smaller actual raw NSPPK cosine distance than the closest withheld neighbor. In particular, merely beating the visible seeds or producing a virtual vector closer to the target does not count. Exact recovery is a separate canonical non-isomeric SMILES check.

The five development targets are sampled without replacement with seed 914; the 30 confirmation targets use seed 271828, excluding the development targets, on the same original 100-molecule held-out pool as notebook 06. The 1,000-molecule expansion uses seed 202712 and targets outside both the original 100 and the prior notebook's large-pool cohort. The simplex and dimension-matched 32-dimensional controls use the first twelve predetermined confirmation targets. Single-draw and hybrid confirmation use all thirty. The exact test index and per-trial seed are saved in every summary table.

## Continuous search

Let q0 be the rounded average raw descriptor; V contains the first d orthonormal PCA directions and s their training standard deviations. A proposed coordinate z gives q = q0 + Vᵀ(s ⊙ z). The residual of the anchor outside the PCA subspace is retained exactly (up to floating-point roundoff). Nonnegative feature counts, integer N/E and the training size/edge range are repaired before generation, without pretending that the repaired vector is a valid molecular graph.

Positive-weight rank-mu CMA-ES with cumulative step-size adaptation follows [Hansen's tutorial](https://arxiv.org/abs/1604.00772). It uses a seeded Gaussian, starts at z=0 and nominal scale 0.25 training standard deviations, and adapts the mean, covariance and scale only using actual graph oracle scores. Updates with fewer than two finite observations are skipped; scale is bounded between 1/20 and 5 times its initial value to avoid extreme generator requests. The optional visible-neighbor covariance is shrunk 50% toward identity and trace-normalized to match the initial isotropic variance. Repeated-point runs allocate two unique graph slots to each conditioning point, aggregate available actual scores by their minimum, and retain the same maximum external-query budget.

Controls:
- Random PCA: same initial Gaussian as CMA-ES, no adaptation.
- Greedy PCA: move the center to the best proposed coordinate found so far, upon improvement, retaining fixed isotropic covariance and scale.
- Rank-mean ES: recombine the best half by the same log-rank weights, but keep covariance and scale fixed.
- Fixed population: same batched population generation as CMA-ES, no change in the initial centroid.
- Original fixed, adaptive, local-only and hybrid-stall controls use the prior notebook's exact model, needle indices and search settings. The original fixed search has a round-wide attempt cap, while fixed population has separate slot caps; compare both.
- Local-only: mutate observed graphs with generic typed-edge changes, not NodeField. It is a strong control and preserves atom inventory.
- CMA hybrid: perform two genuine CMA generations, then edit the closest actual molecules until a local round fails to improve. Resume the learned continuous search distribution on stagnation. The same external-query and raw-attempt caps apply; the hidden threshold is never a stopping rule.
- Nelder–Mead: start with a seeded regular simplex of d+1 points (d=4 or 8), then perform conventional reflection, expansion, contraction and shrink moves. Initial and shrink vertices are batched; other moves are sequential. Compare against CMA-ES and random PCA with the same one-raw-draw sampling policy. For plotting, group its requested slots into the same twelve-slot budget blocks, not simplex iterations.

The larger-pool panel originally queues 20 fresh predetermined targets; for the one-hour time budget, evaluate the first 10 as the matched primary larger-pool comparison, excluding later partially run targets without selecting on scores.

The coordinate diagnostics (where saved) compare the *proposed* displacement with the realized graph descriptor projected in the same training PCA chart, using cosine alignment and norm of the difference. They are post-hoc properties of scored graphs, not extra oracle calls.

All code lives under src/nodefield: the PCA chart and optimizers are domain-independent, the molecular raw count/validity adapter stays separate, and NodeField.generate_population_samples batches multiple condition slots with bounded attempts and shared deduplication.

## Geometry is not molecular recovery

Training variance captured by 8, 16, 32 and 64 directions is 39.05%, 44.27%, 49.12% and 54.66%. Post-hoc geometry uses the actual hidden descriptor **only after search**, never in optimization. The unconstrained affine optimum is a numerical reference, not necessarily even an admissible condition vector.

| Pool / 100 preselected needles | PCA d | Initial virtual wins | Ideal affine virtual wins | Median target displacement energy in chart |
|---|---:|---:|---:|---:|
| 100 | 8 | 93 | 97 | 22.8% |
| 100 | 16 | 93 | 98 | 28.5% |
| 100 | 32 | 93 | 98 | 33.9% |
| 100 | 64 | 93 | 98 | 41.5% |
| 1,000 | 8 | 85 | 88 | 12.0% |
| 1,000 | 16 | 85 | 89 | 16.1% |
| 1,000 | 32 | 85 | 92 | 22.8% |
| 1,000 | 64 | 85 | 96 | 29.8% |

The test uses all 100 original needles and a separate seeded sample of 100 indices outside those original 100 for the 1,000-molecule pool. This is a virtual-only diagnostic. See geometry.csv.


## Measured graph synthesis

All comparisons below use fully paired trials, and exhausted searches remain in the denominator. See the CSVs for every actual scored candidate, raw attempt count, per-round trajectory and strict success flag. Previous fixed/adaptive/local/hybrid confirmation controls are replayed from notebook 06, with identical model, target indices, and configuration. Timing was measured under concurrent workloads; raw proposal count is the more reliable computational comparison.

### Five development needles: PCA dimension and scale (5 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca8_s0.25 | 4 | 4 | 1 | 0.854 | 85.8 | 793.6 | 21.0 | 0 | 0 |
| cma_pca16_s0.25 | 4 | 4 | 1 | 0.906 | 80.2 | 804.4 | 20.4 | 0 | 0 |
| cma_pca32_s0.25 | 4 | 4 | 0 | 0.909 | 79.8 | 806.8 | 25.6 | 0 | 0 |
| cma_pca64_s0.25 | 4 | 4 | 1 | 0.874 | 79.8 | 805.2 | 28.6 | 0 | 0 |
| random_pca16_s0.25 | 4 | 3 | 1 | 0.885 | 80.0 | 804.0 | 23.0 | 0 | 0 |
| greedy_pca16_s0.25 | 3 | 3 | 0 | 0.885 | 76.2 | 814.4 | 23.2 | 0 | 0 |
| fixed_population | 3 | 3 | 0 | 0.847 | 83.0 | 805.6 | 1.0 | 0 | 0 |
| cma_pca16_s0.1 | 4 | 3 | 1 | 0.874 | 88.8 | 785.6 | 6.8 | 0 | 0 |
| cma_pca16_s0.5 | 4 | 4 | 0 | 0.881 | 76.4 | 814.4 | 41.2 | 0 | 0 |

The mean common prefix within each paired trial was 71.8 actual oracle calls. Numerical tables: [development_summary.csv](development_summary.csv), [development_rounds.csv](development_rounds.csv), [development_candidates.csv](development_candidates.csv), [development_matched.csv](development_matched.csv), [development_pairwise.csv](development_pairwise.csv).

### Sensitivity: covariance, generation count, and repeated points (5 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean_es_pca16_s0.25 | 4 | 4 | 1 | 0.940 | 82.8 | 799.6 | 26.8 | 0 | 0 |
| cma_pca16_s0.25_r2_best | 4 | 3 | 1 | 0.871 | 87.8 | 792.0 | 14.8 | 0 | 0 |
| cma_pca16_s0.25_visible | 3 | 3 | 1 | 0.863 | 84.2 | 794.4 | 21.0 | 0 | 0 |
| cma_pca16_s0.25_p6g16 | 3 | 3 | 0 | 0.901 | 81.6 | 802.0 | 25.6 | 0 | 0 |
| cma_pca16_s0.25 | 4 | 4 | 1 | 0.906 | 80.2 | 804.4 | 20.4 | 0 | 0 |
| random_pca16_s0.25 | 4 | 3 | 1 | 0.885 | 80.0 | 804.0 | 23.0 | 0 | 0 |
| greedy_pca16_s0.25 | 3 | 3 | 0 | 0.885 | 76.2 | 814.4 | 23.2 | 0 | 0 |
| fixed_population | 3 | 3 | 0 | 0.847 | 83.0 | 805.6 | 1.0 | 0 | 0 |

The mean common prefix within each paired trial was 74.4 actual oracle calls. Numerical tables: [sensitivity_summary.csv](sensitivity_summary.csv), [sensitivity_rounds.csv](sensitivity_rounds.csv), [sensitivity_candidates.csv](sensitivity_candidates.csv), [sensitivity_matched.csv](sensitivity_matched.csv), [sensitivity_pairwise.csv](sensitivity_pairwise.csv).

### Original 100-molecule pool: paired confirmation (30 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca8_s0.25 | 16 | 13 | 9 | 0.972 | 78.8 | 808.7 | 19.1 | 4 | 0 |
| cma_pca16_s0.25 | 16 | 14 | 9 | 0.971 | 78.8 | 808.5 | 19.3 | 5 | 0 |
| cma_pca32_s0.25 | 19 | 18 | 13 | 0.961 | 78.1 | 810.9 | 20.9 | 5 | 0 |
| cma_pca64_s0.25 | 17 | 15 | 13 | 0.987 | 76.1 | 814.1 | 22.1 | 3 | 0 |
| random_pca16_s0.25 | 12 | 10 | 5 | 1.021 | 74.6 | 817.4 | 20.4 | 2 | 0 |
| greedy_pca16_s0.25 | 15 | 14 | 8 | 0.990 | 73.5 | 818.3 | 22.1 | 4 | 0 |
| fixed_population | 11 | 10 | 5 | 1.035 | 72.4 | 824.1 | 1.0 | 0 | 0 |
| adaptive | 9 | 9 | 5 | 1.068 | 80.5 | 657.3 | 1.6 | 0 | 0 |
| fixed | 14 | 12 | 10 | 1.025 | 80.5 | 697.9 | 1.0 | 0 | 0 |
| local_only | 17 | 13 | 16 | 0.987 | 95.4 | 446.5 | 3.0 | 0 | 0 |
| hybrid_stall | 17 | 12 | 13 | 0.992 | 91.7 | 487.7 | 1.7 | 0 | 0 |

The mean common prefix within each paired trial was 59.8 actual oracle calls. Numerical tables: [confirmation_summary.csv](confirmation_summary.csv), [confirmation_rounds.csv](confirmation_rounds.csv), [confirmation_candidates.csv](confirmation_candidates.csv), [confirmation_matched.csv](confirmation_matched.csv), [confirmation_pairwise.csv](confirmation_pairwise.csv).

Pairwise common-prefix strict wins (the common budget is recalculated separately for each pair):

| Strategy | Reference | Wins | Reference wins | Exclusive wins | Exclusive reference wins | Mean common calls | Paired nominal p |
|---|---|---:|---:|---:|---:|---:|---:|
| cma_pca8_s0.25 | fixed_population | 13 | 11 | 6 | 4 | 67.8 | 0.754 |
| cma_pca16_s0.25 | fixed_population | 14 | 11 | 7 | 4 | 68.2 | 0.549 |
| cma_pca32_s0.25 | fixed_population | 18 | 11 | 10 | 3 | 67.9 | 0.092 |
| cma_pca64_s0.25 | fixed_population | 15 | 11 | 8 | 4 | 65.4 | 0.388 |
| cma_pca8_s0.25 | local_only | 16 | 14 | 6 | 4 | 78.8 | 0.754 |
| cma_pca16_s0.25 | local_only | 16 | 14 | 6 | 4 | 78.8 | 0.754 |
| cma_pca32_s0.25 | local_only | 19 | 15 | 8 | 4 | 78.1 | 0.388 |
| cma_pca64_s0.25 | local_only | 17 | 14 | 6 | 3 | 76.1 | 0.508 |
| cma_pca8_s0.25 | random_pca16_s0.25 | 16 | 12 | 5 | 1 | 72.8 | 0.219 |
| cma_pca16_s0.25 | random_pca16_s0.25 | 16 | 12 | 5 | 1 | 73.3 | 0.219 |
| cma_pca32_s0.25 | random_pca16_s0.25 | 19 | 12 | 8 | 1 | 73.5 | 0.039 |
| cma_pca64_s0.25 | random_pca16_s0.25 | 17 | 12 | 5 | 0 | 71.6 | 0.062 |

The exact binomial test uses only discordant needle outcomes; nominal p-values are descriptive and not corrected for multiple comparisons.

### Fresh targets in a 1,000-molecule haystack (10 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca16_s0.25 | 4 | 4 | 2 | 1.098 | 81.9 | 802.6 | 16.8 | 1 | 0 |
| cma_pca32_s0.25 | 3 | 2 | 3 | 1.176 | 83.3 | 799.6 | 16.5 | 1 | 0 |
| random_pca16_s0.25 | 3 | 3 | 1 | 1.174 | 78.0 | 810.2 | 17.2 | 1 | 0 |
| greedy_pca16_s0.25 | 3 | 3 | 1 | 1.112 | 74.9 | 814.4 | 17.8 | 1 | 0 |
| fixed_population | 3 | 3 | 2 | 1.207 | 86.2 | 795.6 | 1.0 | 0 | 0 |
| mean_es_pca16_s0.25 | 2 | 2 | 0 | 1.114 | 80.7 | 803.2 | 17.8 | 1 | 0 |
| cma_pca16_s0.25_visible | 3 | 3 | 2 | 1.120 | 83.1 | 799.2 | 15.7 | 1 | 0 |
| local_only | 3 | 2 | 3 | 1.069 | 95.4 | 490.2 | 2.8 | 0 | 0 |

The mean common prefix within each paired trial was 68.9 actual oracle calls. Numerical tables: [large_summary.csv](large_summary.csv), [large_rounds.csv](large_rounds.csv), [large_candidates.csv](large_candidates.csv), [large_matched.csv](large_matched.csv), [large_pairwise.csv](large_pairwise.csv).

Pairwise common-prefix strict wins (the common budget is recalculated separately for each pair):

| Strategy | Reference | Wins | Reference wins | Exclusive wins | Exclusive reference wins | Mean common calls | Paired nominal p |
|---|---|---:|---:|---:|---:|---:|---:|
| cma_pca16_s0.25 | local_only | 4 | 3 | 1 | 0 | 81.6 | 1.000 |
| cma_pca32_s0.25 | local_only | 3 | 3 | 0 | 0 | 83.0 | 1.000 |
| mean_es_pca16_s0.25 | local_only | 2 | 3 | 1 | 2 | 80.4 | 1.000 |
| cma_pca16_s0.25_visible | local_only | 3 | 3 | 1 | 1 | 82.8 | 1.000 |
| cma_pca16_s0.25 | random_pca16_s0.25 | 4 | 3 | 1 | 0 | 77.3 | 1.000 |
| cma_pca32_s0.25 | random_pca16_s0.25 | 3 | 3 | 1 | 1 | 77.9 | 1.000 |
| mean_es_pca16_s0.25 | random_pca16_s0.25 | 2 | 3 | 0 | 1 | 78.0 | 1.000 |
| cma_pca16_s0.25_visible | random_pca16_s0.25 | 3 | 3 | 0 | 0 | 77.1 | 1.000 |

The exact binomial test uses only discordant needle outcomes; nominal p-values are descriptive and not corrected for multiple comparisons.

### Development: reduce raw proposal oversampling (5 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca16_s0.25_draw1 | 5 | 5 | 2 | 0.876 | 83.8 | 345.6 | 22.4 | 0 | 0 |
| cma_pca16_s0.25_draw2 | 4 | 4 | 1 | 0.898 | 83.2 | 420.0 | 23.0 | 0 | 0 |
| cma_pca16_s0.25 | 4 | 4 | 1 | 0.906 | 80.2 | 804.4 | 20.4 | 0 | 0 |

The mean common prefix within each paired trial was 77.4 actual oracle calls. Numerical tables: [efficient_development_summary.csv](efficient_development_summary.csv), [efficient_development_rounds.csv](efficient_development_rounds.csv), [efficient_development_candidates.csv](efficient_development_candidates.csv), [efficient_development_matched.csv](efficient_development_matched.csv), [efficient_development_pairwise.csv](efficient_development_pairwise.csv).

### Paired confirmation: single-draw CMA-ES (30 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca16_s0.25_draw1 | 14 | 12 | 8 | 1.003 | 78.7 | 398.6 | 20.4 | 3 | 0 |
| cma_pca16_s0.25 | 16 | 14 | 9 | 0.971 | 78.8 | 808.5 | 19.3 | 5 | 0 |
| fixed_population | 11 | 11 | 5 | 1.035 | 72.4 | 824.1 | 1.0 | 0 | 0 |
| local_only | 17 | 13 | 16 | 0.987 | 95.4 | 446.5 | 3.0 | 0 | 0 |

The mean common prefix within each paired trial was 66.5 actual oracle calls. Numerical tables: [efficient_confirmation_summary.csv](efficient_confirmation_summary.csv), [efficient_confirmation_rounds.csv](efficient_confirmation_rounds.csv), [efficient_confirmation_candidates.csv](efficient_confirmation_candidates.csv), [efficient_confirmation_matched.csv](efficient_confirmation_matched.csv), [efficient_confirmation_pairwise.csv](efficient_confirmation_pairwise.csv).

Pairwise common-prefix strict wins (the common budget is recalculated separately for each pair):

| Strategy | Reference | Wins | Reference wins | Exclusive wins | Exclusive reference wins | Mean common calls | Paired nominal p |
|---|---|---:|---:|---:|---:|---:|---:|
| cma_pca16_s0.25_draw1 | cma_pca16_s0.25 | 14 | 16 | 1 | 3 | 75.2 | 0.625 |

The exact binomial test uses only discordant needle outcomes; nominal p-values are descriptive and not corrected for multiple comparisons.

### Nelder–Mead, CMA and random search at the same smaller raw-draw policy (12 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simplex_pca4_s0.25_draw1 | 5 | 5 | 3 | 1.015 | 78.3 | 354.9 | 6.0 | 1 | 0 |
| simplex_pca8_s0.25_draw1 | 5 | 4 | 1 | 1.028 | 75.4 | 426.4 | 9.2 | 1 | 0 |
| cma_pca8_s0.25_draw1 | 5 | 5 | 3 | 1.023 | 77.5 | 401.4 | 18.8 | 1 | 0 |
| random_pca8_s0.25_draw1 | 3 | 2 | 1 | 1.017 | 74.1 | 432.4 | 16.8 | 1 | 0 |
| cma_pca8_s0.25_r2_best_draw1 | 4 | 4 | 2 | 1.021 | 74.4 | 424.0 | 12.6 | 1 | 0 |
| local_only | 7 | 5 | 7 | 0.987 | 95.5 | 451.8 | 2.9 | 0 | 0 |

The mean common prefix within each paired trial was 65.8 actual oracle calls. Numerical tables: [simplex_summary.csv](simplex_summary.csv), [simplex_rounds.csv](simplex_rounds.csv), [simplex_candidates.csv](simplex_candidates.csv), [simplex_matched.csv](simplex_matched.csv), [simplex_pairwise.csv](simplex_pairwise.csv).

Pairwise common-prefix strict wins (the common budget is recalculated separately for each pair):

| Strategy | Reference | Wins | Reference wins | Exclusive wins | Exclusive reference wins | Mean common calls | Paired nominal p |
|---|---|---:|---:|---:|---:|---:|---:|
| simplex_pca4_s0.25_draw1 | cma_pca8_s0.25_draw1 | 5 | 5 | 2 | 2 | 72.5 | 1.000 |
| simplex_pca8_s0.25_draw1 | cma_pca8_s0.25_draw1 | 5 | 5 | 1 | 1 | 72.6 | 1.000 |
| cma_pca8_s0.25_r2_best_draw1 | cma_pca8_s0.25_draw1 | 4 | 5 | 1 | 2 | 72.5 | 1.000 |
| simplex_pca4_s0.25_draw1 | local_only | 5 | 6 | 2 | 3 | 78.3 | 1.000 |
| simplex_pca8_s0.25_draw1 | local_only | 5 | 5 | 3 | 3 | 75.4 | 1.000 |
| cma_pca8_s0.25_draw1 | local_only | 5 | 5 | 3 | 3 | 77.5 | 1.000 |
| cma_pca8_s0.25_r2_best_draw1 | local_only | 4 | 5 | 2 | 3 | 74.4 | 1.000 |

The exact binomial test uses only discordant needle outcomes; nominal p-values are descriptive and not corrected for multiple comparisons.

### CMA-guided inventory exploration followed by local molecular edits (30 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_hybrid_pca16_s0.25_draw1 | 19 | 18 | 13 | 0.965 | 87.0 | 394.0 | 12.1 | 2 | 0 |
| cma_pca16_s0.25_draw1 | 14 | 12 | 8 | 1.003 | 78.7 | 398.6 | 20.4 | 3 | 0 |
| fixed | 14 | 12 | 10 | 1.025 | 80.5 | 697.9 | 1.0 | 0 | 0 |
| local_only | 17 | 14 | 16 | 0.987 | 95.4 | 446.5 | 3.0 | 0 | 0 |
| hybrid_stall | 17 | 13 | 13 | 0.992 | 91.7 | 487.7 | 1.7 | 0 | 0 |

The mean common prefix within each paired trial was 70.5 actual oracle calls. Numerical tables: [hybrid_summary.csv](hybrid_summary.csv), [hybrid_rounds.csv](hybrid_rounds.csv), [hybrid_candidates.csv](hybrid_candidates.csv), [hybrid_matched.csv](hybrid_matched.csv), [hybrid_pairwise.csv](hybrid_pairwise.csv).

Pairwise common-prefix strict wins (the common budget is recalculated separately for each pair):

| Strategy | Reference | Wins | Reference wins | Exclusive wins | Exclusive reference wins | Mean common calls | Paired nominal p |
|---|---|---:|---:|---:|---:|---:|---:|
| cma_hybrid_pca16_s0.25_draw1 | cma_pca16_s0.25_draw1 | 19 | 14 | 7 | 2 | 78.7 | 0.180 |
| cma_hybrid_pca16_s0.25_draw1 | local_only | 19 | 17 | 4 | 2 | 87.0 | 0.688 |
| cma_pca16_s0.25_draw1 | local_only | 14 | 15 | 4 | 5 | 78.7 | 1.000 |

The exact binomial test uses only discordant needle outcomes; nominal p-values are descriptive and not corrected for multiple comparisons.

### Matched 32-dimensional CMA, random and greedy controls (12 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca32_s0.25 | 7 | 7 | 6 | 0.974 | 76.7 | 812.8 | 20.1 | 1 | 0 |
| random_pca32_s0.25 | 3 | 3 | 2 | 1.042 | 75.7 | 815.8 | 22.4 | 1 | 0 |
| greedy_pca32_s0.25 | 5 | 5 | 4 | 1.022 | 73.0 | 819.8 | 24.6 | 2 | 0 |

The mean common prefix within each paired trial was 71.4 actual oracle calls. Numerical tables: [matched32_summary.csv](matched32_summary.csv), [matched32_rounds.csv](matched32_rounds.csv), [matched32_candidates.csv](matched32_candidates.csv), [matched32_matched.csv](matched32_matched.csv), [matched32_pairwise.csv](matched32_pairwise.csv).

Pairwise common-prefix strict wins (the common budget is recalculated separately for each pair):

| Strategy | Reference | Wins | Reference wins | Exclusive wins | Exclusive reference wins | Mean common calls | Paired nominal p |
|---|---|---:|---:|---:|---:|---:|---:|
| cma_pca32_s0.25 | random_pca32_s0.25 | 7 | 3 | 4 | 0 | 73.9 | 0.125 |
| cma_pca32_s0.25 | greedy_pca32_s0.25 | 7 | 5 | 2 | 0 | 71.8 | 0.500 |

The exact binomial test uses only discordant needle outcomes; nominal p-values are descriptive and not corrected for multiple comparisons.

## Conclusions and limitations

- **Continuous optimization:** in the original held-out panel, the best full-budget CMA dimension was cma_pca32_s0.25 (19/30 strict wins; 18/30 at the all-arm common budget), compared with fixed-population 11/30 (10/30 matched) and random 16-dimensional PCA 12/30 (10/30 matched). This compares the measured arms, not a general ranking of every dimension. Pairwise cma_pca32_s0.25 vs fixed population: 18/30 vs 11/30 at mean 67.9 common calls; 10 vs 3 discordant wins (nominal paired p=0.092).
- **Same-dimensional control:** on the predetermined 12-needle 32-dimensional subpanel, CMA 7/12, random 3/12, greedy 5/12; matched-query results 7/12, 3/12, 5/12. CMA vs random: 7/12 vs 3/12 at mean 73.9 common calls; 4 vs 0 discordant wins (nominal paired p=0.125). The initial generated molecule sequences were identical in 12/12 CMA/random pairs; later moves account for the difference. This controls dimensionality and initial sampling, but the panel is small.
- **Composition exploration:** 32-dimensional CMA samples 20.9 distinct atom-count/edge-count inventories per needle on average, versus 1.0 for fixed population. It reaches the hidden needle's inventory on 5/30 trials; fixed population on 0/30. These are not exact graph recoveries.
- **Practical cost/quality trade-off:** CMA plus local refinement wins 19/30 vs pure single-draw CMA 14/30 and local-only 17/30. The all-arm matched counts are 18/30, 12/30, 14/30. Pairwise hybrid vs pure: 19/30 vs 14/30 at mean 78.7 common calls; 7 vs 2 discordant wins (nominal paired p=0.180); hybrid vs local: 19/30 vs 17/30 at mean 87.0 common calls; 4 vs 2 discordant wins (nominal paired p=0.688). Hybrid uses 394.0 raw attempts per needle, pure uses 398.6. Measured concurrent mean wall times were 26.5 vs 50.3 seconds, respectively. Local-only is much cheaper and remains competitive; paired superiority over it is not established.
- **Hybrid versus best-dimensional CMA:** on 30 paired original needles the hybrid and 32-dimensional CMA obtain 19/30 and 19/30 strict wins at mean 78.0 common oracle calls, respectively (3 vs 3 exclusive wins, nominal p=1.000). The hybrid uses about half the raw proposals of 32-dimensional CMA (394.0 vs 810.9). Thus the hybrid is the practical choice for this budget, not a proven superior optimizer. [Per-needle matched comparison](hybrid_vs_cma32_matched.csv).
- **Do not oversample blindly:** single-draw CMA 14/30 vs the default eight-draw sampler 16/30 (12/30 vs 14/30 at the common budget), with 398.6 vs 808.5 raw attempts. This configuration reduces proposal work without a clear corresponding gain in the strict success rate.
- **Simplex optimization and repetition:** Nelder–Mead 4D 5/12, Nelder–Mead 8D 5/12, same-policy CMA 8D 5/12, random 8D 3/12, and CMA with two actual molecules per conditioning point 4/12. At the matched common budget: 5/12, 4/12, 5/12, 2/12, 4/12. No clear evidence establishes a simplex or repeated-point advantage on these needles.
- **Larger haystack:** ten predetermined outside-original-pool targets were prioritized from the initially queued twenty. Complete paired results: CMA16 4/10, CMA32 3/10, random16 3/10, local-only 3/10. The tighter hidden-neighbor benchmark is harder; ten trials are insufficient for a general claim.
- **Why the optimization is hard:** on five development needles, the average proposed CMA16 descriptor perturbation had cosine distance about 0.0038 from the initial centroid, but the decoded molecule's mean distance from its own requested condition was about 0.080. In the single-draw 30-needle panel, the mean cosine alignment of requested and realized PCA-coordinate displacements is only about 0.20. Thus even the right continuous search direction can be obscured by larger stochastic reconstruction errors. The virtual affine solution is not a molecule. Train on perturbed and averaged conditions, improve reconstruction fidelity, and preserve actual-graph local refinement rather than simply increasing optimizer complexity.

Audited **509 genuinely new completed paired search arms**, with **40,083 actual unique-within-search oracle-scored molecules** and **356,022 raw attempts**; 0 exact needle recoveries. The same molecule may appear in different independent searches, and original notebook-06 controls are reused rather than counted as new computations. New paired arm counts: dev: 45; sensitivity: 20; confirm: 210; large: 80; efficient_dev: 10; efficient_confirm: 30; simplex: 60; hybrid: 30; matched32: 24. Eight live notebook demonstrations are separate. Unfinished or extra larger-pool trials beyond the predetermined first ten are not included in the comparisons. All completed requested-slot failures remain in the audit.
