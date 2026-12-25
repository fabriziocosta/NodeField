# PCA-constrained CMA-ES for needle search

See [notebook 07](../../../../notebooks/molecular/07_pca_cma_needle_search.ipynb) for executable settings and rendered results. This experiment follows the [original needle benchmark](../needle_search/README.md). It changes the conditioning search, not the trained NodeField.

## Protocol

- Checkpoint: ZINC molecular-memory run 20261225T013706-48e207, SHA256 5d4ab7eee75c04f2e80ed77937364f563f657b45fd006d573288ab7a2d3bdd54. The generator was fitted on 13,722 training molecules with 10–18 heavy atoms; held-out molecules have disjoint scaffolds.
- Fit 64 randomized PCA components on all 13,722 **training-only** raw NSPPK descriptors (2,048 dimensions), using seed 914. Reuse the same fitted directions for all 8/16/32/64 comparisons. No validation or test descriptor is used to fit PCA.
- For each test needle, rank other test molecules by the simulated cosine-distance oracle, remove the closest 5 of 20, and initialize at the rounded mean of the remaining 15. The hidden needle and removed molecules are not supplied to the optimizer. Initial neighbor retrieval is benchmark setup, not adaptive-query spending.
- Each ordinary search has 12 requested unique molecular samples per generation, eight generations, ten raw proposals per slot: at most 96 unique oracle calls and 960 raw proposal attempts. Every synthesized graph must pass chemical validity, the fitted Boolean feasibility estimator and global canonical graph deduplication, including against all visible seed graphs. A failed slot has no scalar fitness. The default generator starts with eight raw proposals per slot (retries up to the ten-proposal cap), and ranks surplus accepted graphs using its usual descriptor scorer against their *own proposed condition*; it does not query the hidden target during this ranking. The single-draw and two-draw ablations use smaller raw batches, retaining the same cap and oracle budget.
- Success is strictly smaller actual raw NSPPK cosine distance than the closest withheld neighbor. In particular, merely beating the visible seeds or producing a virtual vector closer to the target does not count. Exact recovery is a separate canonical non-isomeric SMILES check.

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
- Nelder–Mead: start with a seeded regular simplex of d+1 points (d=4 or 8), then perform conventional reflection, expansion, contraction and shrink moves. Initial and shrink vertices are batched; other moves are sequential. Compare against CMA-ES and random PCA with the same one-raw-draw sampling policy. For plotting, group its requested slots into the same twelve-slot budget blocks, not simplex iterations.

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

**Early results.** Confirmation, larger-pool and simplex benchmarks are still running. The tables shown here contain only complete, paired development trials.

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

### Development: reduce raw proposal oversampling (5 fully paired needles)

| Strategy | Strict wins | At common query budget | Wins after first block | Median distance / goal | Mean oracle calls | Mean raw proposals | Distinct inventories (mean) | Target inventory found | Exact needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cma_pca16_s0.25_draw1 | 5 | 5 | 2 | 0.876 | 83.8 | 345.6 | 22.4 | 0 | 0 |
| cma_pca16_s0.25_draw2 | 4 | 4 | 1 | 0.898 | 83.2 | 420.0 | 23.0 | 0 | 0 |
| cma_pca16_s0.25 | 4 | 4 | 1 | 0.906 | 80.2 | 804.4 | 20.4 | 0 | 0 |

The mean common prefix within each paired trial was 77.4 actual oracle calls. Numerical tables: [efficient_development_summary.csv](efficient_development_summary.csv), [efficient_development_rounds.csv](efficient_development_rounds.csv), [efficient_development_candidates.csv](efficient_development_candidates.csv), [efficient_development_matched.csv](efficient_development_matched.csv), [efficient_development_pairwise.csv](efficient_development_pairwise.csv).

### Early takeaways

The four PCA dimensions at scale 0.25 each win 4/5 development trials. Random PCA also wins 4/5, greedy and fixed population 3/5. A single raw draw batch (with bounded feasibility retries) wins 5/5 while reducing the mean raw proposal count from 804.4 to 345.6. Five needles are not enough to establish superiority.

