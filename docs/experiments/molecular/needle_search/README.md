# Needle in the haystack: held-out oracle-guided molecular search

[Notebook 06](../../../../notebooks/archive/molecular/06_needle_in_haystack.ipynb) implements a controlled inverse-design benchmark. It loads the trained NodeField with no further training.

For each uniformly selected scaffold-held-out target, rank the other held-out molecules by raw NSPPK cosine distance (1 − cosine). Exclude the target itself and the closest 5 of its 20 nearest distinct neighbors. The 15 remaining neighbors form the initial population. The generator sees only their average descriptor, with node and edge counts rounded to a connected simple-graph inventory; it never receives the target descriptor or the removed molecules.

Generate up to 12 distinct molecules per round, with a maximum of 120 raw proposals per round; run eight rounds. RDKit chemistry, fitted Boolean feasibility, and canonical non-isomeric SMILES deduplication are active in the primary comparisons. Score actual re-embedded graphs with the scalar oracle; retain an archive of scored molecules. The benchmark is **strictly better than the closest of the five removed neighbors**, not merely better than the available neighbors. A tie does not count. Exact molecular recovery is a separate outcome.

Strategies:
- **Fixed:** repeatedly sample the first arithmetic mean.
- **Adaptive:** after the first round average the five closest observed molecules.
- **Best anchor:** after the first round sample from the closest actual observed descriptor.
- **Cosine weighted:** use the known scalar cosine distances to find a nonnegative mixture of the five elite descriptors with the smallest continuous cosine proxy; round counts before decoding.
- **Cosine archive:** same weighting but uses the whole scored archive rather than only elites.
- **Anchor mix:** 75% best actual descriptor plus 25% elite mean.
- **Restart mix:** alternate anchor-mix exploitation and the original broad centroid.
- **Hybrid:** use the first centroid, then split each round equally between neural generation and generic typed-edge edits around the closest three observed graphs.
- **Hybrid-stall:** start with neural generation and restart from the original mean only when an oracle-guided local edit round stalls.
- **Local-first:** same restart rule but first explore actual local graph edits; test on an additional disjoint panel.
- **Local only:** no neural generation; walk the same generic typed-edge edits from the closest observed graphs. This is a critical control for the value of the generative model. Both use the same caps on actual oracle queries and on attempted graph proposals.

For cosine distance, if the unit hidden target is t and unit observed descriptor rows are U, the oracle gives s = U t = 1 − distance. A nonnegative projection onto the span of observed rows is found by minimizing aᵀ(U Uᵀ)a − 2sᵀa over nonnegative a. Convert a to convex raw-descriptor weights using row norms. This uses only observed rows and scalar scores; it does not access t. The continuous projection is not necessarily realizable by a molecule.

All primary arms begin with the same first centroid and use the same round caps and seed schedule. Feasibility and deduplication can lead to unequal actual oracle calls; also report strict success at the per-needle common number of scored candidates. The one-time pool ranking used to construct the benchmark is excluded from adaptive oracle-call accounting.

## Model and protocol

Mac py312, saved model 20261225T013706-48e207 (10–18 heavy atoms, 13,722 training molecules, MPS, learned Boolean feasibility; 2048-dimensional raw NSPPK conditioning). Model SHA-256: 5d4ab7eee75c04f2e80ed77937364f563f657b45fd006d573288ab7a2d3bdd54.

Exploratory panel: 5 random distinct indices from the original 100 held-out molecules, seed 914. Confirmation panel: another 30 indices from the same 100, excluding the exploratory five (seed 271828). A separate harder comparison uses 12 randomly selected targets from an extended scaffold-held-out pool of 1,000 (target indices outside the original 100, seed 314159). Report all selected targets, including exhaustion and failures. Neither panel is selected for successful outcomes.

The 5 exploratory targets are not a reliable estimate of generalization. For the initial arithmetic-mean experiment, adaptive and fixed both beat the nearest removed molecule on 3/5; the adaptive arm beat the nearest available on 5/5, fixed on 4/5. No exact molecular recoveries occurred. The initial five trials are rendered in the notebook.

## Continuous centroid diagnostic

The continuous arithmetic centroid already beats the nearest removed real molecule on 93 of all 100 possible needles in the original test pool. This establishes the geometric potential but **does not count as molecular recovery**: arbitrary averages of raw NSPPK descriptors may not correspond to valid molecules. The inverse model must realize a discrete graph and may lose that advantage. Rounding only the node and edge count coordinates leaves the same 93/100 arithmetic successes. In the expanded 1,000-molecule pool, among 100 predetermined random targets the arithmetic centroid beats the closest removed on 77/100 and the oracle-weighted centroid on 82/100 (also unchanged after count rounding). The measured CSVs include both rounded and unrounded distances.

Optional centroid refinement applies the existing generic re-encoding graph search to the visible descriptor, minimizing its cosine or relative L2 discrepancy while preserving node inventory, edge count, connectivity and chemistry. With learned feasibility enabled, revised final graphs are accepted only if the Boolean estimator also accepts them; a stricter per-edit mode is available. It never uses the hidden target in its local objective. Refinement evaluations are explicitly separate from the oracle budget.

## Final recorded comparisons

Every declared panel was completed without filtering out failures. The validation/sensitivity panels contain 442 strategy–needle runs, 36,735 actually scored molecules (distinct within each search), and 263,415 attempted neural proposals or local graph edits; an additional 80 development runs were recorded. The primary score is a strict win against the **closest of all five removed real neighbors**. Matched wins truncate every arm's scored-candidate sequence to the smallest actual query count for that target; this is conservative when one arm exhausts its raw proposal cap. Matched counts must not be compared across different panels.

### 30-needle confirmation: original 100 held-out molecules

| Strategy | Strict wins | Wins after round 1 | Matched wins | Median best/removed distance | Mean oracle calls | Target inventory found |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 9/30 | 5 | 9/30 | 1.068 | 80.5 | 0/30 |
| fixed | 14/30 | 10 | 11/30 | 1.025 | 80.5 | 0/30 |
| cosine_weighted | 9/30 | 5 | 8/30 | 1.049 | 83.5 | 0/30 |
| best_anchor | 7/30 | 3 | 7/30 | 1.067 | 78.4 | 0/30 |
| local_only | 17/30 | 16 | 11/30 | 0.987 | 95.4 | 0/30 |
| hybrid | 15/30 | 11 | 9/30 | 1.003 | 86.3 | 0/30 |
| hybrid_stall | 17/30 | 13 | 12/30 | 0.992 | 91.7 | 0/30 |
| raw_draws | 10/30 | 5 | 8/30 | 1.081 | 79.6 | 0/30 |

Mean matched oracle budget: 59.0. Exact molecular recoveries: 0.

The rounded first arithmetic centroid is already closer than the hidden nearest on 29/30. None of the visible seed populations has the exact target atom/edge inventory (0/30). Hybrid-stall and local-only share 13 wins, with 4 unique to hybrid-stall and 4 unique to local-only. Neither dominates the other. Mean wall time per needle under concurrent load: local-only 6.1s, hybrid-stall 24.5s, fixed 65.1s. These wall times are illustrative, not a controlled hardware benchmark.

At matched calls there are 3 hybrid-stall-only wins versus 2 local-only wins. These small discordant counts do not demonstrate a reliable advantage for one method.

### 12-needle confirmation: expanded 1,000 held-out molecules

| Strategy | Strict wins | Wins after round 1 | Matched wins | Median best/removed distance | Mean oracle calls | Target inventory found |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 5/12 | 1 | 4/12 | 1.088 | 68.4 | 1/12 |
| fixed | 4/12 | 0 | 4/12 | 1.095 | 61.2 | 1/12 |
| cosine_archive | 4/12 | 0 | 4/12 | 1.033 | 64.3 | 1/12 |
| best_anchor | 4/12 | 0 | 4/12 | 1.126 | 68.9 | 1/12 |
| local_only | 8/12 | 6 | 5/12 | 0.930 | 92.3 | 0/12 |
| hybrid | 6/12 | 2 | 5/12 | 0.985 | 81.0 | 1/12 |
| hybrid_stall | 6/12 | 2 | 4/12 | 0.978 | 80.8 | 1/12 |

Mean matched oracle budget: 56.0. Exact molecular recoveries: 0.

### 18 further disjoint needles: neural restart versus local editing

| Strategy | Strict wins | Wins after round 1 | Matched wins | Median best/removed distance | Mean oracle calls | Target inventory found |
|---|---:|---:|---:|---:|---:|---:|
| local_only | 10/18 | 8 | 10/18 | 0.986 | 95.7 | 0/18 |
| hybrid_stall | 10/18 | 7 | 10/18 | 0.981 | 93.8 | 1/18 |
| local_first | 10/18 | 8 | 10/18 | 0.983 | 93.7 | 1/18 |

Mean matched oracle budget: 93.1. Exact molecular recoveries: 0.

### 10 predetermined confirmation needles, relative-L2 oracle sensitivity

| Strategy | Strict wins | Wins after round 1 | Matched wins | Median best/removed distance | Mean oracle calls | Target inventory found |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 4/10 | 2 | 3/10 | 1.034 | 87.6 | 1/10 |
| fixed | 4/10 | 2 | 4/10 | 1.017 | 74.2 | 0/10 |
| local_only | 5/10 | 5 | 4/10 | 1.000 | 95.7 | 0/10 |
| hybrid_stall | 5/10 | 3 | 5/10 | 1.005 | 88.7 | 0/10 |

Mean matched oracle budget: 71.6. Exact molecular recoveries: 0.

### 12 further disjoint needles: stochastic atom-inventory exploration

| Strategy | Strict wins | Wins after round 1 | Matched wins | Median best/removed distance | Mean oracle calls | Target inventory found |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 3/12 | 3 | 3/12 | 1.078 | 66.9 | 0/12 |
| stochastic_inventory | 2/12 | 0 | 2/12 | 1.075 | 74.6 | 0/12 |

Mean matched oracle budget: 63.4. Exact molecular recoveries: 0.

Mean distinct sampled atom/edge inventories per needle: deterministic 1.58, stochastic 35.67. The stochastic arm perturbs the fractional atom-count prediction by Gaussian noise with standard deviation 0.65 count units, then projects counts back to the exact requested population. It preserves the averaged descriptor and exact N/E, and remains subject to the same Boolean support and RDKit gates. This is a diversity ablation, not a trained uncertainty model.

## Interpretation

- The arithmetic-mean hypothesis is sound in the **continuous descriptor space**. The mean frequently passes the strict hidden-neighbor benchmark even before synthesis. That alone does not establish the existence of a valid molecule closer to the hidden needle.
- Pure neural elite averaging is not reliably superior to repeatedly sampling the initial broad mean. The decoder/inventory planner loses much of the ideal centroid's advantage. The exact cosine-weighted projection improves the continuous proxy, but not consistently the actual discrete reconstruction.
- Local oracle-guided graph edits are an essential baseline. Hybrid-stall uses the learned generator for broad synthesis and restarts, and edits promising actual graphs between restarts. It can reach atom inventories inaccessible to fixed-inventory local edits, but the matched query-budget results do **not** establish a general win over local search. Local-only is considerably faster in this experiment.
- No exact molecular recovery was observed; a lower NSPPK distance is not an identity claim, nor a guarantee of biological activity, synthesis feasibility, or real-world experimental optimization. All primary candidate scores refer to actual RDKit-valid and Boolean-feasible graphs.
- Naive inventory noise can expand composition diversity dramatically without necessarily improving the target criterion. The next architectural experiment should train the inverse generator on mixtures/noisy off-manifold contexts using training data only, and learn a calibrated conditional distribution over possible inventories instead of a single hard rounded estimate. Test these changes on a fresh held-out panel.

The developmental ablations are recorded in [development_summary.csv](development_summary.csv). They include raw draws, stronger latent perturbations, cosine-based centroid ranking, feasibility-disabled (but still RDKit-valid) search, and bounded descriptor-only rewiring before oracle scoring. The strict-per-edit refiner is substantially more costly; its improvement on five development needles is not a held-out confirmation. Primary comparisons keep learned feasibility enabled.

### Reproducibility

All runs used the archived model and the same K=20, M=5, N=12 unique accepted requests per round, eight rounds, 120 raw attempts per round. Target selection and round seeds are stored in the CSV summaries. Relative-L2 sensitivity uses the first 10 of the original predetermined 30 targets and reranks their test neighborhoods with relative L2. The 18 restart-validation targets were sampled with seed 202701, excluding the development five and original confirmation 30. The 12 stochastic-inventory targets were sampled with seed 202702, excluding all those earlier original-pool panels. Their results are not pooled into a tuned headline estimate.

Each final panel provides a summary, cumulative round trace, ordered scored-candidate archive, equal-oracle-budget results, and aggregate. The notebook reproduces the figures from those records and also contains the live configurable search workflow. The rendered example is the first predetermined confirmation trial on which neural-only adaptive search strictly beats the nearest removed molecule after round one, not a case selected to estimate the overall success rate.
