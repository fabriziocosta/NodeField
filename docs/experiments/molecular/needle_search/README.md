# Needle in the haystack: held-out oracle-guided molecular search

[Notebook 06](../../../../notebooks/molecular/06_needle_in_haystack.ipynb) implements a controlled inverse-design benchmark. It loads the trained NodeField with no further training.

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

## Confirmed initial comparisons

For the original-pool confirmation panel (30 targets), the rounded arithmetic centroid itself beats the removed benchmark on 29/30. Realized molecules are much harder. Counts below use every preselected target and the eight-round cap.

| Strategy | Strict wins | Later than round 1 | Matched oracle calls: wins |
|---|---:|---:|---:|
| Adaptive elite average | 9/30 | 5 | 9/30 |
| Fixed mean | 14/30 | 10 | 12/30 |
| Cosine-weighted elite | 9/30 | 5 | 9/30 |
| Best anchor | 7/30 | 3 | 7/30 |
| Local only | 17/30 | 16 | 12/30 |
| Hybrid-stall | 17/30 | 13 | 12/30 |

Matched oracle budget truncates the candidate sequence to the minimum actual number scored by all six arms on that target (mean 60.87). Local-only and hybrid-stall each uniquely win four trials the other loses, with 13 shared wins. Neither is better than the other overall. No exact recoveries occurred. None of the 30 visible seed populations contains the target's exact atom and edge inventory, so invariant-inventory local edits cannot exactly recover the target by construction; nevertheless they can get closer in descriptor space.

The larger original-proposal benchmark with 1,000 eligible held-out molecules is harder: adaptive wins 5/12, fixed 4/12, archive-weighted 4/12, best anchor 4/12. At matched oracle calls (mean 56), each wins 4/12. Additional local and hybrid controls are evaluated separately.
