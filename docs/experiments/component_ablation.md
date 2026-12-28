# Component ablation: matched exploratory results

Only completed arms are included. This is a bounded pilot, not a multi-seed scaling claim. The primary metrics are NSPPK relative L2 (molecules) and independent grammar error (artificial). Training measures raw draws; inference measures selected returns and separately reports coverage/fill. Mean best error is conditional on returned graphs. Paired differences are arm minus full over common queries; the bootstrap resamples queries, not training seeds. Pareto is computed over conditional best error, time, fill and support, and is descriptive only.

## Conclusions and practical defaults (28 December 2026)

All **77 scheduled configurations** completed: 21 primary training arms, eight targeted training replications, 32 primary frozen inference arms, nine molecular and seven artificial confirmation arms. The [executed analysis notebook](../../notebooks/experiments/19_component_ablation.ipynb) and [per-arm summary](component_ablation_summary.csv) accompany this report. The [protocol](../06_ablation.md) describes the independent switches. This is an exploratory, controlled small-data training study plus matched inference evaluation on previously fitted models; it is not a broad scaling claim.

### Inference: strong evidence for learned feasibility and local repair

- On **32 disjoint held-out molecular queries**, six proposals and two requested returns per query, full guided repair yielded **35/64 distinct supported, RDKit-valid molecules** from 20 queries; without repair it yielded only 3, global count guidance 23, Boolean-only guidance 19. Greedy decoding and MILP without the degree penalty each yielded 4. Thus the generic MILP and degree objective plus node-local guidance materially improve usable yield.
- With refinement enabled versus disabled, identical coverage and 35 returns were retained; mean best independent relative L2 decreased **0.5015 → 0.4823**, paired improvement 0.01915 (20 common queries; query-bootstrap 95% interval 0.01389–0.02440). Extra scored edits were 840, elapsed time 149 → 175 seconds (descriptive, not hardware-controlled). Refinement preserves the Boolean gate. Without the gate, condition-only refinement lowered relative error but reduced RDKit-valid rate from 32.8% to 17.2% among 64 returned graphs, underscoring the need to constrain refinement.
- On **24 strict held-out artificial parameter queries** in two disjoint cohorts, full local repair yielded 27/48 supported returns covering 16 queries versus 14/48 over 9 without repair, 21 global counts and 24 Boolean-only. All returned graphs in the full arm satisfy learned support, but just 1/27 satisfies the independent exact grammar. Conditioning refinement was not demonstrably beneficial for actual grammar error (paired no-refine minus full −0.75, CI −3.125 to 1.25). Swap-only returned 23 over 12 queries; paired grammar error improved on the 12 shared queries by 5.83 (CI 0.83–12.92) but coverage dropped, so it is a candidate conditional search policy, not a demonstrated better default.
- Keep the general decoder, learned Boolean gate, node-local feasibility repair, and bounded optional conditioning refinement. For molecules, the evidence supports enabling refinement. For artificial graphs measure independent grammar fidelity and coverage and tune the edit budget separately.

### Training: adaptation contributes; several other effects remain uncertain

- The training pilot used 1,024 pristine molecules (32 scaffold-disjoint validation and 32 test graphs), and 512 pristine artificial graphs with 1,536 extra graded perturbations (43 condition-disjoint validation and 43 test graphs). The pristine-only artificial control used the same 512 positives at equal nominal update budgets. Fixed 32-dimensional embeddings and width 96, batch 64; 200 head, 320 anchor, 240 flow, 100 adaptation, 30 preference updates (when enabled). Matched regression used 240 further field updates; preference collection capped at 96 examples. The same held-out queries and three raw draws per query were used within each comparison. Seed 28403 used Metal and seed 28413 used CPU: compare within seed, not raw timings across devices. Representation/support preparation time is recorded separately in the protocol.
- **Decoder adaptation** versus neither adaptation nor preferences improved molecular independent validity 10.4% → 28.1% and 15.6% → 22.9% across the two seeds, comparing the adapted heads *before* preferences. The artificial first-seed best error improved 47.16 → 40.51 (without preference). Treat this as useful corroboration of the previously observed mismatch between true and generated embeddings.
- **Verified preference learning:** on this short schedule the adapted-only molecular heads had lower best error than full (0.5065 vs 0.5152, and 0.4982 vs 0.5077). Validity changes were inconsistent; artificial fidelity improved on seed 28403 but not seed 28413. Preference collection dominates training time. The earlier large-data 100-query study found a real fidelity improvement: different budgets matter. Retain as optional, and compare longer runs before deciding a universal default.
- **Graph supervision** helped artificial grammar error in seed 28403 (+5.53 error when removed, CI +1.26 to +9.42) but the result did not replicate on seed 28413; molecular pilot differences were inconclusive. **Pair-distance supervision, hard/learned context training feedback, interleaved feasibility learning and anchored flow** did not show a clear independent gain in this reduced-budget ablation. These are not demonstrated useless; earlier larger/controlled ambiguous-case studies support some of them. A lack of statistical evidence from this pilot is not evidence of no effect.
- **Degraded training graphs:** equal nominal updates and the same 512 pristine examples, clean vs mixed best grammar 38.28 vs 38.00 (paired CI spanning zero). This does not overturn the previous 10k+30k longer-exposure study. Control compute, training exposure, and representation fit when scaling up.

The reported bootstrap intervals measure query variation, not between-seed or multiple-comparison uncertainty. Raw training validity and selected inference validity are different experiments. Inference runs used fixed frozen checkpoints (not the newly trained small-data pilots), six raw proposals per query, 24 repair edits per raw candidate and 24 refinement edits per selected candidate in the enabled arms; a proposal's gate and action budgets remain explicit. Learned support is not equivalent to independent grammar exactness or chemical plausibility. The original cohort's CSV did not separately record the number of distinct outputs in the no-dedup arm, so that entry remains unavailable rather than inferred. Runtime contrasts are descriptive because other concurrent work changed CPU load. Further separate studies are needed for node representation/decomposition variants, inventory estimator training, graph-observer architectures, and arbitrary-oracle optimization; these switches are exposed but were not tested in this bounded ablation.


## Inference: molecular

| seed | arm | queries | returned | distinct_returned | fill_rate | coverage | best_error | support_rate | independent_validity | scored_edits | seconds | paired_queries | delta_best | ci_low | ci_high | pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28409 | count_repair | 24 | 18 | 18 | 0.375 | 0.5 | 0.4886 | 1 | 1 | 3336 | 120.2 | 12 | 0.005576 | -0.0097 | 0.02697 | False |
| 28409 | full | 24 | 27 | 27 | 0.5625 | 0.625 | 0.4857 | 1 | 1 | 3120 | 118.8 | 15 | 0 | 0 | 0 | True |
| 28409 | gate_repair | 24 | 14 | 14 | 0.2917 | 0.375 | 0.4858 | 1 | 1 | 3408 | 137.1 | 9 | -0.005352 | -0.02036 | 0.005219 | False |
| 28409 | greedy_decoder | 24 | 2 | 2 | 0.04167 | 0.08333 | 0.6148 | 1 | 1 | 3504 | 118.7 | 2 | 0.1383 | 0.1123 | 0.1643 | False |
| 28409 | no_degree_penalty | 24 | 2 | 2 | 0.04167 | 0.04167 | 0.5025 | 1 | 1 | 3480 | 173.1 | 1 | -0.004429 | -0.004429 | -0.004429 | False |
| 28409 | no_gate | 24 | 48 | 48 | 1 | 1 | 0.4618 | 0.02083 | 0.1875 | 1152 | 34.31 | 15 | -0.02088 | -0.03204 | -0.009781 | True |
| 28409 | no_gate_no_refine | 24 | 48 | 48 | 1 | 1 | 0.4819 | 0.02083 | 0.375 | 0 | 25.55 | 15 | -0.001514 | -0.0128 | 0.009627 | True |
| 28409 | no_refine | 24 | 27 | 27 | 0.5625 | 0.625 | 0.5023 | 1 | 1 | 2472 | 104.5 | 15 | 0.01661 | 0.01092 | 0.02306 | True |
| 28409 | no_repair | 24 | 2 | 2 | 0.04167 | 0.08333 | 0.482 | 1 | 1 | 48 | 25.79 | 2 | 0.005357 | 0 | 0.01071 | True |
| 0 | count_repair | 8 | 5 | 5 | 0.3125 | 0.5 | 0.4646 | 1 | 1 | 1128 | 51.8 | 4 | -0.00642 | -0.01978 | 0.002673 | True |
| 0 | existence_odds | 8 | 6 | 6 | 0.375 | 0.625 | 0.4718 | 1 | 1 | 1160 | 57.64 | 4 | 0.003995 | -0.01923 | 0.02606 | False |
| 0 | full | 8 | 8 | 8 | 0.5 | 0.625 | 0.4721 | 1 | 1 | 1000 | 56.45 | 5 | 0 | 0 | 0 | False |
| 0 | gate_repair | 8 | 5 | 5 | 0.3125 | 0.5 | 0.4878 | 1 | 1 | 1144 | 75.19 | 4 | 0.02025 | 0 | 0.05871 | False |
| 0 | greedy_decoder | 8 | 2 | 2 | 0.125 | 0.25 | 0.4645 | 1 | 1 | 1184 | 54.09 | 2 | 0.004185 | 0.001796 | 0.006575 | True |
| 0 | no_dedup | 8 | 8 | — | 0.5 | 0.625 | 0.4721 | 1 | 1 | 1000 | 62.99 | 5 | 0 | 0 | 0 | False |
| 0 | no_degree_penalty | 8 | 2 | 2 | 0.125 | 0.125 | 0.4431 | 1 | 1 | 1152 | 104.9 | 1 | -0.0008442 | -0.0008442 | -0.0008442 | False |
| 0 | no_gate | 8 | 16 | 16 | 1 | 1 | 0.4453 | 0 | 0.125 | 384 | 20.35 | 5 | -0.02531 | -0.03947 | -0.0121 | True |
| 0 | no_gate_no_refine | 8 | 16 | 16 | 1 | 1 | 0.4594 | 0 | 0.1875 | 0 | 15 | 5 | -0.007653 | -0.0284 | 0.01309 | True |
| 0 | no_hard_inventory | 8 | 8 | 8 | 0.5 | 0.625 | 0.4809 | 1 | 1 | 1000 | 69.83 | 5 | 0.008811 | -0.0004134 | 0.02263 | False |
| 0 | no_latent_correction | 8 | 4 | 4 | 0.25 | 0.25 | 0.4065 | 1 | 1 | 1096 | 59.64 | 2 | -0.0323 | -0.05082 | -0.01379 | True |
| 0 | no_rank | 8 | 8 | 8 | 0.5 | 0.625 | 0.4721 | 1 | 1 | 1000 | 51.86 | 5 | 0 | 0 | 0 | True |
| 0 | no_refine | 8 | 8 | 8 | 0.5 | 0.625 | 0.4989 | 1 | 1 | 808 | 44.81 | 5 | 0.02678 | 0.01818 | 0.03414 | True |
| 0 | no_repair | 8 | 1 | 1 | 0.0625 | 0.125 | 0.4565 | 1 | 1 | 24 | 13.96 | 1 | 0.01256 | 0.01256 | 0.01256 | True |
| 0 | relocation_only | 8 | 8 | 8 | 0.5 | 0.625 | 0.4822 | 1 | 1 | 968 | 53.06 | 5 | 0.01008 | 0.0002336 | 0.02181 | False |
| 0 | swap_only | 8 | 6 | 6 | 0.375 | 0.375 | 0.4499 | 1 | 1 | 984 | 54.6 | 3 | -0.001528 | -0.032 | 0.01697 | True |

## Inference: artificial

| seed | arm | queries | returned | distinct_returned | fill_rate | coverage | best_error | support_rate | independent_validity | scored_edits | seconds | paired_queries | delta_best | ci_low | ci_high | pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28409 | count_repair | 16 | 16 | 16 | 0.5 | 0.5625 | 27.44 | 1 | 0.0625 | 1792 | 234.8 | 9 | 0.4444 | -2 | 3.333 | True |
| 28409 | full | 16 | 19 | 19 | 0.5938 | 0.625 | 24.5 | 1 | 0.05263 | 1848 | 275 | 10 | 0 | 0 | 0 | False |
| 28409 | gate_repair | 16 | 19 | 19 | 0.5938 | 0.625 | 25.9 | 1 | 0.05263 | 1832 | 287 | 10 | 1.4 | 0 | 3.8 | False |
| 28409 | no_gate | 16 | 32 | 32 | 1 | 1 | 25.31 | 0.125 | 0.0625 | 768 | 138.2 | 10 | -4.4 | -10.6 | 1.1 | True |
| 28409 | no_refine | 16 | 19 | 19 | 0.5938 | 0.625 | 22.5 | 1 | 0.05263 | 1392 | 261.1 | 10 | -2 | -5.4 | 0.8 | True |
| 28409 | no_repair | 16 | 11 | 11 | 0.3438 | 0.4375 | 23.57 | 1 | 0.09091 | 264 | 88.16 | 7 | 0 | 0 | 0 | True |
| 28409 | swap_only | 16 | 15 | 15 | 0.4688 | 0.5 | 23.75 | 1 | 0.06667 | 1880 | 181 | 8 | -1.875 | -4.625 | 1.25 | True |
| 0 | count_repair | 8 | 5 | 5 | 0.3125 | 0.375 | 23.33 | 1 | 0 | 1096 | 210.5 | 3 | -0.6667 | -2 | 0 | False |
| 0 | existence_odds | 8 | 8 | 8 | 0.5 | 0.75 | 30.33 | 1 | 0 | 1096 | 120.3 | 6 | 0 | 0 | 0 | True |
| 0 | full | 8 | 8 | 8 | 0.5 | 0.75 | 30.33 | 1 | 0 | 1096 | 216.8 | 6 | 0 | 0 | 0 | False |
| 0 | gate_repair | 8 | 5 | 5 | 0.3125 | 0.5 | 26.25 | 1 | 0 | 1088 | 226.6 | 4 | 0 | 0 | 0 | False |
| 0 | greedy_decoder | 8 | 5 | 5 | 0.3125 | 0.375 | 28 | 1 | 0 | 1136 | 167.5 | 3 | -1 | -6 | 3 | False |
| 0 | no_dedup | 8 | 8 | — | 0.5 | 0.75 | 30.33 | 1 | 0 | 1096 | 129.8 | 6 | 0 | 0 | 0 | False |
| 0 | no_degree_penalty | 8 | 4 | 4 | 0.25 | 0.375 | 30.67 | 1 | 0 | 1128 | 90.93 | 3 | 1.667 | -6 | 11 | True |
| 0 | no_gate | 8 | 16 | 16 | 1 | 1 | 30.75 | 0.1875 | 0 | 384 | 81.4 | 6 | -9.5 | -22.67 | 0.8333 | True |
| 0 | no_gate_no_refine | 8 | 16 | 16 | 1 | 1 | 29.88 | 0.125 | 0 | 0 | 31.79 | 6 | -9.333 | -22.67 | 1.167 | True |
| 0 | no_hard_inventory | 8 | 8 | 8 | 0.5 | 0.75 | 30.33 | 1 | 0 | 1096 | 153.3 | 6 | 0 | 0 | 0 | False |
| 0 | no_latent_correction | 8 | 9 | 9 | 0.5625 | 0.75 | 34.33 | 1 | 0 | 1040 | 174 | 6 | 4 | -3.667 | 12 | True |
| 0 | no_rank | 8 | 8 | 8 | 0.5 | 0.75 | 30.33 | 1 | 0 | 1096 | 142.5 | 6 | 0 | 0 | 0 | False |
| 0 | no_refine | 8 | 8 | 8 | 0.5 | 0.75 | 31.67 | 1 | 0 | 904 | 199.5 | 6 | 1.333 | 0 | 2.667 | False |
| 0 | no_repair | 8 | 3 | 3 | 0.1875 | 0.25 | 21 | 1 | 0 | 72 | 37.76 | 2 | 0 | 0 | 0 | True |
| 0 | relocation_only | 8 | 8 | 8 | 0.5 | 0.625 | 31 | 1 | 0 | 1008 | 110.2 | 5 | 0.6 | -2.2 | 3.2 | True |
| 0 | swap_only | 8 | 8 | 8 | 0.5 | 0.5 | 16 | 1 | 0 | 1072 | 144.5 | 4 | -13.75 | -32.25 | -2 | True |

## Training: artificial

| seed | arm | queries | draws | best_error | mean_error | support_rate | independent_validity | exact_typed | mean_distinct | seconds | paired_queries | delta_best | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28413 | full | 43 | 129 | 40.67 | 49.23 | 0.155 | 0 | 0 | 3 | 331.4 | 43 | 0 | 0 | 0 |
| 28413 | no_feasibility_learning | 43 | 129 | 40.21 | 49.57 | 0.1163 | 0 | 0 | 3 | 291 | 43 | -0.4651 | -4.303 | 3.327 |
| 28413 | no_graph_loss | 43 | 129 | 39.28 | 47.74 | 0.1473 | 0 | 0 | 3 | 339 | 43 | -1.395 | -4.419 | 1.745 |
| 28413 | no_preference | 43 | 129 | 40.72 | 49.25 | 0.1395 | 0 | 0 | 3 | 83.25 | 43 | 0.04651 | -2.42 | 2.373 |
| 28403 | full | 43 | 129 | 38 | 48.41 | 0.1008 | 0 | 0 | 3 | 247 | 43 | 0 | 0 | 0 |
| 28403 | no_adaptation_no_preference | 43 | 129 | 47.16 | 57.22 | 0.0155 | 0 | 0 | 3 | 46.31 | 43 | 9.163 | 4.417 | 14.47 |
| 28403 | no_context_training | 43 | 129 | 34.98 | 45.17 | 0.1008 | 0 | 0 | 3 | 234.5 | 43 | -3.023 | -7.117 | 1.187 |
| 28403 | no_feasibility_learning | 43 | 129 | 35.74 | 44.64 | 0.09302 | 0 | 0 | 2.977 | 182.8 | 43 | -2.256 | -7.373 | 2.512 |
| 28403 | no_graph_loss | 43 | 129 | 43.53 | 53.07 | 0.07752 | 0 | 0 | 3 | 254.2 | 43 | 5.535 | 1.255 | 9.42 |
| 28403 | no_pair_distance | 43 | 129 | 35.74 | 46.33 | 0.1395 | 0 | 0 | 2.977 | 222.1 | 43 | -2.256 | -5.651 | 0.9541 |
| 28403 | no_preference | 43 | 129 | 40.51 | 50.25 | 0.1163 | 0 | 0 | 2.977 | 54.18 | 43 | 2.512 | -0.1395 | 5.279 |
| 28403 | preference_only | 43 | 129 | 41.63 | 52.02 | 0.09302 | 0 | 0 | 3 | 304 | 43 | 3.628 | -0.04651 | 7.815 |
| 28403 | real_only_adaptation | 43 | 129 | 37.53 | 47.23 | 0.1163 | 0.007752 | 0 | 3 | 304.4 | 43 | -0.4651 | -3.163 | 2.349 |
| 28403 | regression_matched | 43 | 129 | 36.95 | 44.97 | 0.155 | 0 | 0 | 3 | 201.7 | 43 | -1.047 | -4.814 | 2.722 |

## Training: molecular

| seed | arm | queries | draws | best_error | mean_error | support_rate | independent_validity | exact_typed | mean_distinct | seconds | paired_queries | delta_best | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28413 | full | 32 | 96 | 0.5077 | 0.5433 | 0.01042 | 0.2812 | 0 | 3 | 275.9 | 32 | 0 | 0 | 0 |
| 28413 | no_adaptation_no_preference | 32 | 96 | 0.5197 | 0.5565 | 0.02083 | 0.1562 | 0 | 3 | 90.83 | 32 | 0.01202 | 0.0002882 | 0.02366 |
| 28413 | no_preference | 32 | 96 | 0.4982 | 0.531 | 0.01042 | 0.2292 | 0 | 3 | 99.67 | 32 | -0.009502 | -0.01842 | 2.802e-05 |
| 28413 | real_only_adaptation | 32 | 96 | 0.5098 | 0.5531 | 0 | 0.2292 | 0 | 3 | 296.9 | 32 | 0.002081 | -0.008439 | 0.01277 |
| 28403 | full | 32 | 96 | 0.5152 | 0.5587 | 0 | 0.2708 | 0 | 3 | 247.8 | 32 | 0 | 0 | 0 |
| 28403 | no_adaptation_no_preference | 32 | 96 | 0.5138 | 0.5574 | 0 | 0.1042 | 0 | 3 | 67 | 32 | -0.001455 | -0.01387 | 0.01044 |
| 28403 | no_context_training | 32 | 96 | 0.5105 | 0.5557 | 0.01042 | 0.375 | 0 | 3 | 241.5 | 32 | -0.00472 | -0.02171 | 0.01017 |
| 28403 | no_feasibility_learning | 32 | 96 | 0.5136 | 0.5512 | 0.02083 | 0.3438 | 0 | 3 | 254.3 | 32 | -0.001644 | -0.01711 | 0.01402 |
| 28403 | no_graph_loss | 32 | 96 | 0.5135 | 0.5542 | 0.01042 | 0.2292 | 0 | 3 | 218.1 | 32 | -0.001783 | -0.01732 | 0.01159 |
| 28403 | no_pair_distance | 32 | 96 | 0.5171 | 0.5551 | 0.01042 | 0.2917 | 0 | 3 | 276.4 | 32 | 0.001873 | -0.009688 | 0.01268 |
| 28403 | no_preference | 32 | 96 | 0.5065 | 0.5514 | 0 | 0.2812 | 0 | 3 | 71.74 | 32 | -0.008703 | -0.01984 | 0.001241 |
| 28403 | preference_only | 32 | 96 | 0.5131 | 0.5573 | 0.01042 | 0.3125 | 0 | 3 | 261.5 | 32 | -0.002182 | -0.01468 | 0.009687 |
| 28403 | real_only_adaptation | 32 | 96 | 0.5076 | 0.5512 | 0.01042 | 0.1562 | 0 | 3 | 227 | 32 | -0.007614 | -0.02243 | 0.006352 |
| 28403 | regression_matched | 32 | 96 | 0.5204 | 0.5498 | 0 | 0.2292 | 0 | 3 | 334.7 | 32 | 0.005124 | -0.007263 | 0.01734 |

## Training: artificial_clean

| seed | arm | queries | draws | best_error | mean_error | support_rate | independent_validity | exact_typed | mean_distinct | seconds | paired_queries | delta_best | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28403 | full | 43 | 129 | 38.28 | 47.74 | 0.1085 | 0 | 0 | 3 | 337.3 | 43 | 0.2791 | -3.395 | 3.767 |

## Pooled disjoint inference confirmation

Only arms present in both disjoint query cohorts are pooled. Counts include every query; error differences pair the common successful query IDs. Elapsed times are descriptive because the cohorts ran under different CPU loads.

| domain | arm | queries | requested | returned | covered | best_error | support_rate | independent_validity | scored_edits | seconds | paired_queries | delta_best | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| artificial | count_repair | 24 | 48 | 21 | 12 | 26.42 | 1 | 0.04762 | 2888 | 445.3 | 12 | 0.1667 | -1.5 | 2.333 |
| artificial | full | 24 | 48 | 27 | 16 | 26.69 | 1 | 0.03704 | 2944 | 491.9 | 16 | 0 | 0 | 0 |
| artificial | gate_repair | 24 | 48 | 24 | 14 | 26 | 1 | 0.04167 | 2920 | 513.5 | 14 | 1 | 0 | 2.714 |
| artificial | no_gate | 24 | 48 | 48 | 24 | 27.12 | 0.1458 | 0.04167 | 1152 | 219.6 | 16 | -6.312 | -12.62 | -0.8125 |
| artificial | no_refine | 24 | 48 | 27 | 16 | 25.94 | 1 | 0.03704 | 2296 | 460.7 | 16 | -0.75 | -3.125 | 1.25 |
| artificial | no_repair | 24 | 48 | 14 | 9 | 23 | 1 | 0.07143 | 336 | 125.9 | 9 | 0 | 0 | 0 |
| artificial | swap_only | 24 | 48 | 23 | 12 | 21.17 | 1 | 0.04348 | 2952 | 325.6 | 12 | -5.833 | -12.92 | -0.8333 |
| molecular | count_repair | 32 | 64 | 23 | 16 | 0.4826 | 1 | 1 | 4464 | 172 | 16 | 0.002577 | -0.008863 | 0.01897 |
| molecular | full | 32 | 64 | 35 | 20 | 0.4823 | 1 | 1 | 4120 | 175.3 | 20 | 0 | 0 | 0 |
| molecular | gate_repair | 32 | 64 | 19 | 13 | 0.4864 | 1 | 1 | 4552 | 212.3 | 13 | 0.002525 | -0.01193 | 0.01802 |
| molecular | greedy_decoder | 32 | 64 | 4 | 4 | 0.5396 | 1 | 1 | 4688 | 172.8 | 4 | 0.07123 | 0.004185 | 0.1386 |
| molecular | no_degree_penalty | 32 | 64 | 4 | 2 | 0.4728 | 1 | 1 | 4632 | 278 | 2 | -0.002637 | -0.004429 | -0.0008442 |
| molecular | no_gate | 32 | 64 | 64 | 32 | 0.4577 | 0.01562 | 0.1719 | 1536 | 54.66 | 20 | -0.02199 | -0.03149 | -0.01286 |
| molecular | no_gate_no_refine | 32 | 64 | 64 | 32 | 0.4763 | 0.01562 | 0.3281 | 0 | 40.54 | 20 | -0.003049 | -0.01308 | 0.006522 |
| molecular | no_refine | 32 | 64 | 35 | 20 | 0.5015 | 1 | 1 | 3280 | 149.3 | 20 | 0.01915 | 0.01389 | 0.0244 |
| molecular | no_repair | 32 | 64 | 3 | 3 | 0.4735 | 1 | 1 | 72 | 39.74 | 3 | 0.007758 | 0 | 0.01256 |
