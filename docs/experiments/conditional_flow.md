# Conditional equivariant node-set flow matching

This study asks whether stochastic transport can avoid the incompatible
averages induced by regression on conditions with multiple realizations.
The implementation is described in [architecture](../02_architecture.md)
and is selectable alongside the direct regression field in the training
notebooks. Both use the same fitted representation, context reconstruction,
inventory planner, typed head, and unrestricted decoder.

## Controlled ambiguity test

The [executed flow notebook](../../notebooks/experiments/03_conditional_flow.ipynb)
uses a two-node set with exactly zero sum. Horizontal and vertical arrangements
are equally probable. Both fields train for 1,200 updates on the same
balanced, slightly perturbed observations with the same condition. In 1,024
draws, a sample hits a mode when its permutation-invariant RMSE is below 0.2.

| Sampler | Velocity evaluations | Mean RMSE ↓ | Mode hit | Horizontal | Vertical |
|---|---:|---:|---:|---:|---:|
| Regression | 1 point prediction | 0.490 | 0.0% | 0.0% | 0.0% |
| Euler 2 | 2 | 0.161 | 65.0% | 35.1% | 29.9% |
| Euler 4 | 4 | 0.050 | 92.8% | 47.4% | 45.4% |
| Euler 8 | 8 | 0.028 | 97.5% | 49.1% | 48.3% |
| Heun 4 | 8 | 0.051 | 98.7% | 49.2% | 49.5% |
| Heun 8 | 16 | 0.030 | 99.5% | 49.7% | 49.8% |

This establishes the mechanism on a deliberately ambiguous set distribution;
it does not establish an improvement in molecular or graph reconstruction.

## Initial matched graph comparison

Both fields start from fresh weights, use the same frozen fitted encoder,
head, conditioning readout, and inventory planner, and train on 11,179 ZINC
molecules or 1,000 artificial graphs for 1,600 updates. Here the artificial
split is instance-disjoint (not class-disjoint). Four raw draws for each of
64 held-out references are evaluated; no sampling rejection, repair, or
test-directed candidate selection is used.

| Domain / field | Mean independent error ↓ | Best of 4 ↓ | Any feasible / 64 | Embedding spread | Exact grammar |
|---|---:|---:|---:|---:|---:|
| Molecular regression | 0.597 | 0.558 | 8 | 0.141 | — |
| Molecular global flow (Euler 6) | 0.623 | 0.569 | 9 | 0.755 | — |
| Molecular conditional-mean flow | 0.626 | 0.574 | 8 | 0.761 | — |
| Molecular typed conditional flow | 0.614 | 0.564 | 12 | 0.746 | — |
| Artificial regression | 11.871 | 4.688 | 39 | 0.037 | 41.0% |
| Artificial global flow | 50.418 | 34.688 | 0 | 0.098 | 0.0% |
| Artificial conditional-mean flow | 48.191 | 35.031 | 2 | 0.095 | 0.0% |
| Artificial global raw-loss flow | 49.523 | 35.328 | 0 | 0.096 | 0.0% |
| Artificial conditional-mean raw-loss flow | 49.012 | 35.359 | 0 | 0.094 | 0.0% |

Mean error is relative NSPPK L2 for molecules, and independent grammar error
for artificial graphs. Embedding spread is pairwise optimal-matching RMSE
within the four draws for a condition. The initial flow substantially
increases spread and graph diversity, but not sufficiently *useful* diversity.
The unconditional/global prior, learned conditional mean and raw-coordinate
velocity loss do not solve the artificial failure. The typed prior is a
modest molecular improvement over the global prior, not a clear win over
regression.

See also [conditional prior](../../notebooks/experiments/04_conditional_flow_prior.ipynb)
and [flow refinements](../../notebooks/experiments/05_flow_refinements.ipynb).

## Efficiency: batch nearby populations

For 256 MPS proposals sampled with the same noise and fitted field,
size grouping with at least 80% quadratic attention utilization reduced
the number of sequential solver groups. Median of four warm timed passes
(excludes discrete decoding and repair).

| Domain | Exact sizes | Padded groups | Exact-size proposal time | Bucketed proposal time |
|---|---:|---:|---:|---:|
| Molecular | 4 | 1 | 0.220 s | 0.207 s |
| Artificial | 12 | 3 | 1.447 s | 0.427 s |

The maximum node-coordinate discrepancies were 7.6e-6 and 3.1e-4 respectively,
and all 24 matched decoder outputs per domain were identical. MPS
floating-point roundoff and learned context correction can differ slightly
with batch shape. These are measured proposal timings under concurrent Mac
workloads, not full-generation or universal speedup claims.

## Anchored stochastic flow

The [anchored-flow experiment](../../notebooks/experiments/06_anchored_flow.ipynb)
begins with the already trained joint regression proposal as a frozen
conditional source. Gaussian perturbations are attached to its centers using
independent assignment keys and a category-wise permutation; the transition
field is pathwise permutation-equivariant. Its velocity field trains for
1,600 additional steps. Compare with 1,600 additional steps of regression and
global-prior flow (3,200 total field training updates for each path). The head
remains fixed. Anchored flow uses four Euler steps plus one anchor evaluation.

| Domain / field (test) | Independent error ↓ | Best of 4 ↓ | Any feasible / 64 | Embedding RMSE ↓ | Embedding spread | Exact grammar |
|---|---:|---:|---:|---:|---:|---:|
| Molecular regression continued | 0.603 | 0.561 | 6 | 0.630 | 0.156 | — |
| Molecular global flow continued | 0.617 | 0.563 | 9 | 0.800 | 0.698 | — |
| Molecular anchored flow | 0.602 | 0.553 | 11 | 0.745 | 0.616 | — |
| Artificial regression continued | 12.969 | 6.891 | 31 | 0.078 | 0.035 | 39.5% |
| Artificial global flow continued | 47.922 | 34.109 | 1 | 0.094 | 0.090 | 0.0% |
| Artificial anchored flow | 13.191 | 7.109 | 36 | 0.056 | 0.045 | 43.0% |

For artificial graphs, transporting a structured source rather than independent
global Gaussian particles restores useful generation. It reduces embedding
RMSE 28% versus the matched continued regression and modestly improves
exact grammar rate and feasible-query coverage, although mean grammar error
and the best-of-four error are fractionally worse. Because the grammar checks
coarse motif categories, the exact-topology and exact-grammar scopes should
not be conflated with matching every arbitrary within-motif color.

A validation-selected sampling-budget/temperature study on 48 molecular
validation queries chose four Euler steps and temperature one. On two
independent stochastic repeats over the same 64 test queries:

| Seed | Regression mean / best-of-4 L2 | Anchored mean / best-of-4 L2 | Regression any feasible | Anchored any feasible |
|---|---:|---:|---:|---:|
| 291 | 0.603 / 0.561 | 0.602 / 0.553 | 6/64 | 11/64 |
| 292 | 0.596 / 0.550 | 0.603 / 0.558 | 12/64 | 12/64 |

The molecular anchor provides greater node-set diversity at similar fidelity;
these paired stochastic repeats do not establish a consistent fidelity win.
The simple regression remains the default until stronger evidence supports
a replacement. The optional `NodeField.fit_flow` method trains an anchored
flow with the existing fitted decoder and representation.
