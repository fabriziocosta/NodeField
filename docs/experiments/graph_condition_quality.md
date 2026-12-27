# Graph-to-condition observers and graded structural quality

27 December 2026. The generator is held fixed for the observer comparisons.
All methods select from matched candidate pools; actual artificial grammar
error and actual molecular NSPPK relative L2 are independent reporting metrics.
A clean-graph prediction score is not sufficient evidence of useful search.

## Direct graph observer

The upstream AbstractGraph ML class is named `GraphEstimator`. The implemented
`GraphConditionRegressor` uses its AbstractGraphTransformer and a multi-output
RandomForestRegressor, sharing the same node decomposition and label policy.
Neither projected embeddings nor conditioning metadata enter the forest.

### Instance-disjoint artificial, 32 queries × 8 candidates

Clean parameter MAE: neural 0.0007071, forest 0.

| Selection | Actual grammar error | Exact | Violations |
|---|---:|---:|---:|
| first | 9.062 | 50.0% | 28.16 |
| node | 5.406 | 81.2% | 15.19 |
| forest | 5.531 | 81.2% | 15.59 |
| hybrid | 5.406 | 81.2% | 15.19 |
| oracle | 3.406 | 81.2% | 9.31 |

Forest minus neural error: 0.125, paired 95% CI 0.000 to 0.375.

### Condition-disjoint artificial, 51 queries × 8 candidates

Clean parameter MAE: neural 0.04693, forest 0.2985.

| Selection | Actual grammar error | Exact | Violations |
|---|---:|---:|---:|
| first | 38.275 | 5.9% | 39.20 |
| node | 31.098 | 17.6% | 37.47 |
| forest | 32.745 | 13.7% | 34.53 |
| hybrid | 29.922 | 15.7% | 34.41 |
| oracle | 20.804 | 19.6% | 23.92 |

Forest minus neural error: 1.647, paired 95% CI -2.431 to 5.784.

### Molecular, 36 requests × 6 candidates

| Selection | Actual relative NSPPK L2 | Violations |
|---|---:|---:|
| first | 0.6050 | 42.56 |
| node | 0.5925 | 40.17 |
| forest | 0.5975 | 40.14 |
| hybrid | 0.5804 | 41.72 |
| oracle | 0.5460 | 34.83 |


Direct NSPPK re-embedding is both a stronger fidelity signal and faster than
these learned observers on this molecular panel. The learned forest is an
option for opaque conditions, not a replacement for a known exact observer.

## Experiment-trained critics and quality coordinates

The scalar critic, trained on 924 actual decoded training graphs with measured
grammar error, is different from a graph-to-vector regressor. For moment
pooling of the same raw node decomposition, validation selected the critic.
The held-out grammar reduction versus the neural observer was 3.24 points
(95% CI -7.33 to +0.63). In contrast, the graph forests trained on pristine
examples alone did not establish an improvement.

Graded component targets are computed on actual graphs, not inherited from
the requested vectors. On 408 generated graphs from 51 held-out artificial
conditions, the multi-output forest trained on 3,696 real and 924 measured
generated graphs estimated the three interface-aware component qualities
with MAE 0.347 versus 0.682 for the clean-only forest (49% lower). Base parameter
MAE also fell from 1.518 to 1.232. The chosen quality-aware ranking did not
establish a reliable improvement in actual grammar error (paired intervals
include zero). This is evidence for learning a better observer, not yet
proof of better generation.

## Learned per-parameter support

The same-positive-support rule can be expressed by a decomposition rather
than a hard-coded equality test. Connected cycle pairs and terminal arm
pairs (with a third hub stub preserving the branching center) are generic
structural fragments. The default fast hash conflated 3+5 with 4+4 fused
cycles, and 1+3 with 2+2 arms. In the controlled comparison canonical hashing
distinguished every unequal pair: 10/10 cycle pairs and 10/10 arm pairs
rejected, with all ten equal controls accepted. Fast hashing detected 6/10
in each family. Canonical mode is enabled selectively.

Per-parameter scores combine learned support with a component-shape/presence
gate; no degraded example is admitted to the positive feasibility fit.
The requested value (e.g. arm length 3) and the achieved quality (e.g. a
malformed collection of arms) are separate coordinates.

### Per-parameter learned quality on generated graphs

The support-based observer targeted ten coordinates (five observed
parameters, five qualities). Positive support was fit on 3,696 real graphs;
all five mean qualities were exactly 1 on that training set. The 924 generated
training examples had mean qualities 0.494 / 0.592 / 0.992 / 0.382 / 0.888
for cycle length, path length, branch count, arm length and cycle count.

| Training | Actual parameter MAE | Actual quality MAE |
|---|---:|---:|
| Pristine only | 1.520 | 0.458 |
| Pristine + measured experiments | 1.231 | 0.249 |

Validation selected quality weight 4. On the independent 51-condition test
pool, ranking with the mixed observer reduced grammar error from 30.82
(original neural observer) or 31.86 (pristine forest) to 28.49; mean violations
fell from 38.35 or 31.90 to 29.69. The paired grammar difference versus the
neural observer was -2.33 (95% CI -6.06 to +0.98), and versus the pristine
forest -3.37 (95% CI -7.37 to +0.29). Quality observation improves; graph
selection remains promising rather than conclusive.

## Matched generator comparison

A short matched training schedule uses 1,024 pristine examples and, in the mixed arm, an additional 341 deterministic degraded instances. Each arm has identical neural update budgets: 400 initial head, 800 point field, 800 anchored flow and 400 refreshed decoder updates. Both graded arms use the same experimental support/shape mapping (before the final branch-count/arm-length gate refinement). Exact grammar reporting is independent of these choices. No production checkpoint was overwritten.

| Method | Train graphs | Test raw grammar error | Best-of-four error | Exact draws | Violations | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1024 | 53.31 | 42.67 | 0.7% | 89.94 | 115 |
| quality_clean | 1024 | 54.19 | 42.53 | 0.7% | 100.10 | 209 |
| quality_mixed | 1365 | 54.10 | 40.78 | 0.0% | 88.99 | 224 |

The mixed arm changes raw error by +0.78 relative to the original conditioning and -0.09 relative to graded conditioning without counterexamples. This is a single-seed short training study; it does not establish a scaling law or universal effect.

Paired bootstrap across the 36 conditions: mixed minus baseline +0.78
(95% CI -4.66 to +6.59); mixed minus graded pristine-only -0.09
(95% CI -3.63 to +3.51). The mixed arm improves best-of-four by about
1.9 points relative to baseline, but the raw result does not establish
improved conditional generation. Learning to interpret degraded graphs
is more clearly supported than learning to generate better graphs.
