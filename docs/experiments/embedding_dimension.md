# Embedding dimension and graph construction

The dimension of a structural representation controls a tradeoff: more
coordinates preserve more distinctions, but make the distribution of node
sets harder to learn. This study varies the fitted SVD width while keeping
the rest of the anchored-flow construction algorithm fixed.

## Protocol

The initial comparison uses 2,048 molecular training cases from the saved
scaffold-separated ZINC split (15–18 heavy atoms) and 1,000 artificial training
graphs from the saved instance-disjoint split (32 structural parameter
combinations). Each arm re-fits the representation, scaler, planner, context
reader, graph head, joint anchor and flow; the graph head is then adapted using
a 50/50 mixture of real and sampled node sets. The hidden width is 128, three
field layers, four Euler integration steps, and the usual temperatures
(1.0 molecular, 0.25 artificial). The fixed schedule is 600 graph-head updates,
1,000 joint regression updates, 800 anchored-flow updates and 400 adaptation
updates; no early stopping or interleaved experimental feasibility learning.
All dimensions use the same split and neural seed.

The 2,048-dimensional NSPPK condition enters the molecular network unchanged.
Only the additive context target and rooted NSPPK node features are projected.
The two molecular projections have the same requested width, hence the field
contains twice that width. The artificial model uses one projection and the
five-dimensional conditioning parameters unchanged.

Evaluation uses matched independent validation (32 requests, two raw draws)
and held-out test (64 requests, three raw draws), without rejection or repair.
The support estimator fitted in the original training split is reused *only
for evaluating* the same structural policy in all arms. The intervention
using actual observed node embeddings and actual graph totals isolates the
representation and head from the learned field; the category inventory remains
estimated. All decoder success/validity rates cover the full request budget.
Molecular relative L2 is computed among decoded candidates, with decode
coverage reported separately.

The [executed notebook](../../notebooks/experiments/11_embedding_dimension.ipynb)
contains the full tables, query-cluster uncertainty and sampled graphs.

## Initial matched sweep: five widths in both domains

All ten arms completed, decoding every one of 192 held-out proposals per arm.

### Molecular graphs

| SVD width | Actual node dim | Node energy retained | Graph energy retained | True-node L2 ↓ | Generated L2 ↓ | Best-of-three L2 ↓ | Raw RDKit valid | Any valid / 3 | Raw support pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 34.8% | 84.8% | .553 | .591 | .552 | 40.1% | 71.9% | 10.9% |
| 16 | 32 | 38.0% | 85.9% | .488 | .599 | .566 | 32.3% | 59.4% | 7.8% |
| 32 | 64 | 41.3% | 86.9% | .473 | .598 | .560 | 30.7% | 59.4% | 8.3% |
| 64 | 128 | 45.5% | 88.3% | .498 | .606 | .564 | 40.1% | 70.3% | 8.9% |
| 128 | 256 | 51.4% | 89.8% | .506 | .616 | .573 | 43.8% | 73.4% | 7.8% |

The larger representation retains much more local feature energy, but
the field does not automatically learn to generate its higher-dimensional
node states. The true-embedding intervention has its lowest L2 at width 32,
while the best generated L2 and best-of-three error occur at width 8. Head
edge average precision on observed versus generated nodes changes from
.857/.377 at width 32 to .849/.233 at width 128. Increasing width therefore
does not monotonically improve the downstream condition match.

Compared with width 32, width 128 has +13.0 percentage points RDKit validity
(95% paired query-bootstrap interval +3.1 to +22.4) and **worse** mean NSPPK
L2 by .018 (interval +.006 to +.030). Width 8's validity advantage of +9.4
points has interval −1.6 to +19.8; its L2 difference −.008 has interval
−.019 to +.003. Do not call the latter a confirmed improvement without
the larger-data experiment. The shape of this tradeoff also illustrates
why mere chemical validity is not enough.

### Artificial graphs

| SVD/node width | Node energy retained | True-node grammar error ↓ | Generated grammar error ↓ | Best of three ↓ | Raw exact grammar | Any exact / 3 | Raw support pass |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 98.4% | .703 | 11.964 | 8.609 | 39.6% | 51.6% | 41.1% |
| 16 | 99.4% | .656 | 9.635 | 6.438 | 45.3% | 57.8% | 45.3% |
| 32 | 99.8% | .016 | 11.156 | 7.891 | 50.5% | 62.5% | 50.5% |
| 64 | 100.0% | .656 | 9.615 | 3.891 | 45.3% | 59.4% | 45.3% |
| 128 | 100.0% | .156 | 8.417 | 4.359 | 46.4% | 57.8% | 46.4% |

Nearly all raw feature energy is already preserved at small widths, which
does not mean every discriminative structural detail is preserved. Width
128 reduces mean grammar error by 2.74 versus 32 (95% interval −5.29 to
−.31); width 32 has the highest exact-match rate. Width 8 loses 10.9
percentage points exact grammar compared with 32 (−18.8 to −3.1). The
true-embedding control remains close to perfect across widths, showing
that the main residual error is the field, not representational compression.

### Efficiency and model selection

| Width | Molecular neural training (s) | Artificial neural training (s) | Molecular neural proposal (s / 192) | Artificial neural proposal (s / 192) |
|---:|---:|---:|---:|---:|
| 8 | 73.2 | 89.1 | .650 | 1.026 |
| 16 | 79.9 | 94.5 | .195 | .893 |
| 32 | 92.8 | 115.7 | .267 | .602 |
| 64 | 93.9 | 106.1 | .181 | .774 |
| 128 | 125.4 | 151.8 | .758 | .996 |

The training time includes anchor, flow and head adaptation; representation
and context preparation, MILP decoding and feasibility scoring are separate.
Wall times are approximate under concurrent Mac workloads. The widest
models require extra training, with no uniform quality advantage. Fixed
hidden width and update count intentionally control the current architecture;
a wider hidden network or additional iterations might exploit higher
dimensional representations better.

Validation mean error selects width 8 for molecules (.568 versus .596 at
32) and width 16 for artificial graphs (9.266 versus 11.234 at 32), retaining
roughly comparable validation validity/exactness. The validation set has
only 32 queries, so use an independent confirmation instead of changing the
production default from this single sweep.

## Independent confirmation with more data and unseen conditions

The validation-selected widths (8 molecular, 16 artificial) were compared with
32 using a fresh model seed (731), a longer schedule (800 head, 1,600 anchor,
1,200 flow and 600 adaptation updates), and held-out requests outside the
initial measurement panel. The molecular models use all 11,179 training
molecules and 36 remaining held-out references. Artificial models use the
larger 3,696-graph condition-disjoint grid (308 training classes; the test
contains 38 distinct unseen structural parameter combinations outside the
previous diagnostic panel). Three raw draws per reference, no repair.

| Domain / width | True-embedding error ↓ | Generated error ↓ | Best-of-three ↓ | Raw valid/exact | Any valid/exact / 3 | Raw support pass | Neural training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Molecular 8 | .547 | .597 | .557 | 38.9% | 66.7% | 9.3% | 113.4 s |
| Molecular 32 | .487 | .597 | .554 | 48.1% | 75.0% | 9.3% | 156.9 s |
| Artificial 16 | 9.289 | 40.079 | 30.079 | 5.3% | 10.5% | 15.8% | 193.6 s |
| Artificial 32 | 8.842 | 40.412 | 31.184 | 5.3% | 7.9% | 11.4% | 222.6 s |

Molecular error is actual NSPPK relative L2; artificial error is the
independent grammar score. All 444 raw proposals were decoded. Molecular
width 8 differs from 32 by −.0001 L2 (95% paired query interval −.0233
to +.0251) and −9.3 percentage points raw RDKit validity (−22.2 to +3.7).
Artificial width 16 differs by −.33 grammar error (−6.84 to +6.25) and
zero exact-grammar percentage points (−8.8 to +8.8). Neither comparison
establishes a quality improvement. The reduced widths are cheaper to train:
about 28% lower molecular neural training time and 13% lower artificial
neural training time in these concurrent runs.

**Recommendation:** retain the current width 32 for general-purpose molecular
generation, with width 8 as an efficient option if NSPPK fidelity and training
cost matter more than raw chemical validity. Width 16 is a sensible lower-cost
artificial configuration; it does not solve generalization to unseen structural
classes. Width 128 is an interesting exploratory setting, but its initial
validity/grammar-error improvements are traded against fidelity/exactness and
were not independently confirmed. Do not automatically raise dimension simply
because more information is retained. The evidence points toward better
learning of compatible node configurations rather than unrestricted increases
in the embedding width.

## Does NSPPK implicitly encode oxygen rings?

On the separate fully fitted width-32 molecular model (11,179 training
molecules), select 11 held-out molecules with oxygen in a ring and 11 without,
paired by oxygen count and cycle rank two, with node count matched as closely
as possible. Oxygen in a ring means incident to a non-bridge edge; this
property does not depend on choosing a particular cycle basis.

A classifier trained on 4,096 real training molecules predicts that property
from either atom/bond inventory descriptors or raw NSPPK features, with no
explicit cycle decomposition in the NSPPK features:

| Features | Balanced accuracy | ROC AUC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| Node/bond inventory, totals and cycle rank | 63.6% | 0.661 | 90.9% | 36.4% |
| Raw NSPPK | 86.4% | 0.942 | 81.8% | 90.9% |

Both classifiers use class-weighted regularized logistic regression.
The matched diagnostic cohort is small, but the result indicates that
overlapping rooted neighborhoods, pair distances and connecting short paths
contain information about ring membership beyond size and composition.

The generator is not yet extracting all that information. Eight draws for
each target (176 proposals) have cycle rank two in all decoded graphs,
as expected from the supplied counts and connected decoder. Raw generated
oxygen-ring presence is 40.9% for the 11 positive targets and 37.5% for
the 11 negative targets. After the same bounded 24-evaluation feasibility
repair (3,024 scored edits overall), these are 43.2% and 28.0% among the
eight queries in each group with accepted candidates, respectively. This
is a success-conditioned measurement; compare coverage as well: 37 of 88
positive proposals and 46 of 88 negative proposals were accepted, all
RDKit-valid. Repair has an explicit structural feasibility decomposition
including cycles but no target-specific oxygen-ring oracle.

The distinction matters: the information is available in NSPPK, but
correctly realizing it is a harder inverse problem. The cycle-rank
observation is guaranteed by inventory and connectivity; oxygen-ring
membership is not.
