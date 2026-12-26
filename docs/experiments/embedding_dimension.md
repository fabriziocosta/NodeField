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
will contain the full tables, uncertainty and sampled graphs.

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
