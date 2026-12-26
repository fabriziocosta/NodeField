# Long-range anchors for AbstractGraph node generation

The earlier feasibility-aligned AbstractGraph representation distinguished
real molecular parts very well, but its stochastic field generated mutually
incompatible node embeddings. The new hypothesis is that long-range
structural anchors make each node role identifiable in the context of the
entire graph, rather than only characterizing its immediate neighborhood.

## Representation and experimental protocol

For every unordered node pair at graph distance 1–6, add an
endpoint-pair feature to both node vectors. Use the distance as an explicit
feature block. This matters because hashing the induced subgraph of two
nonadjacent vertices alone cannot distinguish distance two from distance six.
Endpoint labels, degrees, local-neighborhood signatures, or aggregated
remote abstract-fragment participation can describe the pair. Artificial
structural variants ignore node and edge labels. All features are invariant
to node identifiers, row-equivariant under permutation, and compatible
with additive conditioning.

The initial molecular comparison fixes the raw NSPPK condition, neural
architecture, nonlinear context readout, 64-dimensional node representation,
support policy and 2,048 training molecules. The training budget is the
same as the earlier representation study (600 graph-head, 1,000 point-field,
800 flow, 400 sampled-head updates). The real reference, not the generated
graph, supplies the condition; all 64 held-out requests receive three raw
draws, with no feasibility filtering or repair. An additional exact-sum
arm defines the condition from the augmented raw AbstractGraph node features
instead of NSPPK and uses the same 32+32 projected node coordinates. Its
native descriptor error must not be compared numerically to the error in
the original descriptor.

The artificial condition-disjoint comparison uses 3,696 training graphs,
38 held-out parameter combinations, 32-dimensional embeddings and the
same longer training schedule as the independent dimension confirmation.
No structural parameters enter the decomposition.

## Initial molecular result: endpoint labels at distances 1–6

| Fixed NSPPK condition, learned context | True-node RDKit valid | True-node feasible | Raw RDKit valid | Raw feasible | Mean unsupported count ↓ | Actual NSPPK L2 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Feasibility fragments only | 67.2% | 54.7% | 24.5% | 3.1% | 39.27 | .617 |
| + endpoint label pairs, distances 1–6 | 73.4% | 60.9% | 46.4% | 8.9% | 28.03 | .606 |
| NSPPK embeddings (reference) | 34.4% | 23.4% | 46.9% | 10.4% | 24.09 | .598 |

All 192 proposals decoded. Against feasibility fragments alone, the
matched query-cluster bootstrap gives +21.9 percentage points of chemical
validity (95% interval +12.0 to +31.8), +5.7 points of learned feasibility
(+1.6 to +10.4), and −11.24 violations (−16.01 to −6.57). Independent NSPPK
error changes by −.011 (−.033 to +.007); the fidelity difference is not
established. Long-range label pairs improve the generative usability of
the structural representation without making its true-node decoder worse.

## Initial exact AbstractGraph sum condition

| Exact additive conditioning | True-node feasible | Raw RDKit valid | Raw feasible | Mean unsupported count ↓ |
|---|---:|---:|---:|---:|
| Sum of feasibility fragments | 54.7% | 18.2% | 3.1% | 40.70 |
| Sum of fragments and distance pairs | 64.1% | 25.0% | 4.7% | 31.87 |

The raw descriptor changes from 2,048 to 3,584 coordinates; it is not
meaningful to compare its native relative L2 directly. The independent
NSPPK cross-descriptor audit of a new raw sampling repeat gives .589
for the augmented sum condition versus .610 for the earlier plain sum,
with 28.6% versus 18.2% chemical validity and 3.6% versus 2.6% support
passes. This is a useful direction, but not yet a reliable improvement
in feasibility.

The [executed research notebook](../../notebooks/experiments/13_abstract_graph_anchors.ipynb)
contains the matched comparisons, interval estimates and rendered candidates.

## The literal AbstractGraph operator and pair-distance learning

The explicit domain prior for each inclusive interval is

```python
compose(combination(number_of_elements=(2, 2), distance=(lo, hi)), node())
```

The representation keeps the mapped singleton labels and, at distance one,
the induced edge (including its label). We concatenate separate hash blocks
for each interval. For efficiency the implementation materializes the union
of pairs once, then assigns each pair to every matching interval; unit tests
verify exact equality to independently applying the operators, including
overlapping intervals. The public wrapper is independent of the original
node decomposition:

```python
from nodefield import DistancePairNodeTransformer

node_transformer = DistancePairNodeTransformer(
    original_node_transformer,
    intervals=((1, 1), (2, 2), (3, 3), (4, 4), (5, 7), (8, 12)),
    endpoint_context="operator",
    pair_nbits=8,
    use_labels=True,
    use_edge_labels=True,
)
```

Both this representation and its exact sum can be supplied to the same
NodeField graph adapter; the conditioning computation can instead remain
opaque. No cycle or branching parameter is encoded directly.

The pair-distance auxiliary loss predicts the shortest-path class of every
unordered pair of nodes from the same symmetric pair context used by the
edge decoder. Classes are exact distances 1–6 and one overflow class.
This auxiliary objective is trained on real graphs and during node-field
training; it does not constrain the MILP to realize the predicted distances.
The experiment explicitly varied `pair_distance_weight` (zero disables it).
Following this study, new models default to weight 0.7 and distances 1–6;
this is a training-only default, not distance-guided reconstruction.
The new head uses only 903 additional parameters at the tested model width.

| Molecular, fixed NSPPK condition | RDKit valid | Learned feasible | Unsupported count ↓ | Actual NSPPK L2 ↓ |
|---|---:|---:|---:|---:|
| Local feasibility fragments | 24.5% | 3.1% | 39.27 | .617 |
| Labels at distances 1–6 | 46.4% | 8.9% | 28.03 | .606 |
| Literal operators, distances 1–6 | 26.0% | 4.7% | 38.59 | .617 |
| Literal operators + distance head | 59.9% | 9.4% | 25.58 | .625 |
| NSPPK embeddings, learned context | 46.9% | 10.4% | 24.09 | .598 |

On the 64 common held-out references, adding the distance head to the
literal operators increases raw RDKit validity by 33.9 percentage points
(query-cluster bootstrap 95% interval +26.6 to +42.2) and decreases
unsupported-fragment count by 13.02 (−18.45 to −7.83). Compared with the
NSPPK embedding baseline, raw validity improves by 13.0 points (+2.6 to
+24.5), but realized NSPPK L2 increases by .027 (+.012 to +.043).
Thus the structural representation is a promising alternative, not a
universal replacement: better validity is not better conditioning fidelity.

A separate inference-only experiment uses 64 additional candidate scores
to rewire the same raw graph, without changing its node or edge-type
inventory. Each candidate is scored using negative log edge probability,
degree agreement and optionally the predicted all-pair distance likelihood.
The distance weight .75 was selected by independent validation support rate.
On a new sampling repeat, it increases raw learned support slightly
(10.9% to 12.0%, versus 10.9% for budget-matched edge-only search) but reduces
RDKit validity (62.5% to 46.9%, versus 63.0% for edge-only). This is evidence
against optimising the noisy distance head directly at inference. Its
stronger role is as a training regularizer. The production decoder is
unchanged.

### Efficient exact construction

For the concrete AbstractGraph node transformer, the base decomposition
and the pair decomposition now execute together in the same independent
graph worker. Unlike two separate parallel passes, this avoids repeatedly
reconfiguring worker pools. On a 512-molecule, four-batch smoke benchmark
with three CPU workers, the fused path took 19.0 seconds versus 25.8
seconds for separate passes (27% less elapsed time under concurrent
experiment load), producing exactly equal sparse feature matrices.
Other supplied transformers retain their own batched transformation
semantics. This change does not alter any feature or trained model.

## Are the anchors actually distinguishing nodes?

We checked exact typed rooted isomorphism on every pair in 64 held-out
molecules and 38 held-out artificial graphs. An ambiguous pair is a pair
of non-equivalent node roles with equal features. The projected check
uses an absolute Euclidean tolerance of 1e-5. These are diagnostics on
actual graphs, not on the generated candidates.

| Domain / representation | Non-equivalent pairs | Equal raw rows | Equal projected rows | Near-ties in projected space |
|---|---:|---:|---:|---:|
| Molecules, local fragments | 8,355 | 4 | 4 | 4 |
| Molecules, exact label pairs | 8,355 | 0 | 0 | 1 |
| Molecules, literal operator | 8,355 | 0 | 0 | 1 |
| Molecules, multiscale operator | 8,355 | 1 | 1 | 2 |
| Artificial, unlabeled structural baseline | 7,059 | 566 | 566 | 574 |
| Artificial, unlabeled neighborhood pairs | 7,059 | 565 | 565 | 565 |
| Artificial, unlabeled literal operator | 7,059 | 565 | 565 | 565 |
| Artificial, labeled literal operator | 7,059 | 0 | 0 | 22 |

Near-ties are distances below one tenth of the within-graph median distance
between distinct roles. None of these features split an automorphic typed
node pair. Of the 566 unresolved artificial pairs in the structural
baseline, 161 have the same node label; merely adding each node's own
label cannot resolve those. This verifies that distance-indexed pair
labels inject useful structural distinctions. In molecules, the local
decomposition already distinguishes nearly all exact roles, so the
improvement from pair anchors is better global relational information,
not primarily the elimination of exact feature collisions.

### Where the predicted geometry is lost

| Pair-distance auxiliary head | Actual node inputs: exact distance class | Generated node inputs: reference-aligned class |
|---|---:|---:|
| Molecular exact operators | 86.8% | 23.3% |
| Molecular multiscale operators | 83.9% | 23.9% |
| Artificial neighborhood pairs | 93.3% | 64.7% |

The generated node sets are aligned to the particular held-out reference by
Hungarian matching, for diagnostics only, and all these requests had the
correct size. Exact distances 1–6 and an overflow class are measured.
The reference alignment is not part of generation. It can penalize
legitimate alternative graphs when a condition is non-identifying. Even
with that caveat, the gap alongside raw graph violations identifies the
conditional generation of a coherent node set as the bottleneck, rather
than the ability of the head to interpret actual embeddings.

### Practical learned-feasibility filtering and repair

On 32 common held-out molecular requests (a fresh raw draw on each),
the generic decoder tries at most 24 scored repairs on each unsupported
graph. The feasibility estimator never sees a chemical validity oracle.

| Raw representation | Raw valid | Raw supported | Supported after repair | RDKit-valid after repair or raw | All-request NSPPK L2 |
|---|---:|---:|---:|---:|---:|
| NSPPK | 16/32 | 3/32 | 14/32 | 20/32 | .590 |
| Local feasibility fragments | 10/32 | 1/32 | 11/32 | 13/32 | .596 |
| Manual exact label pairs | 13/32 | 4/32 | 9/32 | 13/32 | .608 |
| Literal exact pairs + distance head | 23/32 | 3/32 | 17/32 | 26/32 | .590 |

All supported endpoints in this sample were RDKit-valid. This is an
illustrative practical comparison, not conclusive evidence of a higher
support pass rate than NSPPK; 32 queries give substantial uncertainty.
Failures retain the raw candidate for all-request error reporting.

## Multiscale and capacity follow-up

Coarser intervals are not uniformly superior to exact distances. In the
fixed-NSPPK comparison without the distance head, intervals 1, 2, 3, 4,
5–7, 8–12 increase raw validity from 26.0% to 33.9%, but this difference
is not established by the paired bootstrap. With the auxiliary head,
they reduce raw RDKit validity from 59.9% to 44.3% while raw learned
support changes from 9.4% to 10.9%; realization error is essentially
unchanged (.625 versus .626). Using graph weight .14 instead improves
both exact and multiscale operator models: 73.4% and 63.0% raw validity,
13.0% and 14.1% learned support, respectively.

For the condition-disjoint artificial domain, the unlabeled local baseline
has mean grammar error 40.41, exact recovery 5.3% and support 11.4%.
Labeled operators alone distinguish the underlying node roles but
the generation metrics remain close to the baseline. For example exact
labeled pairs produce grammar error 41.46, 3.5% exact recovery and 15.8%
support; the long-band auxiliary variant gives 40.86, 3.5% and 10.5%.
Thus the stronger descriptions do not by themselves resolve the field's
ability to generate novel combinations. We retain both labeled and
unlabeled options, with the same general decoder.

See the [learning-curve study](learning_curve.md) for the larger model,
training-size, and gradient-balance results that identify stronger
structural supervision as more effective than increasing width alone.

### AbstractGraph sum condition at higher latent dimension

Using the exact sum of labeled operator features as the external condition,
and increasing the two projected blocks from 32+32 to 64+64 coordinates
while strengthening the graph objective to .14, improves raw generation
from 26.6% validity and 5.2% support in the smaller auxiliary exact-operator
sum model to 46.9% and 9.4%. The independent cross-descriptor repeat has
46.4% validity, 7.8% learned support and .598 NSPPK L2. True-node
reconstruction attains 78.1% learned support on those references.

Because both latent dimension and graph supervision change, this is
a combined configuration improvement, not an isolated dimensional
effect. It is promising evidence that an entirely AbstractGraph-defined
conditioning and node representation can approach the original short
NSPPK baseline, but not yet the stronger fixed-NSPPK-condition model.
