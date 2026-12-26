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
It is optional, controlled by `pair_distance_weight` (zero disables it).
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
