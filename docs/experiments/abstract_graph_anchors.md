# Long-range anchors for AbstractGraph node generation

The earlier feasibility-aligned AbstractGraph representation distinguished
real molecular parts very well, but its stochastic field generated mutually
incompatible node embeddings. The new hypothesis is that long-range
structural anchors make each node role identifiable in the context of the
entire graph, rather than only characterizing its immediate neighborhood.

## Representation and experimental protocol

For every unordered node pair at graph distance (d=1,ldots,6), add an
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
will contain the matched comparisons, interval estimates and rendered candidates.
