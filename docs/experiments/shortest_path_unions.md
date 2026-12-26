# Unlabeled shortest-path-union anchors

The existing distance-pair anchors give each endpoint the identities
(or structural signatures) of nodes at specified graph distances. This
experiment asks whether participation in the full geodesic corridor
adds genuinely different structural localization. A central node may
belong to many shortest-path unions even if its local radius-one
structure and endpoint distance histogram resemble another node.

We use the exact AbstractGraph composition
`compose(union_of_shortest_paths(length=interval), unlabel())`.
For each endpoint pair it forms the union of all equal-length shortest
paths; there is no arbitrary choice among multiple routes through cycles.
The upstream operator deduplicates identical mapped subgraphs. A
four-cycle therefore produces the complete cycle when opposite endpoints
are considered. Each member, including internal path vertices, receives
a count of the unlabeled fragment hash. Features from separate intervals
are in separate hash blocks. The original labeled features and exact
conditioning information are retained.

## Controls

- Molecular: fixed 2,048 training molecules, 32 validation cases, 64
  held-out cases × three independent raw proposals, 64-dimensional node
  embeddings. Strong graph loss .14, auxiliary pair-distance weight .7,
  restored validation-best weights. Compare labeled pair anchors against
  adding the unlabeled short union (1–4), adding banded unions
  (1–2, 3–4, 5–7, 8–12), and replacing labeled endpoint pairs by those
  unions. Operator block weight .5 prior to the same SVD dimension.
- Artificial: fixed condition-disjoint 3,696 training graphs, 64
  validation graphs and 38 held-out condition classes, same 32-dimensional
  embedding and longer training schedule. The original local structural
  decomposition already includes unlabeled shortest-path unions from
  1 to 4 edges. Test whether adding longer intervals 5–7, 8–12, 13–20
  helps, and compare the complete multiscale set.
- The generic typed decoder, learned support estimator, external condition
  and independent graph score remain unchanged. No repair or filtering
  enters the primary comparison.

See [Notebook 15](../../notebooks/experiments/15_shortest_path_unions.ipynb)
for the exact operator example, measured ablations, and rendered graphs.

A simple counterexample to redundancy with endpoint-distance counts alone:
in the connected graph with edges (0,1), (1,3), (1,4), (2,3), (2,4),
(3,4), vertices 1 and 3 each have three vertices at distance one and
one at distance two. Yet their memberships in length-two shortest-path
union fragments are 3 versus 2. Thus this operator contributes
structurally different information in principle. The comparison against
the full existing decomposition is necessary because radius-two
neighborhoods and cycle features can also resolve this example.

## Molecular results

| Feature configuration, same strong objective | Raw RDKit valid | Learned support | Unsupported count | Independent NSPPK L2 | Added union projection share |
|---|---:|---:|---:|---:|---:|
| Labeled endpoint pair baseline | 74.5% | 13.5% | 22.03 | .634 | — |
| + Short unlabeled unions (1–4) | 62.0% | 13.0% | 23.97 | .621 | 4.4% |
| + Multiscale unlabeled unions (1–2, 3–4, 5–7, 8–12) | 75.5% | 9.9% | 21.45 | .633 | 17.7% |
| Multiscale unions instead of labeled pairs | 64.6% | 12.5% | 25.67 | .625 | see notebook |

The short block improves independent condition error by .013 (paired
bootstrap interval −.026 to −.001) but decreases raw validity by 12.5
percentage points (−21.4 to −3.7). The banded block has much larger
projection share and nearly all its energy is recoverable (98.5%); it
does not produce a clear overall improvement over the strong pair
baseline. Replacing endpoint pairs by the union instead preserves much of
the structural support and fidelity while reducing chemical validity.
The unlabeled operator is useful as a configurable structural prior but
is not a justified universal default.

For artificial graphs, the long-range union extension currently has mean
grammar error 47.96, exact recovery 3.5%, learned support 11.4%.
The matched strong exact-pair baseline has 45.85, 0% and 7.9%, respectively;
the earlier local unlabeled baseline has 40.41, 5.3% and 11.4%. This is
a trade-off rather than established compositional improvement.

### Practical repair comparison on molecules

One fresh raw proposal on each of 32 common held-out conditions, with
up to 24 scored generic feasibility repairs:

| Representation | Raw valid | Raw learned support | Accepted after repair | Valid after repair or raw | NSPPK L2 |
|---|---:|---:|---:|---:|---:|
| Labeled endpoint pairs | 25/32 | 5/32 | 23/32 | 29/32 | .594 |
| + Short unions | 16/32 | 9/32 | 18/32 | 20/32 | .589 |
| + Multiscale unions | 24/32 | 6/32 | 19/32 | 26/32 | .602 |

The richer union combinations have not improved practical learned-support
acceptance over the matched labeled-pair baseline at this budget.
RDKit is used exclusively to report chemical validity.
