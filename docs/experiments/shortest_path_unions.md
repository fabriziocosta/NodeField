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
