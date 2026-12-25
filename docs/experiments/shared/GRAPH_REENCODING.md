# Graph-space re-encoding

## What problem does this solve?

A generated set of node vectors, a predicted degree distribution, and
predicted edge probabilities need not describe the same realizable graph.
The integer decoder reconciles degree and edge constraints, but even a
perfect fit to its predicted degrees may produce the wrong local structure.
Conversely, generated node vectors may lie slightly off the space of
representations of valid graphs.

Re-encoding uses the **same fixed encoder that produced the training vectors**
to test a concrete graph against the target generated vectors. Starting with
a decoded graph, it proposes discrete edge edits, rejects invalid edits,
re-encodes valid candidates, and returns the best graph visited. It is an
approximate projection onto the set of realizable graphs, not a neural
decoder retraining procedure. The original decoder or any domain-aware
initializer can provide the starting graph.

```text
requested condition
        │
conditional node-vector generator
        │
target node vectors + optional degree/edge predictions
        │
initial constrained graph decoder
        │
        ▼
  propose edge edits ──► hard validity checks
        ▲                       │
        │                       ▼
  select promising states ◄─ re-encode and compare
        │
        ▼
  best valid graph visited + diagnostic report
```

## Objective and conditioning

For graph `G`, let `E(G)` be the matrix of node embeddings in the fitted
coordinate system. Let `Z` be the generated target node vectors; `C(G)` and
`c` are optional graph-level encodings/conditions in a common coordinate
system. The default objective is

```text
loss(G) = mean_node_feature_squared_error(E(G), Z)
        + condition_weight * mean_condition_squared_error(C(G), c)
        + edge_weight * mean_Bernoulli_negative_log_likelihood
        + degree_weight * mean_categorical_degree_negative_log_likelihood
```

Each term is independently normalized by its number of entries. Optional
nonnegative feature weights are normalized to sum to one within the node
or condition representation. Use the fitted scaler for **both** the target
and candidate encodings. Never fit or normalize against test graphs during
reconstruction. Missing optional priors contribute zero. With edge and
degree weights zero, the frozen encoder, rather than an independent neural
edge or degree prediction, defines the search objective. Nonzero prior
weights regularize the inverse problem; they are not presumed independent
probabilistic evidence.

Node identities are fixed by default. If two or more slots are semantically
interchangeable, an optional constrained Hungarian assignment aligns a
candidate's node vectors with their targets. The assignment minimizes the
node-vector loss; the *full* objective (including priors and additional hard
constraints) is then compared for the assigned and unassigned graph.
This is not a joint optimal assignment under all objective terms.

Conditions have two roles:

- The node-vector generator is already conditioned on the requested graph
  context. No extra condition weight is needed for that part.
- Re-encoding can independently penalize an unmet condition. For example,
  if the requested number of triangles is three, the optimizer compares
  the reconstructed graph's triangle count with three as well as its node
  embeddings. This provides post-decoder steering, **not** evidence that
  the learned generator alone has generalized to an unseen condition.

Node/edge counts, connectivity (by default), fixed pairs and the edge-type
inventory (by default) are hard constraints, not tuning weights. A caller
may supply a hard domain validity predicate. All accepted candidates,
including any node reassignment, pass the predicate. Infeasible initial
graphs are rejected; the search cannot repair a graph that has not first
been brought into the feasible set. The search keeps a best-so-far solution
even when exploring a worse intermediate state.

## Modular API

The low-level search uses NumPy arrays; it does not depend on PyTorch,
NetworkX or any particular learned decoder. The NetworkX adapter is
separate.

| Component | Responsibility |
|---|---|
| `EmbeddingObjective` | Batches re-encoding, scaled feature loss, conditions and optional priors. |
| `FunctionalObjective` | Allows other batch scalar objectives with optional node-error priorities. |
| `GraphConstraints` | Fixed edge count, connectivity, edge categories, fixed pairs and caller validity. |
| `RewireMoves` | Bounded mixture of edge relocations, two-edge swaps and edge-type swaps. |
| `GraphReencoder` | Cache-aware beam search, best-so-far retention, evaluation/iteration budgets, reports. |
| `GraphMatrixCodec` | Maps simple attributed NetworkX graphs to categorical matrices and back. |
| `IsomorphicEncoderCache` | Optional exact-isomorphism reuse of expensive encoder outputs. |

`reencode_adjacency` is the convenient composition of the first five
components. Its symmetric integer adjacency matrix uses zero for no edge
and positive categories for edge types. Categories are not numeric
weights. An encoder takes a batch `(B,N,N)` and returns `(B,N,D)` node
features, or returns a tuple of node features and `(B,C)` conditions when
jointly encoding both avoids duplicate work.

```python
import networkx as nx
import numpy as np
from nodefield import reencode_adjacency

def encode(matrices):
    a = (matrices != 0).astype(float)
    degrees = a.sum(-1)
    triangles = np.diagonal(a @ a @ a, axis1=1, axis2=2) / 2
    return np.stack([degrees, triangles], axis=-1)

initial = nx.to_numpy_array(nx.cycle_graph(5), dtype=int)
# For a reconstruction demonstration only, use the exact vectors of a known
# graph as the target. In generation these would be the sampled node vectors.
target_graph = nx.cycle_graph(3)
target_graph.add_edges_from([(0, 3), (3, 4)])
target = encode(nx.to_numpy_array(target_graph, dtype=int)[None])[0]

report = reencode_adjacency(
    initial, target, encode,
    allow_node_reassignment=True,  # legitimate for homogeneous nodes
    max_evaluations=200, batch_size=32, seed=17,
)
assert report.final_loss <= report.initial_loss
print(report.final_components, report.stats.stop_reason)
```

For custom optimization, compose `GraphReencoder(EmbeddingObjective(...),
moves=RewireMoves(...), config=SearchConfig(...))` and call
`.search(initial_matrix, constraints=GraphConstraints(initial_matrix, ...))`.
Custom move generators receive the current matrix and a `MoveContext`
(per-node error, random generator, bounded proposal limit, optional edge
probabilities). They may yield `EdgeMove` records or candidate matrices.
Custom objectives can implement the evaluation protocol, returning an
`ObjectiveEvaluation` and finite per-node errors for each candidate.

## Use with a fitted NodeField model

The re-encoder is opt-in. It does not change the existing score-field,
mixture, training, `.decode()` or `.sample()` defaults.

```python
# g is a fitted ConditionalNodeFieldGraphGenerator, using a compatible
# fixed, equivariant node encoder and graph vector conditioning.
# For hard edge counts, configure the initial decoder with
# ConditionalNodeFieldGraphDecoder(edge_count_slack_penalty=None).

proposal, _ = g.fit_mixture_proposals(training_graphs)
head, _, _ = g.fit_proposal_reconstruction(training_graphs, proposal)

initial, generated = g.decode_with_mixture_proposals(
    requested_conditions, proposal,
    reconstruction_head=head,  # optional independent topology initializer
    return_generated_nodes=True,
)

refined, reports = g.refine_proposal_graphs(
    initial, generated,
    graph_conditioning=requested_conditions,
    condition_weight=4.0,
    edge_weight=0.0,
    degree_weight=0.0,
    max_evaluations=500,
    batch_size=64,
    neighbors_per_state=64,
    allow_node_reassignment=True,  # equal node attributes only; verify encoder equivariance
    encoder_cache_entries=256,    # explicit opt-in if encoder is equivariant
    seed=42,
)
```

The wrapper uses `node_encode` and `graph_encode`, including the existing
fitted SVD projections and numerical scalers, and respects the explicit
active proposal slots. `None` initial decodes remain `None`. It cannot change
a graph's initial node/edge counts, so a count-inconsistent initializer
must be fixed first. Both scaled graph embeddings and the composed count
features participate in the condition vector. Since counts are hard and
unchanged, their condition error is zero; optional condition feature
weights can concentrate the loss on other features.

A fast optional initializer, `connected_probability_initialization(p, m)`,
constructs a maximum spanning forest (respecting any required/forbidden
pairs) and adds the highest-probability remaining edges until the exact
count is reached. For an additive edge-only objective this construction is
optimal: contract required components, exchange a maximum spanning tree
into any connected fixed-size solution by the cut property, then choose the
largest remaining edge weights. It has deterministic tie-breaking and raises on
infeasible requests. It is useful when a learned degree-constrained ILP
cannot finish, but does not enforce predicted degrees or chemical validity.
Use its output as a simple-graph starting point for the re-encoder; it does
not silently replace the ordinary ILP decoder.

The earlier binary procedure is isolated in `experiments.historical_binary_refinement` for reproducible historical comparisons. Its original objective and
default 12 iterations remain unchanged. The new method uses the
independently normalized objective and defaults to 30 iterations when
not otherwise specified. These are not automatically equivalent for
combined feature/condition objectives.

## Typed graphs and molecular constraints

Use `reencode_graph` when node and edge attributes matter:

```python
from nodefield import reencode_graph

refined, report = reencode_graph(
    initial_graph, target_vectors, encode_graphs,
    condition_target=requested_property_vector,
    encode_conditions=encode_graph_properties,
    graph_validity=is_valid_graph,
    preserve_edge_labels=True,
    allow_node_reassignment=True,
    max_evaluations=500,
)
```

The adapter preserves the full node attributes and graph metadata and
maps every distinct edge attribute dictionary into a positive category.
It preserves the multiset of typed edges unless explicitly disabled.
Reassignments are restricted to equal node-attribute dictionaries; supplied
reassignment groups can further split but never merge different types.
The optional `fixed_pairs` symmetric boolean matrix protects both specified
existing edges and specified nonedges. This can keep a supplied scaffold
unchanged. If the node/graph encoder uses node IDs, hidden attributes, or
other distinctions not in these groups, disable reassignment and caching
or provide more restrictive groups. A graph encoder must **recompute**
topology-dependent descriptors rather than use stale graph metadata.

In chemistry, label and count preservation are necessary but not
sufficient for a chemically valid molecule. A domain validity callback
must enforce appropriate atom valence, bond constraints and toolkit
sanitization. NodeField does not infer these rules; a separate initial
decoder must also produce a chemically valid graph. The molecular
experiments use a documented atom/bond inventory, RDKit validity and
explicit structural properties, with stereochemistry limitations described
in their report. Sanitization is not a proof of physical stability or
synthetic accessibility.

## Efficiency and interpretation

1. **Prioritize by reconstruction error.** Per-node embedding discrepancy
   biases proposals toward the vertices that need repair. A configurable
   exploration fraction maintains access to other parts of the graph.
   Single-edge relocations can change degree; two-edge exchanges can
   preserve degree; typed-edge swaps can repair bond placement without
   changing the inventory. Candidate families are interleaved and sampled
   rather than exhaustively building all candidate matrices.
2. **Screen before encoding.** Counts, fixed pairs, type inventory and
   connectivity are enforced before calling the expensive encoder.
   Duplicate labelled matrices and equivalent assigned states are tracked
   within the search. Batch evaluation amortizes encoder overhead.
3. **Optional exact isomorphism cache.** For a fixed equivariant node
   encoder and invariant graph encoder, a graph isomorphic to an already
   encoded graph has the same node vectors up to permutation. The cache
   uses a WL hash only for filtering, then exact typed isomorphism to
   recover the correct slot permutation. It maps cached vectors *back*
   into the candidate slot order. Slot-specific edge/degree priors and
   hard validity checks remain active. The cache never silently substitutes
   a graph on the basis of a hash. It has an entry budget, bounded matching
   checks, and default size threshold (64 nodes for isomorphism; exact
   labelled caching beyond that). It falls back to normal encoding when
   no exact match is established. It can cost extra if few graphs repeat
   or the encoder is already cheap, so it is off by default.

For reusable same-schema encoder caching outside the NetworkX wrapper,
instantiate `IsomorphicEncoderCache(encode, node_groups=..., max_entries=256)`
and pass the instance as the encoder to `reencode_adjacency`. It can span
multiple targets using the **same** fitted encoder and static slot groups;
discard it after an encoder/scaler refit. See `.cache_info()` for separate
actual encoder counts.

`max_evaluations` counts unique candidate matrices handed to the
objective, not moves attempted or physical encoder invocations. Assignment
alternatives are scored without another encoder call and reported
separately. The optional cache distinguishes requested and actual encoder
calls in `report.encoder_cache_info`. `report.trace` records best and beam
loss over iterations; `report.stats` records proposal, duplicate and
constraint rejection counts, encoder batches, timings and stop reason.
`accepted_moves` counts improvements in the incumbent, including a possible
initial assignment, not the total number of edge edits along a path.

The guarantee is that the returned graph is valid under the chosen
constraints and has no worse objective than the valid initializer (up to
numerical tolerance and the stated encoder symmetry assumptions).
**No global optimum is guaranteed.** There may be multiple graphs with
the same encoding, and the true target may not even have a realizable
graph. The implementation uses dense quadratic-size matrices, so large
sparse graphs still incur memory costs. Scale the evaluation budget and
batch size to the graph size and encoder cost. Do not infer applicability
to arbitrary giant, directed, multigraph or stereochemical tasks from the
small-graph tests.

## Experiments

- Graph families: [report](REENCODING_GRAPH_EXPERIMENT.md) · [notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/shared/05_reencoding_graphs.ipynb)
- Real molecules: [report](../molecular/MOLECULAR_REENCODING.md) · [notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/08_molecular_reencoding.ipynb)
- Actual NSPPK/Graph Atlas and encoder cache: [report](NSPPK_REENCODING_EXPERIMENT.md) · [notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/shared/06_reencoding_nsppk.ipynb)

The default generator path is not silently changed: call the refinement explicitly after proposal decoding. Each separates actual generation from reconstruction of known held-out
embeddings. Re-encoding can improve fidelity and conditional compliance,
but it cannot make a poorly learned proposal distribution correct by
itself. The results report validity, conditional errors, distribution or
identity recovery, and performance rather than only objective improvement.
