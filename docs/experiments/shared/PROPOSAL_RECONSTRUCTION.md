# Topology reconstruction from conditional mixture proposals

## Why separate the decoder?

The original NodeField score field has auxiliary degree and edge heads.
They share the representation used for denoising; their training inputs are
noisy or denoised representations. Direct conditional mixture generation
produces a different distribution of inputs. Even when all generated node
vectors jointly encode a plausible graph, the auxiliary heads and subsequent
integer projection can lose that information.

A separately trained topology model learns the inverse problem directly.
The mixture and score field need not be changed. The existing generation
path remains the default.

## Learned topology head

Let the generated node embeddings be (z_1,\ldots,z_n) in the fitted scaled
coordinate system, and (c) the graph-level condition. A Transformer without
positional embeddings encodes the active nodes and a projection of (c).
The same network predicts each node's degree distribution. A symmetric
pairwise MLP sees the sum, absolute difference and elementwise product of
the two contextual embeddings, including the original scaled node vectors
as a skip connection. It predicts an undirected edge probability.

For observed training graphs, the losses are degree cross-entropy over
active nodes and binary cross-entropy over unordered non-self pairs, each
averaged independently. Padding cannot contribute. The model can be used
on variable node counts within its trained degree range and field capacity.

**Noise calibration:** draw independent proposal sets using only training
conditions. For each sampled node, find its nearest actual training node
in scaled space. The 95th-percentile-winsorized residual RMS per coordinate
estimates local numerical error; clamp to a small floor and cap. During
decoder training, add zero-mean Gaussian noise with these scales to
paired clean training embeddings with probability 0.75 per example.
The actual graph adjacency is unchanged. This calibrates local numerical
robustness, not structural errors. We never match an entire generated
graph to a training target graph or train on held-out data.

## Decoding

1. Draw a sequential conditional mixture proposal set, without score-field
   refinement.
2. Apply the separate learned topology head. Its explicit proposal presence
   mask preserves requested active node count.
3. Use the existing NodeField constrained decoder to reconcile predicted
   degrees, pair probabilities, connectivity and edge count. Set
   `edge_count_slack_penalty=None` to impose hard requested edge counts.
   A very high degree slack penalty can be brittle if predicted degrees
   are wrong; a softer penalty can be compared. Alternatively, supply
   `degree_probability_weight=1.0` to use the whole categorical degree
   distribution in the ILP. The solver creates a one-hot choice for each
   active node's realized degree, constrains the selected degree to equal
   the sum of incident edges, and adds the weighted log probability to
   the existing edge log-odds objective. This is a joint scoring objective
   (not a statistically independent factorization). It replaces the
   point-degree slack penalty only for that call. Missing degree classes
   receive a small finite likelihood; connectivity and edge-count
   constraints remain unchanged.
4. Optionally re-encode and refine the reconstructed graph.

The degree-likelihood path is optional; with no weight the legacy degree
projection and slack penalty are unchanged. In the likelihood path the
reported degree-slack total measures deviation from the projected point
degree targets rather than explicit optimization slack variables.

The original semantic node-label and edge-label predictions are retained;
original horizon topology constraints are not reused with this separately
trained head. As with the earlier proposal API, it does not invoke the
outer feasibility filter/retry loop automatically.

## Optional re-encoding consistency

**Update:** the maintained optimized implementation is now described in [Graph-space re-encoding](GRAPH_REENCODING.md), including typed graphs, hard domain constraints, steering and encoder caching. The original procedure below is retained as the legacy comparison (`experiments.historical_binary_refinement`); the public facade offers only the modular implementation.

Start from a connected simple graph. Make candidate variations by moving
one edge or exchanging the endpoints of two disjoint edges. Both operations
preserve node and edge counts; disconnected candidates are rejected.
Re-encode each candidate through the same fixed node encoder and fitted
scaler. Compare its embeddings in the original node-slot order to the
generated proposal. If nodes carry no distinguishing attributes, optionally
assign candidate nodes to proposal slots by minimum-cost bipartite assignment.
This can correct a vertex-identity mismatch without assuming a target graph
family. Assignment minimizes node loss, not the combined edge likelihood.

The objective (minimize) uses mean squared embedding error plus an optional
edge-probability penalty. More precisely, the term is minus the sum of learned
edge log-odds on selected edges, divided by the number of possible pairs,
multiplied by `edge_weight`. Constants independent of the graph are omitted.
The wrapper can additionally re-encode the entire graph condition and include
a scaled condition error. The condition weight is normalized by representation
dimension so changing dimensions does not by itself change the relative weight.

A bounded beam search tracks visited labelled adjacencies and returns the
best visited candidate, including the initial graph. It is an approximate
search, not a proof of global optimality. Every encoder call is counted
against a user-specified graph evaluation budget. The standalone algorithm
takes an adjacency-batch encoder callback, so it is independent of the
particular feature extractor. The wrapper uses `node_encode` and, optionally,
`graph_encode` from the fitted NodeField instance.

**Scope:** experimental simple undirected graphs of at most 64 nodes.
The search keeps node identities/attributes fixed unless explicit reassignment
is selected, in which case node attributes must be homogeneous. Edge attributes
must be homogeneous because rewiring attributed bonds is not semantically
defined. It does not enforce chemical feasibility or arbitrary cuts; use a
domain-aware decoder for those. Exact edge counts must be enforced by the
initializer if required. The search is relatively expensive and not a
general-purpose production-scale optimizer.

## Example

```python
import torch
from nodefield import ConditionalNodeFieldGraphDecoder

# Configure the generator's initial decoder at construction, if hard edge
# counts are required:
decoder = ConditionalNodeFieldGraphDecoder(edge_count_slack_penalty=None)
# g = ConditionalNodeFieldGraphGenerator(..., graph_decoder=decoder)
# g.fit(training_graphs)

proposal, _ = g.fit_mixture_proposals(training_graphs)
head, losses, scale = g.fit_proposal_reconstruction(training_graphs, proposal)
graphs, generated = g.decode_with_mixture_proposals(
    graph_conditioning, proposal, reconstruction_head=head,
    refinement_steps=0, generator=torch.Generator().manual_seed(42),
    degree_probability_weight=1.0,  # Optional: preserve degree uncertainty.
    return_generated_nodes=True,
)

# Optional, on simple graphs with homogeneous edge attributes.
graphs, reports = g.refine_proposal_graphs(
    graphs, generated, graph_conditioning=graph_conditioning,
    edge_weight=.01, max_evaluations=1500, allow_node_reassignment=False,
)
```

For the clean-only ablation pass `noise_scale=0.` to
`fit_proposal_reconstruction`. The head stores the fitted coordinate scaler
signature; save its `get_config()` and `state_dict()` together with the
field and mixture. A head fitted on other scaler coordinates is rejected.
The signature is a numerical compatibility check, not a semantic fingerprint.

See [the experiment](PROPOSAL_RECONSTRUCTION_EXPERIMENT.md) and
[notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/04_proposal_reconstruction.ipynb).
