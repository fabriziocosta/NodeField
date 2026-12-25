# Architecture

For the conceptual motivation behind the design, see [From Intention to Structure](PHILOSOPHY.md).

NodeField generates a graph G conditioned on a vector q. The condition and the
node representation can be different feature spaces. In particular, the
conditioning vector may be an NSPPK descriptor, a few structural parameters,
or an arbitrary continuous embedding.

## Shared pipeline

```mermaid
flowchart LR
  Q[Requested q] --> I[Inventory]
  Q --> F[Joint node field]
  I --> F
  F --> R[Context reconstruction]
  Q --> R
  R --> H[Typed graph head]
  H --> D[Connected graph decoder]
  I --> D
  D --> C[Actual graph feedback]
  Q --> C
  C --> E[Optional learned refinement]
  E --> G[Generated graph]
```

1. **Request planner:** obtains the node and edge counts and optional inferred
   category inventory from q. The artificial adapter derives counts from the
   requested parameters; the molecular adapter uses fitted inventory models. With
   an opaque condition, a generic learned request planner predicts feasible node
   and edge counts from the paired examples, without a formula for q.
2. **Joint node field:** a conditional Transformer generates the unordered
   set of node embeddings. Hungarian matching aligns the generated and true
   sets during training, without assuming a node order.
3. **Context reconstruction:** a fixed or learned permutation-invariant reverse
   map predicts q from the node set. Its context discrepancy augments the node
   matching loss. At inference it can correct the jointly generated vectors.
4. **Typed graph head:** predicts labels, degrees and undirected pair
   probabilities from the proposed node representations and q.
5. **Connected decoder:** realizes a discrete graph by maximizing learned
   typed-edge scores subject to requested sizes and connectivity. Both domains
   use one sparse MILP solver, with additional chemical feasibility constraints
   supplied only by the molecular adapter.
6. **Feedback and refinement:** re-embed the actual graph and score its context
   agreement. Select from a fixed candidate budget and optionally apply a
   distilled graph denoiser, accepting an edit only when its score improves.

## Molecular node representation

For molecular training, compute a single rooted NSPPK count vector per
node. Learn one linear projection from individual node rows and another
from their graph-level sums. Concatenate the two projected vectors. The
first preserves variation between node environments for reconstruction; the
second is additive and matches the projected conditioning vector exactly.
The raw graph descriptor is unchanged, and fitted checkpoints keep their
original encoders.

## Why a joint field

Graphs are intrinsically unordered. A joint conditional set model allows
all candidate nodes to interact, and permutation-invariant matching
avoids the need to select an arbitrary serialization. The sequential
initialization and end-to-end gradient experiments did not establish a
quality advantage over the simpler joint field. They are retired, with
measurements preserved in [the component ablation](experiments/shared/component_ablation/README.md)
and [the gradient-flow study](experiments/shared/end_to_end_proposal/README.md).
A future sequential-domain generator would exploit an actual ordering,
rather than imposing one on graphs.

## Structural expertise as a representation prior

Both study adapters accept an optional node transformer that returns one
feature row per base vertex. An expert may use an AbstractGraph decomposition
of degrees, ego neighborhoods, cycles, unions of shortest paths or other
meaningful structural objects. The node vectors record which objects each
vertex participates in. A shared, permutation-invariant context estimator
learns to predict the intention from these rows. The joint neural Transformer,
graph-head loss, decoder, and experimental learning loop do not need specialized
graph-construction rules.

For custom molecular node transforms, the requested descriptor is still raw
NSPPK unless the domain itself changes; use linear or nonlinear learned
context reconstruction rather than assuming the exact sum of the new
features. For artificial graphs the requested four-parameter vector is
unchanged. Explicit topology feedback can also compare an actual graph's
unlabeled decomposition with the reference or predicted target decomposition,
separately from label fidelity. This makes the representational prior
modular and inspectable.

## Training objective

The generator learns local node fidelity and global conditioning consistency.
Given a permutation-matched target node set, the objective combines
graph-balanced node embedding MSE, an optional graph-head realization loss,
and an optional differentiable reverse-context loss.

The reverse map may be a known sum, a learned affine sum/count map, or a
nonlinear permutation-invariant network. The exact sum is a special case,
not a prerequisite for conditional generation.

A teacher that performs costly graph-space search can train a fast denoiser
on generated mistakes. The inference refiner works on the actual graph, not
the hidden target.

## Learning from imitation and experimentation

Ordinary `NodeField.fit()` learns by imitation of observed condition/graph
pairs. The inner feedback loop corrects candidate structures at inference
time without changing model parameters.

The optional `NodeField.learn_from_experiments()` method adds a second route
to learning. Supply raw conditions as hypotheses (including newly proposed
training-side conditions), generate alternatives, refine actual graphs and
score them. Prefer an independent external verifier, especially for opaque
conditioning. Accepted, feasible improvements are re-encoded and distilled
under the original requested condition. Real imitation examples occupy a
positive fraction of each training batch. The representation, planner, head
and context estimator stay fixed; only the joint proposer changes. Each
round uses its updated generator to obtain fresh examples.

This is learning from experimentation, not merely repair. The self-distillation
step assimilates selected results. It does not itself guarantee better
generalization: experiments on observed conditions may add weaker supervision
than the original real graphs. New conditions with no observed target are
the motivating research direction. The present API accepts those conditions;
automatic hypothesis selection is not yet implemented.

An optional feasibility-guided policy uses the frozen estimator as a source
of experimental feedback rather than just a rejection filter. It explores
near-neighbor interpolations, scores actual graphs using global violations
and condition discrepancy, and can prioritize edits at nodes associated
with forbidden features. Intermediate proposals may fail learned support,
but accepted teaching graphs must pass the Boolean gate and preserve
conditioning fidelity. See [feasibility-guided experiments](EXPERIMENTAL_LEARNING.md#9-learning-from-feasibility-guided-experiments).

The independent oracle optimizer can search for valuable candidates without
changing weights. It is complementary to experimental learning; graph
denoising is instead training a dedicated graph-to-graph editor.

See [Learning from experimentation](EXPERIMENTAL_LEARNING.md) for the
rationale and controlled evaluation.

## Code boundaries

| Component | Source module |
|---|---|
| Public orchestration and typed contracts | `pipeline.py` |
| Joint node generation and exact matching | `generation/`, `training/node_matching.py` |
| Reverse context map and correction | `context/` |
| Typed graph head and shared solver | `reconstruction/` |
| Feedback and denoising | `context/condition_feedback.py`, `reconstruction/pipeline_feedback.py`, `reconstruction/graph_denoiser.py` |
| Domain input and feasibility | `domains/` |
| Experiment entry points and reporting | `experiments/` |

Every stage has explicit inputs and outputs. The generation pipeline does
not hand its mutable state to the domain adapters. All modules are installed
from `src/nodefield/`. Encoders are in `representation/`, fit and batching in `training/`, and I/O in `utils/`.

## Reproducibility

Install the artifact-era public dependency revisions in
`requirements/research.txt`. The artifact-free smoke and CI verify generation
in both domains. The current fitted joint-field checkpoints remain readable, including the
Boolean molecular feasibility estimator formerly owned by the retired demo
module. The historical checkpoint adapters and sequential or stationary
model loaders have been removed. See
[the archived revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c) for experiments relying on them.

See the [API](API.md) and [experiments](experiments/README.md).


## Oracle-driven optimization

The public `NodeField.optimize` method is an independent, domain-neutral
search controller. The fitted model is fixed during optimization.

1. Evaluate distinct starting graphs (or use their supplied measured scores).
2. Propose persistent typed graph edits around diverse good observations.
3. Periodically propose new conditions using observed graph representations and
   the existing conditional field. Shift allocation away from unsuccessful
   global excursions and increase exploration on stagnation.
4. Deduplicate and validate all proposal sources in one request-local pool.
   Learn a bounded scalar regression from only real evaluated observations,
   screening actual graphs before spending additional external oracle calls.
5. Query the external oracle on an actual graph batch and update the archive.
   Retain the best measured graph and cost/convergence trace.

A `SearchSpace` adapter supplies domain validity, exact identity, graph edits
and a graph-to-condition/feature representation. Molecular generation uses raw
NSPPK; artificial generation uses the fitted reverse context map. The scalar
oracle is independent of both. The query budget and raw proposal budget are
hard caps, and all optional early stopping depends solely on observed scores
or elapsed time. The earlier needle-search experiments remain separately
reproducible as controlled comparisons, not alternative public APIs.

For the detailed search algorithm, objective-specific surrogates, and budget
accounting, see [Oracle-driven graph optimization](OPTIMIZATION.md).
