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

## Optional sequential initialization

A pretrained orderless autoregressive mixture can initialize a joint
residual field. It is not required by the default joint-set architecture.
The optional differentiable training mode retains hard component draws in
the forward pass, uses a straight-through categorical gradient and
reparameterized Gaussian samples, and passes the sampled prefix into each
subsequent decision without detaching it. Node, typed graph-head and
reverse-context losses can then update the proposer and the collective field
together. The fitted graph head and context model are differentiable
with respect to inputs but frozen during field training. The actual graph
decoder and exact evaluation remain discrete. Inference returns to ordinary
hard sampling. See the [paired study](experiments/shared/end_to_end_proposal/README.md)
for gradient diagnostics and measured graph-quality evidence.

## Structural expertise as a representation prior

Both study adapters accept an optional node transformer that returns one
feature row per base vertex. An expert may use an AbstractGraph decomposition
of degrees, ego neighborhoods, cycles, unions of shortest paths or other
meaningful structural objects. The node vectors record which objects each
vertex participates in. A shared, permutation-invariant context estimator
learns to predict the intention from these rows. The joint neural Transformer,
graph-head loss, decoder, and outer reflection loop do not need specialized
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

## Learning from reflection

The preceding pipeline has an inner feedback loop. Its context estimator can
correct continuous node proposals, and its graph scorer can select or refine
discrete realizations. Neither inference operation has to change the model's
parameters.

An optional outer learning loop uses the same fitted generator as a student:
generate an actual graph under a training-only request, spend extra search on
that graph, verify improved agreement with the original request, and re-encode
the accepted realization into the fitted node coordinates. Replay real graph
examples when training the joint proposer on these corrected outcomes. The
head, encoders and reverse map stay fixed, so the learning target and scoring
system are not moving together. Refresh candidate graphs after an update.

This is distinct from the independent oracle optimizer below, which keeps the
generator fixed. It is also distinct from graph denoising, which learns a
dedicated graph-to-graph editor. The aim is to amortize some of the expensive
refinement into the original proposal so that fewer corrections are needed at
inference time. It is a research hypothesis, not a guarantee that distillation
improves actual graphs.

See [Reflective generation](REFLECTIVE_GENERATION.md) for the rationale,
historical experiments, formal treatment, and controlled evaluation.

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
in both domains. A real-checkpoint regression against `f05538b` confirmed
bitwise-identical embeddings, edge probabilities and typed adjacencies on
eight artificial and eight molecular requests.

```bash
python -m nodefield.experiments.shared.refactor_replay --baseline f05538b --count 8
```

This optional regression uses local saved models; see its
[verification manifest](experiments/shared/shared_pipeline_refactor/manifest.json).
The original stationary model remains available to support established
experiments; the autonomous campaign and recurrent-energy branch are retired.
Their source and reports remain in the pre-retirement
[Git revision](https://github.com/fabriziocosta/NodeField/tree/ca8f246).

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
