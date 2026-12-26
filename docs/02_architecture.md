# Architecture

For the conceptual motivation behind the design, see [From Intention to Structure](01_philosophy.md).

NodeField generates a graph G conditioned on a vector q. The condition and the
node representation can be different feature spaces. In particular, the
conditioning vector may be an NSPPK descriptor, a few structural parameters,
or an arbitrary continuous embedding.

## Configurable study and notebook boundary

The [molecular](../notebooks/01_train_mol.ipynb) and
[artificial](../notebooks/03_train_artificial.ipynb) training notebooks instantiate the same
`GraphStudy`. Data selection and visualization are separate from model
configuration. All model preparation, fitting, persistence, generation, repair
and optimization run through the same code.

| Independent parameter | ZINC example | Artificial example |
|---|---|---|
| Data and conversion | ZINC SMILES → labeled graph | Synthetic graph corpus |
| External condition provider | `NSPPKCondition()` | `MetadataCondition(artificial_condition)` |
| Node representation | Rooted NSPPK | AbstractGraph structural operator |
| Node scaling | Standard | Min-max |
| Reverse context | Exact sum | Nonlinear learned readout |
| Actual-graph feedback | Direct observed condition | Learned condition readout |
| Inventory | Supplied N/E; learned node and edge categories (edge counts not enforced by type) | Learned N/E and category counts |
| Feasibility decomposition | Explicit labeled neighborhoods, rings and paths | Explicit unlabeled structural fragments |
| Independent reporting | RDKit and actual descriptor discrepancy | Artificial grammar error |

The choices are independent. Either domain can use a supplied
`AbstractGraphNodeTransformer`, rooted NSPPK, learned linear/nonlinear
context reconstruction, or arbitrary numeric conditions. Exact sum is allowed
only when a known additive relation has been verified. The shared inventory
learner accepts an optional external exact-count function, and the shared
support estimator accepts a list of named decomposition operators. Neither
the learned repair nor the optimizer has to understand the semantics of the
condition vector. Domain evaluators and renderers are external callbacks.

Historical `MolecularStudy` and `ArtificialStudy` live in `compat/` solely for
loading trusted fitted checkpoints and reproducing earlier comparisons. The
older analytic planner, chemical decoder, and domain-specific search spaces
are also isolated there. Active domain modules provide data and reporting,
not a second generation implementation.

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
  D --> V{Optional structural support check}
  V -->|Accepted or disabled| C[Actual graph feedback]
  V -->|Rejected, repair enabled| P[Node-local feasibility repair]
  Q --> P
  P -->|Repair passes| C
  P -->|Budget exhausted| X[Reject and resample within cap]
  V -->|Rejected, repair disabled| X
  Q --> C
  C --> E[Optional learned refinement]
  E --> G[Final graph selection and deduplication]
```

1. **Request planner:** obtains the node and edge counts and optional inferred
   category inventory from q. The standard artificial notebook uses the generic
   learned planner for node, edge and category counts; the molecular adapter
   uses descriptor counts and fitted inventory models. The generic planner
   learns from paired examples without knowing how q was computed.
2. **Joint node field:** a conditional Transformer generates the unordered
   set of node embeddings. Hungarian matching aligns the generated and true
   sets during training, without assuming a node order.
3. **Context reconstruction:** a fixed or learned permutation-invariant reverse
   map predicts q from the node set. Its context discrepancy augments the node
   matching loss. At inference it can correct the jointly generated vectors.
4. **Typed graph head:** predicts labels, degrees and undirected pair
   probabilities from the proposed node representations and q.
5. **Connected decoder:** realizes a discrete graph by maximizing learned
   typed-edge scores subject to requested sizes, connectivity and configured
   category inventories. Both domains use the same unrestricted
   `GenericTypedDecoder` and sparse MILP solver. Atom and bond names are
   vocabulary supplied by the molecular adapter; no chemical valence constraints
   are imposed during construction.
6. **Optional feasibility-aware decoding:** test the realized graph against the
   fitted structural support estimator. If too few decoded candidates pass,
   repair rejected candidates by bounded node-local search before resampling.
   The raw decoder and MILP solver remain independent of this optional step.
7. **Feedback and refinement:** re-embed the actual graph and score its context
   agreement. Select from a fixed candidate budget and optionally apply a
   distilled graph denoiser, accepting an edit only when its score improves.
   Deduplication, where configured, operates on the final graphs.

## Feasibility-aware decoding

The discrete decoding stage has two distinct responsibilities: construct a graph
that satisfies the hard reconstruction constraints, then optionally check and
repair its learned structural support. Both artificial and molecular domains use
the same repair policy and generic typed moves. RDKit is used only to report
chemical validity afterwards; it does not participate in construction,
repair, acceptance, or typed-graph deduplication.

- The structural feasibility estimator is fitted on real training graphs and
  kept fixed. It returns a Boolean decision and counts of unsupported structural
  features incident to each node. Molecular support includes labeled radius-1
  neighborhoods, labeled cycles, aromatic fragments, unlabeled radius-2
  neighborhoods, overlapping-cycle compositions, and labeled three-edge paths.
  The path support distinguishes repeated bond sequences without a chemical rule.
- A rejected decoded graph is a starting point for repair. The search examines
  edge relocations, endpoint exchanges and bond/edge-type changes, prioritizing
  edits touching nodes with higher violation counts while retaining random
  exploration. Hard node/edge counts, node inventory and enforced edge-type
  inventory remain fixed. Molecular structures may be chemically invalid:
  learned support guides their correction, but the final chemical-validity
  measurement is not a gate. An estimator false positive remains visible.
- Each candidate is assessed on the actual graph, using the same conditioning
  discrepancy as ordinary generation plus the normalized violation count. The
  final repair must pass the Boolean predicate and cannot increase the original
  conditioning discrepancy by more than 0.025. The latter is a fidelity guard,
  not a feasibility threshold. Failed repairs are discarded.
- Each repair has a separate cap on scored edits and stops after the first
  successful scored batch. Raw generation attempts remain bounded separately.

In code this stage is orchestrated immediately after the initial decoder by
`NodeField`, using `generation/feasibility_repair.py` and the shared
`training/feasibility_exploration.py` search implementation. It does not modify
the decoder weights, node field, or fitted estimator. No retraining is required.
The standard [artificial generation](../notebooks/04_generate_artificial.ipynb)
and [molecular generation](../notebooks/02_generate_mol.ipynb) notebooks
enable bounded repair (24 and 96 scored edits per rejected graph respectively).
Setting the budget to zero gives Boolean
rejection sampling alone. See the [API and accounting details](03_api.md#optional-node-local-feasibility-repair-at-generation-time).

The repair stage has matched-budget evidence in molecular experiments
(node-local guidance 243/256 feasible requests versus 231/256 global-count
guidance and 185/256 Boolean-only repair). These figures refer to the
dedicated search benchmark with the historical chemically constrained decoder.
In a small matched follow-up on 24 proposals from one saved molecular model
and one held-out condition, the unrestricted decoder returned 4 chemically valid
raw graphs and zero passing learned support. Learned repair recovered 2/24
at budget 24 and 11/24 at budget 96, each independently chemically valid and
passing learned support, with the earlier validation gate still enabled.
That gate has now been removed so chemical validity is an independent report.
This demonstrates the mechanism, not a general
quality or efficiency advantage. Its benefit on artificial graphs remains unproven.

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
features. For artificial graphs the structural condition is external to the
node transformer (four parameters, with optional cycle and recursion counts).
Explicit topology feedback can also compare an actual graph's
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
interpolation and neighbor-displacement utilities propose hypotheses, but are
not used automatically during ordinary fit.

A separate experimental-learning policy uses the same frozen estimator as a source
of experimental feedback rather than just a rejection filter. It explores
near-neighbor interpolations, scores actual graphs using global violations
and condition discrepancy, and can prioritize edits at nodes associated
with forbidden features. Intermediate proposals may fail learned support,
but accepted teaching graphs must pass the Boolean gate and preserve
conditioning fidelity. Ordinary fit can also interleave a differentiable
node-local feasibility readout trained on newly decoded graphs. This is enabled
in the main artificial and molecular training notebooks, but its benefit over
matched continued imitation remains inconclusive. Neither form of learning is
necessary for inference-time repair. See [feasibility-guided experiments](04_experimental_learning.md#9-learning-from-feasibility-guided-experiments).

The independent oracle optimizer can search for valuable candidates without
changing weights. It is complementary to experimental learning; graph
denoising is instead training a dedicated graph-to-graph editor.

See [Learning from experimentation](04_experimental_learning.md) for the
rationale and controlled evaluation.

## Code boundaries

| Component | Source module |
|---|---|
| Public façade | `pipeline.py` |
| Contracts and configuration | `contracts.py`, `settings.py` |
| Train and validate | `training/fit.py`, `training/loss.py` |
| Bounded sampling and persistence | `generation/sampling.py`, `model_io.py` |
| Joint node generation and exact matching | `generation/`, `training/node_matching.py` |
| Reverse context map and correction | `context/` |
| Typed graph head and shared solver | `reconstruction/` |
| Inference feasibility repair | `generation/feasibility_repair.py`, `training/feasibility_exploration.py` |
| Feedback and denoising | `context/condition_feedback.py`, `reconstruction/pipeline_feedback.py`, `reconstruction/graph_denoiser.py` |
| Shared graph study and data/report adapters | `study/graph_study.py`, `study/notebook_domains.py` |
| Configurable feasibility | `representation/graph_support.py`, `representation/structural_feasibility.py` |
| Domain corpora and independent evaluation | `domains/`, `study/notebook_domains.py` |
| Shared model preparation and reporting | `study/` |
| Trusted checkpoint compatibility only | `compat/`, `experiments/` |
| Historical experiment implementations | [archived Git revision](https://github.com/fabriziocosta/NodeField/tree/bcc8eb0bc608b22aef18fd51e9e5ddf20b688829) |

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

See the [API](03_api.md) and [experiments](experiments/README.md).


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
accounting, see [Oracle-driven graph optimization](05_optimization.md).
