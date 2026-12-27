# API

The supported high-level interface is `GraphAdapter` for preparation and
`NodeField` for fitting, sampling, experimental learning, optimization and
persistence. The [five notebooks](../notebooks/README.md) are complete examples
of these calls. See [architecture](02_architecture.md) for how the modules work.

## Construct a study

`GraphAdapter` accepts independently configurable condition, node representation,
inventory and structural support. It does not need to know the meaning of an
opaque external conditioning vector.

For example, suppose graphs carry an externally supplied condition in
`graph.graph["condition"]` and integer node and edge labels:

```python
from nodefield import (
    GraphAdapter, MetadataCondition, FeasibilityDecomposition,
    AbstractStructureNodeEncoder,
)
from abstractgraph.operators import add, neighborhood, cycle, degree

node_structure = add(neighborhood(radius=1), neighborhood(radius=2), cycle(), degree(value=1), degree(value=2), degree(value=3))
study = GraphAdapter(
    condition_provider=MetadataCondition(lambda g: g.graph["condition"]),
    node_labels=(0, 1, 2),
    edge_labels=(0, 1),
    node_representation="abstract",
    node_transformer=AbstractStructureNodeEncoder(decomposition_function=node_structure),
    node_scaling="minmax",
    feedback="learned",
    feasibility_decompositions=[
        FeasibilityDecomposition("local", neighborhood(radius=1)),
        FeasibilityDecomposition("cycles", cycle()),
    ],
)
```

An alternative is `NSPPKCondition()` and `node_representation="nsppk"`.
A supplied `AbstractGraphNodeTransformer` with one row per base node also
works. If exact total node and edge counts are available from a descriptor,
provide `supplied_counts`; otherwise the planner learns them. Optional
`condition_repair` projects proposed optimization conditions into a chosen
valid coordinate range, independently of the generator.

| Parameter | Meaning |
|---|---|
| `condition_provider` | Supplies paired numeric conditions; `NSPPKCondition` is observable, `MetadataCondition` is opaque. |
| `node_labels`, `edge_labels` | Explicit category vocabularies. |
| `node_representation` | Rooted `nsppk` or `abstract` node features. |
| `node_transformer`, `node_scaling` | Custom node feature transformer; standard or min-max scaling. |
| `feedback` | `auto`, `direct`, `learned` or `hybrid` actual-graph discrepancy. Direct requires observable conditions. |
| `supplied_counts` | Optional externally computed exact node and edge totals. |
| `node_inventory`, `edge_inventory` | `off`: no label-count model; `learn`: predict but do not enforce; `enforce`: require predicted histogram; `auto`: enforce only when training evidence supports stable inventories. |
| `feasibility_decompositions` | Named positive-support feature decompositions. |
| `feasibility_unlabeled` | Ignore input node/edge labels for the learned support estimator. |
| `to_graph`, `evaluator` | Optional conversion from source records and independent measurement callback. |

## Preparation and fitting

Build repeatable, independent corpus partitions before fitting any representation
or model. `Corpus` takes factories of training, held-out and optional validation
observations. Training data alone fit the representations, inventory, reverse
context map and structural support.

```python
from nodefield import TrainingSettings, GenerationSettings
from nodefield.training.prepare import (
    Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches,
    create_run_directory, write_run_metadata,
)

corpus = Corpus(
    train=lambda: iter(training_graphs),
    heldout=lambda: iter(test_graphs),
    validation=lambda: iter(validation_graphs),
    provenance={
        "domain": "custom",
        "train_count": len(training_graphs),
        "validation_count": len(validation_graphs),
        "heldout_count": len(test_graphs),
    },
)

config = ExperimentConfig(
    "custom",
    capacity=40,
    embedding_dim=32,
    batch_size=64,
    context_mode="nonlinear",
    training=TrainingSettings(
        head_steps=1000, node_steps=2500,
        reverse_weight=0.005,
        patience=8, validation_interval=100,
    ),
    generation=GenerationSettings(draws=8, deduplicate=True, use_feasibility=True),
)

model, batches = prepare_experiment(study, corpus, config, verbose=1)
validation = prepare_validation_batches(study, corpus, config, verbose=1)
history = model.fit(
    batches,
    validation_batches=validation,
    feasibility_examples=corpus.train(),
    verbose=1,
)
```

`ExperimentConfig` configures architecture width, attention layers/heads, capacity,
batch size, feature dimension, representation fitting limit, reverse-map steps,
caching and training device. `TrainingSettings` controls optimizer steps,
learning rate, loss weights, patience, minimum improvement and best-weight
restoration. The graph head and joint field are trained in separate phases;
patience counts validation checks rather than epochs.

## Context reconstruction

- `context_mode="sum"`: exact affine constraint on known additive coordinates.
  Requires a verified rooted NSPPK sum relationship and standard scaling.
- `context_mode="linear"`: a learned affine map of node sums and count.
- `context_mode="nonlinear"`: a learned nonlinear permutation-invariant map
  of node embeddings to the target condition.

The fitted reverse map is frozen while training the node field. Its
condition discrepancy can guide latent correction. Actual-graph feedback
recomputes the condition directly or applies the fitted readout to actual
graph embeddings. This is independent of the latent correction.

## Save and load

```python
from nodefield import NodeField

run = create_run_directory(".artifacts/runs", config.name)
model.save(run / "model.pkl")
write_run_metadata(run, config, history, corpus.provenance, training_seconds)

model = NodeField.load(run, device="cpu")
```

The checkpoint contains the fitted model, representations, planner and optional
feasibility estimator. The manifest records split provenance and verifies the
model checksum. Load only trusted checkpoints. Version 5 checkpoints have a
new format marker; older models must be retrained. There are no migration or
backward compatibility paths.

## Generate graphs

```python
candidates = model.generate(conditions, seed=914, use_feasibility=True)
```

This returns one `GraphCandidate` or `None` for each requested condition.
Each successful candidate carries the realized graph, its proposal, and
decoder diagnostics.

For multiple distinct samples under one condition:

```python
result = model.generate_samples(
    condition,
    n_samples=12,
    max_attempts=120,
    seed=914,
    use_feasibility=True,
    deduplicate=True,
    feasibility_repair_budget=96,
    batch_size=64,
    repair_workers=4,
    verbose=1,
)

graphs = [candidate.graph for candidate in result.candidates]
print(result.statistics)
```

For a batch of distinct conditions, `generate_population_samples` uses an
independent per-condition attempt cap and returns one candidate or `None` per
condition. Graph identity uses exact typed isomorphism; relabeling node IDs
does not create a new graph.

### Optional node-local feasibility repair at generation time

The fitted positive-support estimator identifies unsupported fragments,
including per-node violation counts. A failed decoded graph may be repaired
using bounded local graph edits. Specify `feasibility_repair_budget` to cap
the number of scored edits per rejected proposal. With zero budget, only
Boolean acceptance/rejection is performed. Failed repair does not relax the
feasibility rule. `max_attempts` separately caps raw generated proposals.

Sample multiple candidates together using `batch_size`: the neural field and
typed head run as one tensor batch, while large sets of independent graph
decodes can use CPU workers. `repair_workers` sets the CPU process count for
independent feasibility searches; `None` selects up to four configured adapter
workers, and `1` is serial. The standard GraphAdapter and generic decoder use
ordered waves, including up to workers minus one surplus repairs in the final
wave to avoid serializing the last difficult sample. All evaluated edits count
toward reported work; only the serial-order prefix of successful repairs is
admitted. Each process has its own frozen scoring/support state; the
parent independently verifies successful repairs. Learned reverse scoring
in workers runs on CPU, so numerical differences from Metal are possible.
Custom scorers/decoders remain serial. Small requests may be faster serially
because starting workers has a cost.

Train support explicitly using `model.fit_feasibility(training_graphs)` or the
`feasibility_examples` argument to `fit`. When it is enabled on a loaded model,
the fitted estimator must already be present. Chemical validation and artificial
grammar evaluation are reporting only.

## Learn from experimentation

A separate optional learning loop accepts training-side conditioning hypotheses,
generates alternatives, uses bounded repair/search to improve actual graphs,
and distills verified improvements alongside real observations:

```python
from nodefield import ExperimentalLearningSettings

report = model.learn_from_experiments(
    hypothesis_conditions, batches,
    validation_batches=validation,
    verifier=independent_error,
    settings=ExperimentalLearningSettings(
        rounds=2, teacher_draws=2, search_budget=12,
        teacher_objective="verifier", replay_fraction=0.5,
    ),
)
```

The independent verifier receives the request and actual candidates, producing
one error per graph. Its error is minimized. Only the node field is updated;
the head, node representation, inventory and reverse map remain fixed.
Use `replay_fraction=1` for a continued-imitation control.

For interleaved feasibility supervision during ordinary fitting, pass
`FeasibilityLearningSettings` to `TrainingSettings.feasibility_learning`.
The optional readout is trained from measured node-local violations in fresh
decoded graphs, so the generator can receive a differentiable predicted-risk
penalty. See [experimental learning](04_experimental_learning.md).

## Optimize an external graph oracle

The oracle can evaluate any objective on actual NetworkX graphs. It need not
be a conditioning descriptor.

```python
from nodefield import OptimizationSettings

result = model.optimize(
    seeds, oracle,
    budget=384,
    maximize=True,
    batch_size=12,
    settings=OptimizationSettings(strategy="adaptive"),
)
print(result.best_score, result.oracle_calls)
best_graph = result.best_graph
```

- `budget` limits actual scored graphs, including seeds unless pre-scored
  using `seed_scores`.
- `max_attempts` limits proposal attempts; `batch_oracle=True` makes the
  oracle receive a list of graphs and return a list of corresponding scores.
- `strategy` can select adaptive, local or global proposals. The optimizer
  may screen candidates using a surrogate trained on observed scores.
- `patience`, `min_delta`, `target_score` and `time_limit` optionally
  stop search. No hidden target graph is required.
- Weights remain fixed. Learning from an optimized result is a separate
  operation.

See [oracle optimization](05_optimization.md) and
[needle in the haystack](../notebooks/05_needle_in_haystack.ipynb).

## Extending the model

Advanced components are imported from their owning modules; the public façade
is `NodeField`. See the [module-by-module architecture](02_architecture.md).
The notebook-only rendering and benchmark helpers live in `notebooks/src/`,
not the installed package.

## Use node sums as conditioning vectors

When the numeric condition is itself the sum of a raw node transformer's
features, the exact sum mode is now available without NSPPK. Share one
transformer object between the condition provider and the node representation:

```python
from abstractgraph.operators import add, neighborhood, cycle
from nodefield import GraphAdapter, NodeSumCondition
from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer

transformer = labeled_abstract_node_transformer(
    decomposition_function=add(neighborhood(radius=1), cycle(), dedup=False))
adapter = GraphAdapter(
    condition_provider=NodeSumCondition(transformer),
    node_labels=("C", "O"), edge_labels=("single", "double"),
    node_representation="abstract", node_transformer=transformer,
    node_scaling="standard", feedback="direct",
)
# Prepare the experiment using ExperimentConfig(..., context_mode="sum").
```

The raw summed vector is the requested condition. One SVD projection is fitted
on node rows and one on graph sums; the latter is shared with the exact
context reconstruction. The same transformer computes the condition on
generated graphs for direct independent feedback. Counts are learned unless
the caller supplies an explicit valid count callback.

## Add distance-indexed node anchors

```python
from nodefield import DistancePairNodeTransformer, BlockTruncatedSVD
from functools import partial

anchored_transformer = DistancePairNodeTransformer(
    transformer, max_distance=6, pair_nbits=8,
    endpoint_context="operator", use_labels=True,
)
# Supply anchored_transformer as GraphAdapter(node_transformer=...).
# Use endpoint_context="label", "degree", "neighborhood", "fragments"
# or "operator". Operator mode uses AbstractGraph's combination composed
# with node(), preserving the specific endpoint labels and adjacent bond label.
# Multiscale variant:
# DistancePairNodeTransformer(transformer, endpoint_context="operator",
#     intervals=((1,1),(2,2),(3,3),(4,4),(5,7),(8,12)), use_labels=True)
# For an unlabeled structural prior use use_labels=False and an unlabeled
# base transformer. The fragments mode inherits the base feature semantics.

# Optional, reserve equal SVD budgets for base and pair blocks:
# projection_factory=partial(BlockTruncatedSVD,
#     block_sizes=(base_width, anchored_transformer.pair_feature_width))

# Default: supervise pairwise shortest-path distances during training.
# ExperimentConfig(..., pair_distance_weight=.7, max_pair_distance=6)
# Set pair_distance_weight=0 to disable the auxiliary training objective.
# After fitting such a head, model.head.set_distance_fusion(.25) can blend
# distance-one and direct edge probabilities; zero retains ordinary behavior.
```

All pair features are computed from real graphs for training or from a
candidate when re-embedding it, not from the hidden reference during
generation. A shared `NodeSumCondition(anchored_transformer)` can also use the
augmented raw node rows as the conditioning representation.

For general extra AbstractGraph feature families, use
`OperatorBlockNodeTransformer` around an existing transformer:

```python
from nodefield import OperatorBlockNodeTransformer, unlabeled_shortest_path_operators

# Preserve the original labeled node representation; append distinct
# unlabeled geodesic union blocks, including internal path vertices.
node_transformer = OperatorBlockNodeTransformer(
    anchored_transformer,
    unlabeled_shortest_path_operators(((1, 2), (3, 4), (5, 7), (8, 12))),
    nbits=8,
    weights=(.5, .5, .5, .5),
)
```

Each block uses the ecosystem's exact union-of-shortest-paths operator,
so multiple equally short routes are represented by their union rather
than enumerated as competing path choices. Any other supplied callable
AbstractGraph operator can also be used. As with the base transformer,
summing its raw rows is compatible with `NodeSumCondition`.

## Select a conditional node-field generator

`ExperimentConfig(field_model="regression")` selects the existing direct
node-set predictor. `field_model="flow"` selects conditional flow matching,
with `flow_steps` (positive integer, default 6), `flow_solver` ("euler" or
"heun"), and `flow_prior` ("global", "conditional_mean" or "typed_conditional"). The conditional
mean mode fits a
linear map from request and inventory to the expected mean embedding, with
exchangeable Gaussian residual particles. The typed mode adds shrunk
category-specific means and scales while maintaining exchangeability within
each type. All source statistics are fitted on training data only.
`flow_velocity_loss` chooses "normalized" or "raw"; raw loss uses the
same embedding-coordinate units as graph-regression MSE. Both share the planner, graph head, context reconstruction, generic
decoder, and feasibility interfaces. The flow is stochastic even with neural
dropout disabled, so post-generation latent noise is unnecessary. Fix a
generation seed for reproducibility. Change the inference budget and noise
temperature on a fitted flow via
`model.backbone.set_integration(steps=4, solver="euler", temperature=1.0)`; the
training notebooks expose the field and prior settings, and the generation
notebooks expose optional integration overrides.

For experimental free-running supervision, set
`TrainingSettings(rollout_weight=.3, rollout_steps=2)` to add node, graph
and context losses at a differentiably generated endpoint. Alternatively,
`rollout_context_weight=.5` adds only the context discrepancy on that
endpoint, without a target node assignment. Both weights default to zero;
see the [learning-curve study](experiments/learning_curve.md) for evidence
and computation trade-offs.

To investigate field capacity independently from the decoder and context
readout, `ExperimentConfig(field_width=256, field_layers=6)` overrides
only the node-field architecture. Leaving either option as `None` uses
the corresponding shared `width` or `layers` setting.
`field_condition_dim=128` optionally fits a fixed, train-only truncated SVD
of the normalized conditioning vector inside the field. The public condition
dimension, observer, planner, and typed head remain unchanged. The default
`None` uses the original condition directly.

For direct construction, import `ConditionalFlowSet` from `nodefield`.
It accepts the same condition/node dimensions, capacity, width, layers,
attention heads and slot vocabulary as the regression field, plus the flow
integration settings. The Gaussian prior's coordinate statistics are fitted
on training node embeddings by the standard experiment preparation.

For an anchored source, call `flow.set_anchor(fitted_field.backbone, noise_scale=.5)`
on a compatible flow with global prior before training it. The fitted point field is
frozen, and the particles are independently assigned to its predicted centers
within categories. This remains a joint flow, not an autoregressive generator.

### Anchored flow from an already-fitted generator

The high-quality starting proposal can itself be a conditional source. This
requires a previously fitted direct point field and a repeatable training
batch factory in its saved representation coordinates. For example:

    model.fit_flow(train_batches, validation_batches=validation_batches,
                   node_steps=1600, flow_steps=4, anchor_noise=.5,
                   velocity_loss="normalized", verbose=1)
    model.save("anchored_model.pkl")

This freezes the previous point field as the source and trains only the new
equivariant velocity field. The existing graph head, representation, context
readout, inventory estimator and support policy remain fitted and unchanged.
The refinement uses imitation with graph/context supervision; it does not
refresh the experimental-learning feasibility readout. Sampling supports the
same NodeField generation API, feasibility repair, and deduplication.

### Adapt the graph head to sampled node sets

After either field is fitted, optionally train just the typed graph head on
a balanced mixture of actual real node embeddings and inference-style
samples:

    model.fit_head_on_samples(train_batches, steps=800,
                              generated_fraction=.5, max_examples=4096,
                              validation_batches=validation_batches, verbose=1)

Sampled training node sets use observed graph population sizes and estimated
inventory inputs, with the same final context correction as generation.
Hungarian matching aligns each sample to the actual training labels and
adjacency. This stage freezes the field, context, planner, representation
and support estimator. Mixed examples are cached once; node-only inference
does not evaluate the graph head to generate the cache. Only the typed
head changes. With the optional sample refresh interval the training snapshot
is replaced after a fixed number of optimizer updates, without resetting
the optimizer. An independent validation mixture can be used for early
stopping. The normal training notebooks expose these options through
`FIELD_MODEL="anchored_flow"` and `ADAPT_HEAD_ON_SAMPLES=True`, now the
defaults in both domains. The initial ExperimentConfig uses a regression
field because the anchor must first be fitted; the dataset provenance in
the saved manifest identifies the final field. Four Euler steps, anchor
noise 0.5 and temperatures 1.0 (molecular) / 0.25 (artificial) are the notebook
defaults. The standalone API remains explicit: use the calls above to enable
these stages. Both generation notebooks select the most recent saved
matching field by default, without silently accepting a regression checkpoint.
See [the flow study](experiments/conditional_flow.md) for measured outcomes
and limitations.

For experimental head-only adaptation, `model.fit_head_on_samples(..., sample_draws=4)`
can use several independent node-set draws from each training request, with
the same real/generated mixture per optimizer update. The default remains
one draw; the field is frozen and validation uses a separate single draw.

For repeated-sampling adaptation, the experimental molecular recipe is:

    model.fit_head_on_samples(
        train_batches, steps=400, generated_fraction=.5, max_examples=2048,
        sample_refresh_interval=100, sample_draws=1, seed=3951,
        validation_batches=validation_batches, verbose=1,
    )

This samples four independent snapshots over one persistent optimizer
run. On the reported molecular panel, sequential refresh improved
conditioning fidelity versus exposing the same four draws upfront. Each refresh holds only the current snapshot in memory; validation
uses its own fixed snapshot. The default interval is None (the original
fixed-snapshot schedule). With validation, ordinary patience and
best-checkpoint restoration still apply; the matched research result
reports the prespecified terminal checkpoint. See the
[conditioning fidelity study](experiments/conditioning_fidelity.md).
