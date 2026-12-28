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
    conditioning_refinement_budget=24,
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

After repair and selection (including initially feasible graphs), optionally
set `conditioning_refinement_budget=24` to search up to 24 additional scored
graph edits per selected sample. The search measures the actual graph's
condition discrepancy after each edit; only strictly improving, Boolean-feasible
children can become new search parents. Unsupported or non-improving alternatives
still consume the scored-edit budget. Hard inventories and connectivity are
preserved; if no improvement is found or a refinement would duplicate another
selected graph, the original sample is retained. Repair requires `use_feasibility=True`. Conditioning refinement is independent:
when feasibility is disabled it still preserves connectivity and hard inventories,
but does not consult the feasibility estimator. The refinement budget defaults to
zero in the core API; the notebooks expose the independent REFINE_CONDITIONING switch.
No retraining is needed. `generate`, `generate_samples`, and
`generate_population_samples` support the same option. Result statistics
separately report `refinement_attempted`, `refined`,
`refinement_evaluations`, and `refinement_edit_attempts`.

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

### Adapt the graph head and learn verified preferences

After fitting the final field (including anchored flow when used), the standard
training notebooks call:

    from nodefield import DecoderPreferenceSettings

    history = model.fit_decoder(
        train_batches, validation_batches=validation_batches,
        steps=400, generated_fraction=.5, max_examples=2048,
        sample_refresh_interval=100,
        preference_settings=DecoderPreferenceSettings(
            steps=200, max_examples=1024, validation_examples=64,
            radii=(.05, .15, .3), gradient_ratio=.3,
        ),
        condition_error=None, verbose=1,
    )

This is the default schedule of the high-level decoder training method.
The field, representation, planner and context estimator remain fixed.
In particular the **Decode / score experimental alternatives** phase gathers
measured graph preferences; its subsequent optimizer updates only the graph
head. To train the field on verified discoveries use the separately exposed
`learn_from_experiments` API. Ordinary interleaved feasibility learning is
another field-training signal, distinct from the decoder preferences.
The first phase refreshes generated-node snapshots and aligns them to real
targets with Hungarian matching. Then the second phase decodes small
perturbations of the sampled embeddings and selects graphs with independently
verified lower condition error and no increase in learned feasibility
violations (when support is fitted). A preference loss increases the
relative score of the verified graph over the original at identical latent
coordinates. Real/aligned imitation and KL trust regularization remain active.
Validation uses fixed independent sampled node sets and actual measured error,
with baseline checkpoint selection and a support non-regression penalty.

For observed descriptors such as NSPPK, `condition_error=None` selects relative
L2 between the requested vector and actual graph embedding. For arbitrary
parameters supply a callable `condition_error(conditions, graphs)` returning
one nonnegative error per graph in paired order. Artificial graphs use:

    from nodefield.domains.artificial.study import artificial_condition_error
    model.fit_decoder(train_batches, validation_batches=validation_batches,
                      condition_error=artificial_condition_error, verbose=1)

The callback measures the actual graph against the requested grammar, without
reference graphs or metadata. NodeField does not know the motif definitions.
If no independent score is available, `fit_decoder` reports that preferences
were skipped; explicit `fit_decoder_preferences` requires a verifier.
Set `preference_settings=None` to disable preference learning or
`sample_refresh_interval=None` for fixed snapshots. The default preference
budget is up to nine decodes per training example, plus validation; reduce
`max_examples` and `validation_examples` in DecoderPreferenceSettings for
faster iterations. The molecular evidence supports the approach but not
unconditional superiority across domains; artificial efficacy remains to
be established. The production probes rely on the existing context direction
and random perturbations rather than requiring a separately calibrated
research observer.

The lower-level `fit_head_on_samples` and `fit_decoder_preferences` methods
also remain independently callable for ablations. The former retains its
fixed-snapshot default for controlled historical comparisons.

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


### Graph-to-condition observer

For an opaque conditioning vector, train an optional direct interpreter of
actual graphs with NodeField's residual MLP, using the same AbstractGraph
decomposition as the node representation:

    from nodefield import GraphConditionRegressor, ResidualMLPRegressor, GraphAdapter
    observer = GraphConditionRegressor.from_node_transformer(
        node_transformer, workers=4,
        estimator=ResidualMLPRegressor(width=256, dropout=.1, epochs=200,
                                      patience=20, device="auto"),
    )
    study = GraphAdapter(
        condition_provider=condition_provider,
        node_labels=node_labels, edge_labels=edge_labels,
        node_representation="abstract", node_transformer=node_transformer,
        graph_condition_regressor=observer, graph_condition_fit_limit=4096,
        feedback="graph",
    )

`prepare_experiment` automatically fits the observer from real training
pairs. `model.predict_graph_condition(graphs)` returns one predicted vector
per actual graph. `model.fit_graph_condition(graphs, measured_conditions)`
refits the observer on a caller-provided dataset, without updating the
NodeField backbone or decoder weights. Keep the observed examples when adding experimental outcomes;
never use a requested vector as the target for an unsuccessful realization.
For a node encoder with several distinct decomposition blocks, explicitly
supply an observer decomposition instead of assuming a single shared operator.

The feedback settings are independent of the latent context readout:
`learned` uses the original set-to-context interpreter on re-encoded graphs,
`graph` uses the neural graph observer, and `graph_hybrid` adds the graph estimate to
direct descriptor error when the descriptor is observable. Verified preference
learning still requires the actual condition-error callback: the graph
regressor is a surrogate, not ground truth.

### Per-parameter quality and graded negative examples

Use `FeasibilityDecomposition(name, operator, hash_mode="canonical")` when
the arrangement of fragments matters. Fast hashing summarizes local signatures,
whereas canonical hashing includes rooted structure and a canonical DFS
certificate; both remain bounded hashes, not exact graph identity. Defaults
remain fast for other decompositions.

`ParameterQualityEstimator(decompositions, parameter_groups)` fits positive
support and returns one bounded quality coordinate per named parameter.
The mapping can assign several decompositions to a parameter. For example,
connected cycle pairs and elementary cycles measure cycle-length plausibility;
terminal arm pairs with a preserved junction marker measure arm uniformity.
Canonical hashing distinguishes equal-total but differently arranged pairs.

The artificial condition provider `ArtificialParameterQualityCondition`
appends these scores to its measured base parameters. It requires a fitted
support estimator on real positives before fitting mixed examples. The
artificial training notebook configures this automatically. A five-parameter
request becomes ten coordinates; a plain five-vector in the generation
notebook automatically appends ideal qualities. The full augmented condition
may also be supplied. The mode is independent from the generator architecture.
In the artificial notebook `MAX_TRAIN_COUNT` caps the pristine count; at
`DEGRADED_TO_PRISTINE=3.0`, 10,000 actual pristine examples yield 40,000 total
training examples. Keep the positive-support fit pristine-only. See the
[matched-pristine experiment](experiments/quality_scaling.md) for the benefit,
compute cost and held-out split audit. Molecular training does not yet use
graded augmentation.
See [experimental learning](04_experimental_learning.md#graded-counterexamples-and-per-parameter-structural-support).

For graph observation, the optional `pooling="moments"` retains raw counts,
mean, standard deviation, maximum and occupancy of each node feature under
the same decomposition. The default artificial observer uses this pooling,
which is permutation invariant and does not pass through node SVD. Moment
pooling currently uses fast node hashing; choose `pooling="counts"` with
`hash_mode="canonical"` if full canonical graph-fragment hashing is desired.

For the independent training and inference switches, see [component ablation](06_ablation.md).

### Minimum fragment support and graded repair

The shared AbstractGraph-ML feature feasibility estimator counts the number
of training graph observations containing each nonzero feature bucket. A
`FeasibilityDecomposition` accepts `min_support=3` by default for newly fitted models; choose 1 for the historical Boolean gate, or another positive integer for a typicality prior. Hash collisions are still
possible; canonical hashing and joint-fragment decompositions can encode
more specific structural constraints.

For a model whose feasibility has been fitted with graph support counts:

```python
from dataclasses import replace

# Change a fitted model's gate without refitting or re-vectorizing the corpus.
model.feasibility_estimator.set_min_support(5)
# Or select a threshold per named decomposition.
model.feasibility_estimator.set_min_support({"valence": 5, "cycle_composition": 2})

# Independently select graded, node-local support-deficit repair guidance.
model.settings = replace(model.settings, generation=replace(
    model.settings.generation, repair_guidance="support"))
samples = model.generate_samples(condition, n_samples=12, max_attempts=120,
    use_feasibility=True, feasibility_repair_budget=96)
```

The ordinary `gate`, `count` and `local` guidance modes are unchanged;
`support` weights rare and unseen features by their normalized support
shortfall and still requires the Boolean gate to pass before returning
a candidate. `support_deficits` and `node_support_deficits` expose the
measured graph and node contributions. Increasing the threshold is not
a chemical validity guarantee, and can reject legitimate rare molecules.
The estimator fits by bounded batches; optional unlabeled isomorphism
caching compresses repeated observations with their integer multiplicities
so the support counts remain exactly the same with caching enabled.
Existing Boolean-only checkpoints retain threshold-1 behavior but need
a support refit before a higher threshold or deficit guidance can be used.

## Optional component-based training augmentation

The AbstractGraph ecosystem's conditional assembler can recombine existing
mapped base subgraphs under an interpretation-graph scaffold. This is a
preparation-stage augmentation, not a replacement for NodeField, an
experimentally learned preference, or a rule that the original condition is
unchanged. Install the optional `augmentation` dependency to use the assembler.

```python
from nodefield import GraphAugmentationSettings, NSPPKCondition, augment_graphs
from abstractgraph.operators import add, compose, cycle, intersection_edges, name, tree

decomposition = compose(
    intersection_edges(),
    add(compose(name("cycle"), cycle()), compose(name("tree"), tree())),
)
observer = NSPPKCondition().fit(real_training_graphs)
# The support estimator must be fitted only on the original real training graphs.
# train_partition is an optional predicate representing the existing split rule.
result = augment_graphs(
    real_training_graphs,
    decomposition_function=decomposition,
    condition_provider=observer,
    feasibility_estimator=real_training_support,
    partition_accepts=train_partition,
    settings=GraphAugmentationSettings(
        augmentation_factor=10,   # ten additional accepted graphs per original
        max_total_attempts=4096,
        min_nodes=15, max_nodes=30,
    ),
)
augmented_training_graphs = real_training_graphs + result.graphs
print(result.accepted, result.requested, result.achieved_factor)
```

The requested count is a target, not a guarantee: component assembly,
connectivity, exact graph deduplication, structural support and train-partition
membership are checked with a bounded attempt budget. The original corpus is
retained. The measured `result.conditions` correspond to the accepted graphs
in order. A condition provider must be observable and fitted without
held-out data; an opaque metadata label or learned inverse prediction cannot
supply this supervision. For a fair small-data experiment, fit the
representation/planner and feasibility estimator on the same real training
graphs for each arm, then compare real-only repeated batches against
real-plus-generated batches with equal optimizer updates.

The default factor is zero (disabled). The generated graphs are synthetic
training examples, not new empirical observations, so do not count them as
additional independent evidence when fitting feasibility support.

Notebook `01_train_mol.ipynb` exposes `AUGMENTATION_FACTOR` (0 disables;
10 requests ten additional accepted graphs per original), a global attempt
cap, an attempts-per-graph budget and the explicit component decomposition.
Its `prepare_experiment(..., augment_training=callback)` hook runs after
real-only representation, context, planner and observer fitting but before
training-batch encoding. The callback fits feasibility on the original
graphs and returns accepted additional graph examples. The batch encoder
measures their true conditioning using the fitted provider. The combined
training order is reproducibly shuffled; the original training count,
effective count, requested/accepted counts and rejection statistics are
retained in the run manifest. Validation and held-out batches are untouched.
