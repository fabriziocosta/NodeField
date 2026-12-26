# NodeField API

Import the maintained pipeline from `nodefield`.
The public API is domain-independent; no graph grammar, chemistry-specific
feature, or reference graph is required by its neural backbone.

## Construct a pipeline

```python
from nodefield import (
    NodeField, ConditionalJointSet, TypedGraphHead, PipelineSettings,
    TrainingSettings, GenerationSettings, ContextReconstruction,
    ContextReconstructionSettings,
)
from nodefield.domains.artificial.adapter import (
    ArtificialRequestPlanner, GenericTypedDecoder,
)

pipeline = NodeField(
    ConditionalJointSet(q_dim=4, node_dim=32, capacity=40),
    TypedGraphHead(node_dim=32, condition_dim=4, n_labels=9),
    planner=ArtificialRequestPlanner(),
    decoder=GenericTypedDecoder(),
    settings=PipelineSettings(
        training=TrainingSettings(head_steps=200, node_steps=1000),
        generation=GenerationSettings(draws=1),
    ),
)
```

## Fit and generate

| Type / method | Contract |
|---|---|
| `EncodedBatch` | q, node embeddings, node categories, typed adjacency, node/edge counts, inventory, slot labels; optional additive goal, reverse target and matching groups. Padding is excluded by the mask. |
| `NodeField.learn_from_experiments(conditions, replay_batches)` | Optionally improve the fitted joint proposer using verified corrections and real training replay; returns an experimental-learning report. |
| `NodeField.fit(batch_factory)` | Learn by imitation: train the typed head and then the matched node generator on a re-iterable factory of encoded training batches. Returns loss history. |
| `RequestPlan` | Requested N/E, optional typed inventory, additive goal and reverse target. The planner sees only q. |
| `NodeField.propose(q)` | Return typed node proposals before decoding. |
| `NodeField.generate(q)` | Return one `GraphCandidate` per request, or `None` if decoding fails. |
| `NodeField.generate_population_samples(q, max_attempts_per_condition=...)` | Batched, bounded sampling of one accepted candidate per distinct request slot. Returns aligned candidates (including failed slots), per-slot raw proposal counts, and optional population-wide deduplication. |
| `NodeField.to(device)` | Move the neural modules to CPU, CUDA, or Apple Metal (MPS). |
| `NodeField.save(path)` / `NodeField.load(path, device=...)` | Save an accelerator-independent CPU checkpoint; optionally load onto a chosen device. |
| `GraphCandidate` | NetworkX graph, initial node proposal, decoder diagnostics. |

Train/validation/test splits are made before fitting representations or
estimators. Supply batches in the fitted coordinates on the chosen device.
A learned molecular inventory may supply atom and bond counts from q;
it must not read a reference molecule at generation time.

## Learn from experimentation

After fitting by imitation, optionally explore new hypotheses by supplying raw
conditioning vectors. The caller chooses the conditions; they need not have
a known reference graph, but must not come from the held-out evaluation split.
Supply **training-side conditions only**
and a repeatable factory of real, already-encoded training batches. The
representation, planner, graph head, context estimator and feasibility model
are not refitted. Only the joint generator's parameters change.

```python
from nodefield import ExperimentalLearningSettings

# q_explore_raw contains unscaled training-side hypotheses, possibly novel.
# independent_error(q, candidates) returns one scalar error per actual graph.
# train_batches and validation_batches yield EncodedBatch in fitted coordinates.
report = model.learn_from_experiments(
    q_explore_raw, train_batches,
    verifier=independent_error,
    validation_batches=validation_batches,
    settings=ExperimentalLearningSettings(
        rounds=2,
        teacher_draws=2,
        teacher_objective="verifier",
        search_budget=12,
        steps_per_round=100,
        batch_size=32,
        replay_fraction=0.5,
        learning_rate=1e-4,
        min_relative_gain=0.025,
        restore_best=True,
    ),
    verbose=1,
)
print(report.statistics)
model.save("experimentally_trained_model.pkl")
```

Each round starts from the current generator. Extra proposals, configured
refinement and a bounded fixed-size local graph search use the ordinary
conditional scorer on actual realized graphs. A teacher is accepted only
when the final graph passes the chosen feasibility checks and lowers the
selected teacher objective. With the default scorer-driven search, an optional
independent verifier may additionally reject misleading readout improvements.
Alternatively select verifier-driven search explicitly when a reliable actual-graph
objective is available. The acceptance discrepancy must meet the gain threshold. Scorers must compare the actual graph, not stale proposal vectors or logits.
The accepted graph is
re-embedded using the existing representation and trained under the
**original requested condition**, not the teacher's own inferred condition.
Real replay supplies a positive fraction of each optimizer batch. This interleaves
imitation and experimentation; self-distillation is the transfer mechanism.
The optional learner-driven scorer remains available, but may be unreliable
on novel conditions. The API does not autonomously choose hypotheses.

| Setting | Meaning |
|---|---|
| `rounds` | Number of refresh-and-train cycles. Teacher examples are regenerated after each round. |
| `teacher_draws` | Number of initial generator draws including the first draw used as baseline. |
| `search_budget` | Cap on additional local-search graph evaluations per decoded request; zero disables local search. |
| `steps_per_round`, `batch_size`, `learning_rate` | AdamW continuation schedule, using the existing node, graph-head and context loss weights. |
| `replay_fraction` | Positive fraction of each update allocated to real replay. Set 1.0 for matched continued-supervision without collecting teachers. |
| `min_gain`, `min_relative_gain`, `max_teacher_error` | Accept only strictly improved verified scores; the gain threshold is the larger of absolute and baseline-relative gain. Optionally also require a maximum final error. |
| `validation_interval`, `patience`, `validation_min_delta`, `restore_best` | Independent real validation, early stopping and restoration. The original (step-zero) weights are eligible for restoration. |
| `use_feasibility`, `candidate_filter` | Use the fitted Boolean feasibility estimator or custom batch Boolean filter for new teacher candidates. |
| `verifier(q, candidates)` | Optional independent graph-level discrepancy returning one finite scalar per actual candidate (lower is better); a second acceptance gate by default. |
| `teacher_objective` | `scorer` (default learned/exact conditional feedback) or `verifier` (explicitly rank actual candidates and accept improvements by the supplied independent verifier). The latter is an oracle-assisted teacher, not evidence of learned-only control. |
| `teacher_relabel_nodes` | Optional same-size node label edits for untyped slots (default false). Typed-slot planners retain their fixed inferred type quotas; no node insertion/deletion or edge-count changes. |
| `teacher_workers` | Optional CPU process parallelism for decoding and teacher search; default 1. Callbacks must be picklable and pure CPU-safe. Small batches may be slower because of worker startup. |
| `preference_weight`, `preference_margin` | Optional margin-ranking loss on independently matched actual initial/corrected node sets. Default weight zero; retain positive teacher imitation and real replay. |
| `teacher_alignment_steps`, `teacher_alignment_lr`, `teacher_alignment_anchor`, `teacher_alignment_radius` | Optional bounded latent alignment of the re-encoded teacher under the frozen typed head, to make the actual corrected graph easier to realize. Exact sum/padding preserved. Disabled by default. |
| `cached_examples` | Optional one-round cache from the exact same starting checkpoint and condition order. Accepted pairs are rescored and filtered for matched student-only ablations; rejected pairs cannot be promoted. Not used for fresh on-policy rounds. |

`report.rounds` records matched teacher discrepancy before/after, acceptance,
optimizer steps, validation and costs. `report.examples` contains each actual
initial/final graph, scores and acceptance status; `report.history` contains
training losses, replay/pseudo counts and validation checks.
`report.statistics` aggregates teacher evaluations, raw attempts, accepted
examples and optimizer work. With independent feedback, readout and verifier
evaluation counts may overlap the selected search-objective count; do not sum them. If no example is accepted, mixed training is
skipped rather than fabricating pseudo-labels. This is an in-place operation:
save the original checkpoint separately for a fair comparison.

A domain adapter implements `encode_generated(graphs, conditions)` in its
existing fitted coordinates, with actual graph labels/adjacency and the
original conditions. A learned scorer may be wrong off-distribution; its
improvement does not prove a meaningful improvement of the student. Always
evaluate independent held-out actual graphs against the same inference
budget, including a real-only continuation control. See the
[experimental learning white paper](EXPERIMENTAL_LEARNING.md) and
[Notebook 07](../notebooks/07_experimental_learning.ipynb).

### Feasibility-guided hypothesis exploration

Use a frozen fitted feasibility estimator that exposes `node_violations(graphs)`.
The matrix for each graph has one row per node and one column per active
feasibility component. The sum reproduces the existing scalar violation
count exactly. The estimator is not refit on generated examples.

```python
from nodefield import (
    ExperimentalLearningSettings, FeasibilityGuidance,
    sample_nearby_interpolations,
)
import numpy as np

# Raw TRAINING condition vectors; optionally supply compatible group keys.
hypotheses = sample_nearby_interpolations(
    q_train_raw, 512, neighbors=8, seed=914,
    groups=inventory_count_groups, min_cosine=.55, max_cosine=.97,
)
q_explore = np.stack([h.condition for h in hypotheses])

report = model.learn_from_experiments(
    q_explore, train_batches,
    settings=ExperimentalLearningSettings(
        teacher_draws=4, search_budget=48, teacher_workers=8,
        replay_fraction=.75, steps_per_round=240,
        feasibility_guidance=FeasibilityGuidance(mode="local"),
    ),
    use_feasibility=True,
)
```

To transfer local variations instead of interpolating along a single segment,
use `sample_neighbor_displacements()` (the MIMIC-style A/B/C policy):

```python
from nodefield import sample_neighbor_displacements

hypotheses = sample_neighbor_displacements(
    q_train_raw, 512, groups=inventory_count_groups, neighbors=24,
    mutual=True, scales=(.5, 1., 1.5),
    projector=lambda q: np.maximum(q, 0),  # molecular count coordinates
)
q_explore = np.stack([h.condition for h in hypotheses])
```

The generic utility transfers `q_A + scale * (q_C - q_B)`, with B a neighbor
of A and C a neighbor of B. Its optional projector is supplied by the caller
(e.g., enforce nonnegative molecular count coordinates); it records
`projection_error` as the L2 change introduced by projection divided by
the L2 size of the intended displacement. It does not assume the
conditioning vector's computation or that a displaced state is realizable.

Groups are optional and are external to NodeField; for molecular NSPPK
they can encode equal node and edge counts. The sampling utility keeps
endpoint pair identities and interpolation coefficients for provenance.
It never assumes a hidden exact target graph.

`FeasibilityGuidance(mode="gate" | "count" | "local")` selects binary
screening, graded global-count search, or the same graded score plus
node-local edit prioritization. The search budget counts distinct
hard-valid scored edit candidates (not raw attempts); the final teacher must
pass the frozen Boolean gate. The default cost adds `weight=.5` times
violation count per node to actual-graph condition discrepancy. The
`max_fidelity_degradation=.025` limit is in the units of the chosen
condition discrepancy (normalized squared descriptor error for the default
molecular scorer). Set `teacher_objective="verifier"` alongside a supplied
independent `verifier` to use that as the fidelity term. The field's
graph decoder, context estimator and feasibility estimator remain frozen.

Teachers report separate `initial_violations`, `final_violations`,
`initial_fidelity`, `final_fidelity` and `feasibility_mode` alongside
the composite errors. No teacher is accepted by the graded criterion alone.
The same actual-graph verification is repeated when reusing a cached
experimental example.

The optional `ExperimentalLearningSettings(local_preference_weight=...)`
also uses node-local diagnostics during training: after independent
permutation matching of the initial and improved node sets, it encourages
the predicted embeddings to be closer to the verified outcome than to the
violating initial nodes. The weights are the measured per-node violations,
not learned classifications. Already feasible initial graphs contribute zero
to this local preference term. Positive teacher imitation and real replay
remain the main losses; the default local preference weight is zero.

When an independent computation of achieved conditioning is available, a
discovery can teach a precise (graph, realized condition) pair instead of
an approximate (graph, requested condition) pair. This is optional:

```python
settings = ExperimentalLearningSettings(
    feasibility_guidance=FeasibilityGuidance(mode="local"),
    achieved_fraction=1.0,
)
result = model.learn_from_experiments(
    q_explore, train_batches, settings=settings,
    condition_observer=external_graph_to_condition,
)
```

The observer accepts actual graphs and returns raw condition vectors. It is
not inferred automatically from the generator; opaque conditions need an
external observer to use this option. The original hypothesis is still
used for search and acceptance and retained as `example.condition`;
`example.training_condition` records the achieved target for training.
The default `achieved_fraction=0` trains under the requested condition.
Intermediate fractions mix achieved and requested labels. Same-request
preference losses are incompatible with relabeling and are rejected.

## Optimize an external graph oracle

A fitted model can optimize **any finite scalar graph objective**, not only its
training condition. Pass an initial population of actual NetworkX graphs (or successful
`GraphCandidate` results from generation) and a callable. The same public method works on molecules and artificial graphs:

```python
result = model.optimize(
    seeds=graphs,
    oracle=score_graph,       # NetworkX graph -> float
    budget=384,               # maximum number of newly evaluated graphs
    maximize=True,
    seed=914,
    verbose=1,
)

best_graph = result.best_graph
best_score = result.best_score
top_five = result.top(5)      # GraphObservation objects (graph, score, source, query)
print(result.statistics)
```

The adaptive policy predominantly improves actual graphs through persistent
node/edge edits, uses a learned scalar-oracle surrogate to screen new
candidates, and periodically explores conditioning space through the original
NodeField generator. The default is conservative: scheduled global probes are eight batches apart
(with earlier probes on local stagnation), and a small fraction of each
exploration batch is allocated globally. Unproductive global excursions become less frequent;
local stagnation increases their allocation. Screening also backs off when
pre-query surrogate ranks fail to correlate with the subsequently measured
scores, and periodically rechecks the model. The pretrained generator and
context model are not retrained. Surrogate predictions are **never** reported
as measured scores or counted as oracle calls.

### Budgets, constraints and stopping

| Argument | Contract |
|---|---|
| `budget` | Hard cap on **individual graph evaluations**, including each distinct feasible initial seed unless its score was supplied. A batched oracle still costs one evaluation per graph. |
| `seed_scores` | Already-measured finite scores aligned with input seeds. They cost zero new calls, and may be used with `budget=0`. Duplicate seeds with inconsistent scores are rejected. |
| `batch_oracle=True` | Oracle receives a list of actual graphs and returns a one-dimensional list/array of finite scalar scores. Otherwise the oracle receives one graph per invocation. No implicit parallel calls are made into a user oracle. |
| `batch_size` | Maximum graph evaluations in one oracle batch (default 12). Smaller batches adapt more often. |
| `max_attempts` | Independent hard cap on raw generated/mutated proposals, default 10 × budget. The optimizer may return fewer evaluations rather than relaxing constraints. |
| `maximize` | `True` for maximization; `False` for minimization. Result scores retain the caller's original sign and units. |
| `target_score`, `patience`, `min_delta` | Optional observed-score target and stagnation stop. Patience is consecutive new graph evaluations without a meaningful improvement. Checked at completed batch boundaries; never uses an unseen target. |
| `time_limit` | Optional soft wall-clock limit in seconds, checked between batches; an in-flight decoder or oracle cannot be preempted. |
| `use_feasibility`, `candidate_filter` | By default inherit the model's learned Boolean feasibility setting. An explicit batch Boolean filter can replace it. All generated candidates must satisfy hard domain checks and the chosen filter. |
| `settings` | Optional `OptimizationSettings` for advanced configuration (see below). |

Exact graph deduplication is shared across both search routes and the initial
population. For molecules the identity is canonical non-isomeric SMILES;
for artificial/general labeled graphs the hash only selects a bucket, followed
by exact labeled isomorphism. The oracle receives a copy of each actual
connected, simple, typed graph. It should depend on graph topology and node/
edge labels rather than IDs or stale generation metadata. Repeated identities
are deliberately not rescored, so use a deterministic oracle or perform
replicate/noise averaging inside the oracle.

By default initial seeds also pass the feasibility filter. If they are known
real, previously scored graphs that should remain as starting points even
outside the learned support, set `filter_seeds=False` explicitly; **all new
proposals still pass the gate**. A rejected/duplicate seed is counted separately
from generated proposal rejections.

```python
from nodefield import OptimizationSettings

result = model.optimize(
    graphs, batch_oracle_function,
    budget=1536, seed_scores=previous_scores,
    batch_oracle=True, maximize=False, target_score=0.0,
    patience=384, max_attempts=20_000,
    settings=OptimizationSettings(
        strategy="adaptive",   # "local" or "global" for controlled ablations
        screen_factor=3,       # 1 disables surrogate screening
        adaptive_screening=True,
        filter_seeds=False,    # known real initial graphs
    ),
)
```

For an arbitrary scalar oracle the default generic surrogate is a bounded
regularized regression on actual-graph features, with a linear/polynomial
kernel and a magnitude coordinate. Molecular generic features combine raw
NSPPK with generic labeled graph-incidence statistics; artificial features
pool fitted node embeddings and graph statistics. Set
`OptimizationSettings(strategy="local", screen_factor=1)` for an inexpensive
graph-only baseline that does not need descriptor encodings.

If the oracle is **known** to be cosine distance or similarity in the
domain's actual descriptor coordinates, opt in to
`OptimizationSettings(surrogate="cosine_distance")` with `maximize=False`
(or `surrogate="cosine_similarity"` with `maximize=True`). This uses the
stronger analytic linear relationship and the visible seed centroid as a
prior. It does not receive the unknown target descriptor. Do not use this
specialized option for an arbitrary property oracle.

The result retains the best observation including seeds; use
`best_new_graph` / `best_new_score` to inspect the best *new* candidate.
They are `None` when no novel graph was evaluated. `history` contains one
cumulative best-score record per completed batch; `observations` contains
every evaluated graph, including seed scores and query indices, with source
`seed`, `local` or `global`. `statistics` separates query count, proposal
attempts, duplicate/invalid/infeasible rejections, descriptor and gate costs,
oracle time, and the explicit stop reason (`budget`, `target_score`,
`patience`, `time_limit`, `attempt_budget`, or `exhausted`).
The best observed result is always retained, including when search exhausts.
Feasibility time is a subcomponent of proposal handling and should not be
added to proposal time. The history additionally records screening factor,
pre-query rank correlation (when available), and planned global quota.

A later call can reuse all measured observations without buying their oracle
scores again (the search state itself is restarted):

```python
continued = model.optimize(
    [o.graph for o in result.observations], oracle,
    seed_scores=[o.score for o in result.observations],
    budget=384, maximize=result.maximize,
)
```

A batch oracle is allowed to parallelize its own evaluations. An exception or
nonfinite return is deliberately surfaced rather than silently fabricated into
a fitness score. If your evaluator is noisy, define its aggregation/retry policy
inside that callable.

### Domain extension

The optimizer has no molecular property or artificial grammar embedded in
its selection loop. The domain adapter supplies a request-local
`SearchSpace`: prepare/identify/validate graphs, provide a persistent local
neighborhood, compute actual-graph `GraphDescription(features, conditions)`,
and repair a proposed condition for decoding. Molecular conditions come from
raw NSPPK; artificial conditions come from the fitted differentiable reverse
context estimator (not the grammar checker or seed metadata). For another
domain implement `domain_adapter.optimization_space(model, seeds, settings)`
or pass an explicit `space=` object. Without a graph-to-condition map, the
default labeled graph space performs local search; explicit `strategy="global"`
requires such a map. All the core search mechanics and accounting are shared.

See [Oracle-driven graph optimization](OPTIMIZATION.md) for the algorithm
and budget allocation, and [Notebook 06: oracle optimization](../notebooks/06_oracle_optimization.ipynb)
for executable molecular and artificial examples and the policy comparison.

## Configuration

One hierarchical `PipelineSettings` object collects the settings.

| Section | Key settings |
|---|---|
| `TrainingSettings` | head/node steps, learning rate, graph/reverse/type loss weights, gradient clip, seed |
| `ContextReconstructionSettings` | context_reconstruction, fitted estimator path, per-node normalization, correction steps, maximum displacement, damping |
| `GenerationSettings` | draws, random seed, latent noise, dropout draws, refinement rounds |

## Inject structural priors through the node representation

The neural generator does not require NSPPK node embeddings. A domain expert
can choose an AbstractGraph decomposition and vectorize its base-node
memberships with the existing `AbstractGraphNodeTransformer`. The domain
study accepts a scikit-learn-shaped node transformer
(`fit(graphs)`, `transform(graphs)` returning one feature row per base node).

```python
from abstractgraph.operators import add, degree, neighborhood, cycle, union_of_shortest_paths
from nodefield import AbstractStructureNodeEncoder
from nodefield.domains.artificial.study import ArtificialStudy

decomposition = add(
    degree(value=(1, 2)),
    neighborhood(radius=(1, 2)),
    cycle(),
    union_of_shortest_paths(length=(1, 4)),
    dedup=False,
)
study = ArtificialStudy(
    node_transformer=AbstractStructureNodeEncoder(
        decomposition_function=decomposition, nbits=10,
    )
)
# Fit with ExperimentConfig(context_mode="nonlinear") (or "linear").
# The existing NodeField.fit()/generate()/learn_from_experiments() APIs are unchanged.
```

`AbstractStructureNodeEncoder` wraps the AbstractGraph node transformer,
strips semantic labels before decomposition and retains the same base-node
ordering. Its optional topology cache uses a hash only as a bucket and
exact isomorphism for row remapping. Custom operators do not cache by
default. To retain node/edge labels, supply an ordinary
`abstractgraph.vectorize.AbstractGraphNodeTransformer` directly.

```python
from abstractgraph.vectorize import AbstractGraphNodeTransformer
from nodefield.domains.molecular.study import MolecularStudy

study = MolecularStudy(node_transformer=AbstractGraphNodeTransformer(
    nbits=10, decomposition_function=decomposition, return_dense=False,
))
# Use linear/nonlinear context mode: the conditioning vector is still the
# exact molecular NSPPK descriptor, and no additive node-sum law is assumed.
```

For an opaque condition vector, the artificial study can also accept
paired graph records with a custom getter, and fit a generic count planner
rather than assuming the components of q have known meanings:

```python
opaque = ArtificialStudy(
    node_transformer=AbstractStructureNodeEncoder(decomposition_function=decomposition),
    condition_getter=lambda graph: graph.graph["q"],
    learned_planner=True,
)
```

The separate public `LearnedRequestPlanner.fit(q, node_counts, edge_counts,
inventory=None)` accepts arbitrary paired data and predicts feasible graph
sizes and optional integer category counts. Its training plan uses observed
sizes; inference uses predicted sizes. It does not know whether q is a
sum, a descriptor, or a separate external measurement. Use an independent
`condition_evaluator` callback when evaluating custom conditions; the
original artificial grammar checker is not applicable to arbitrary q.
The artificial optimization adapter preserves continuous opaque condition
coordinates and clips to observed training bounds instead of rounding four
structural controls.

The default molecular representation remains its established exact additive
NSPPK projection. A custom node transform is independent of that graph-level
target: the fitted reverse map bridges the two feature spaces. Domain
knowledge is in the decomposition, not in hand-coded generators or edit
moves. See [observer diagnostics](experiments/shared/reflective_observer_diagnostics/README.md)
for structural feedback and representation tests.

## Context reconstruction

The same stage estimates the requested context from a set of node embeddings.

| Mode | Map | Correction |
|---|---|---|
| `sum` | Known identity on additive node coordinates | Exact analytic projection |
| `linear` | Learned affine map of pooled node sums and count | Minimum-change correction |
| `nonlinear` | Attention/DeepSets or pooled nonlinear map | Bounded differentiable correction |

For a learned mode, supply a trained reverse estimator via
`ContextReconstruction.from_settings(settings)` or directly via `context=...`.
The known sum needs a matching additive goal. Arbitrary structural controls
instead use a learned context estimator.

```python
reverse = ContextReconstruction.from_settings(
    ContextReconstructionSettings(
        context_reconstruction="nonlinear",
        estimator_path="reverse.pt",
        steps=6,
    )
)
```

The reverse map is frozen while training the generator, but its loss is
differentiable through the generated node vectors. Train the map only on
the training split. If the estimator was fit on q/N, use
`target_per_node=True` consistently.

## Feedback and refinement

- `ConditionFeedback` combines `DirectDescriptorFeedback`,
  `PredictedConditionFeedback` and `ScalarErrorFeedback` with explicit weights.
- `ReembeddingScorer` evaluates actual generated graphs using the fitted
  representation and these feedback terms.
- `DenoisingRefiner` proposes graph edits from a trained denoiser; the
  pipeline accepts them only when the chosen scorer improves.
- Multiple draws require a scorer; refinement requires both a scorer and
  a refiner. Hard graph construction constraints are distinct from learned support.

Both domains now use the unrestricted `GenericTypedDecoder`. The molecular
adapter supplies label vocabularies, not a chemical valence constraint or
validity predicate in the solver. Existing saved models retain their archived
decoder until explicitly switched with `model.use_generic_decoder()`; the
molecular generation notebook switches automatically. Learned structural
support alone guides repair and gates acceptance. RDKit validity is measured
after generation, so a learned false positive is visible rather than excluded.

## Configurable GraphStudy and identical notebooks

The maintained training notebooks use a single study class. The data cell
constructs a `Corpus` and an example-to-graph conversion. Separate settings
select the external condition, node representation, reverse readout, inventory
and feasibility decomposition:

```python
from nodefield import GraphStudy, NSPPKCondition, FeasibilityDecomposition
from abstractgraph.operators import neighborhood, cycle
from nodefield.representation.graph_support import labeled_three_edge_paths

study = GraphStudy(
    to_graph=to_graph,                  # source example → labeled NetworkX graph
    condition_provider=NSPPKCondition(), # or MetadataCondition(getter)
    node_labels=node_labels, edge_labels=edge_labels,
    node_representation="nsppk",         # or "abstract" plus node_transformer
    node_scaling="standard",
    feedback="direct",                   # "auto", "learned", "hybrid"
    supplied_counts=None,                # optional exact N/E callback
    learn_node_inventory=True, learn_edge_inventory=True,
    enforce_node_inventory=None, enforce_edge_inventory=None,  # learn stability
    inventory_fit_limit=None,            # cap independently of representation fit
    feasibility_decompositions=[
        FeasibilityDecomposition("local", neighborhood(radius=1)),
        FeasibilityDecomposition("rings", cycle()),
        FeasibilityDecomposition("path3", labeled_three_edge_paths),
    ],
    feasibility_unlabeled=False,
    evaluator=independent_evaluator,
    training_source=original_training_source,
)
# Choose context_mode="sum", "linear", or "nonlinear" in ExperimentConfig.
model, batches = prepare_experiment(study, corpus, config)
```

`MetadataCondition` reads any external vector from the graph example.
`NSPPKCondition` is a computable external graph descriptor; its rooted sum is
verified before using exact-sum context reconstruction. The node representation
and context mode are independent: either domain can use rooted NSPPK or a
provided AbstractGraph node transformer with a learned readout.

All feasibility decomposition operators learn positive support, with an
optional unlabeled transform. The estimator, vocabulary, condition provider,
inventory and representation are persisted with the model. Reporting does not
gate the generator. The shared [training and generation workflows](ARCHITECTURE.md#configurable-study-and-notebook-boundary)
are the recommended starting point for new domains.

## Further workflows

The maintained public generation API is `NodeField` with a joint
conditional set model. The independent re-encoding search is available as
`GraphReencoder`; use it on an explicit graph and objective. Sequential and
stationary-score graph-generation experiments are archived, not alternate
runtime options. See [experiment reports](experiments/README.md).

Keep notebooks as clients of the installable package. Reusable Python code
belongs in `src/`; notebooks should contain settings, calls, plots and
explanations. Preserve rendered results for measured studies, and never
present stale outputs as a newly executed configuration.


## Repeatable studies

`nodefield.experiments.runner` provides the shared high-level training protocol.
A `Corpus` supplies separate train and held-out factories, a domain adapter
supplies the representation, planner, decoder and evaluation, and
`ExperimentConfig` selects the architecture and training budget.

```python
from nodefield.experiments.runner import ExperimentConfig, run_experiment, load_run
from nodefield.domains.artificial.study import ArtificialStudy, artificial_corpus

fit, metrics, candidates, run = run_experiment(
    ArtificialStudy(), artificial_corpus(), ExperimentConfig("artificial"),
    ".artifacts/runs",
)
fit = load_run(run)  # only load locally trusted model archives
graphs = fit.generate([[5, 3, 3, 2]])
```

The molecular study uses `MolecularStudy` and `molecular_corpus`, with
`context_mode="sum"` for exact additive NSPPK. Select linear/nonlinear when
fitting a learned reverse map; enable `hybrid_feedback` to add its score
to direct molecular descriptor error. The artificial adapter requires linear
or nonlinear reconstruction. Both have a single training path.

`MolecularStudy(root_only=True)` selects a single additive rooted NSPPK
projection, with no separate local vector. With sufficient representation
examples it uses twice `ExperimentConfig.embedding_dim` coordinates, matching
the total node dimension of the default two-projection representation.
All coordinates then participate in the exact sum constraint.
Set `root_graph_weight=0` to fit the additive projection on node rows,
`1` for graph sums, or `.5` for one joint projection balancing node- and
graph-descriptor reconstruction. All preserve linear additivity.
With `root_only=True`, optional `root_projection_steps=500` additionally
refines the common linear subspace with a temporary graph decoder and tied
node/graph descriptor reconstruction losses before fitting NodeField.

By default `MolecularStudy()` computes one rooted NSPPK vector per node
and fits two independent projections of those same features: one on node
rows and the other on graph sums. Only the latter block is constrained by
the exact sum. For historical experiment reproduction, `local_from_root=False`
selects the previous separate local kernel. Existing saved models retain
their fitted representation.
The run directory stores a versioned manifest, model checksum, training
history and actual decoded graphs/metrics. The in-memory option caches encoded
training examples; streaming reads batches from a repeatable source.


### Validation and early stopping

Pass a validation batch factory independent of both the training and final
test partitions. Fit the representation only on training graphs.

```python
training = TrainingSettings(head_steps=2000, node_steps=10000,
                            patience=10, validation_interval=100,
                            min_delta=1e-4, restore_best=True)
# ... build the model with these settings ...
history = model.fit(train_batches, validation_batches=validation_batches, verbose=1)
model.save(model_path)
```

Patience counts consecutive **validation checks**, not optimizer steps. The
decoder and node generator each have their own validation tracker and best
checkpoint. The best decoder is restored before node-set training begins.
The lowest validation loss is restored also when the step budget is exhausted.
With `patience=None` the run uses its full step budget; best restoration still
works if a validation factory is supplied. In molecular experiments, a fixed
fraction of non-test scaffold groups is reserved for validation. The original
test assignment is unchanged.

### Optional Boolean molecular feasibility

Fit the six-level structural support estimator using only the original
training corpus, then save the fitted NodeField as usual:

```python
model.fit(batches, validation_batches=validation_batches,
          feasibility_examples=corpus.train(), verbose=1)
model.save(run / "model.pkl")
result = model.generate_samples(
    condition, n_samples=12, max_attempts=120,
    use_feasibility=True, deduplicate=True,
    seed=42, verbose=1,
)
print(result.statistics)
```

`GenerationSettings(use_feasibility=True, deduplicate=True)` sets persistent
model defaults. The generation methods may override them per call.
NodeField owns the estimator fitting and recovery lifecycle, and delegates
the construction of domain-specific validators and duplicate keys to its
adapter. The feasibility predicate returns one Boolean per decoded graph. There is
no probability threshold and no negative training corpus. Rejection sampling
counts every individual proposal, stops at the requested count or strict
budget, and never returns a rejected graph. Surplus feasible proposals in
the final batch are ranked by the existing conditioning scorer. Pass
`proposal_draws=1` when an external oracle should score individual accepted
samples without surplus pre-ranking; the proposal cap still applies. The returned
statistics distinguish decoder failures, feasibility rejections, and duplicate
rejections. The optional request-local deduplicator uses a
shared exact typed-graph isomorphism index, so relabelled nodes are not counted
as new samples. This does not collapse chemically equivalent but non-isomorphic
Kekulé arrangements and does not require RDKit or valid SMILES. Notebook 04 enables `DEDUPLICATE=True` independently of feasibility.

Notebooks 02 and 04 select this option by default; turn
`USE_FEASIBILITY=False` to disable it. For older saved models, notebook 04
fits and caches a filter using only the original training split, leaving the
model archive and checksum untouched. A saved five-level estimator is extended
with just the new labeled three-edge path support, cached beside that archive.
The path decomposition represents all simple paths of exactly three edges
with node and edge labels; it learns from positive examples rather than
hard-coding forbidden cumulene chains.

### Optional node-local feasibility repair at generation time

Use the same inference API in either domain:

```python
result = model.generate_samples(
    condition, n_samples=12, max_attempts=120,
    use_feasibility=True, feasibility_repair_budget=24,
    deduplicate=True,  # molecular domain
    seed=42, verbose=1,
)
print(result.statistics)
```

A positive `feasibility_repair_budget` is the maximum number of additional
unique, hard-valid candidate graphs scored per rejected decoded proposal.
Zero restores ordinary Boolean rejection sampling. A positive budget
requires the fitted Boolean gate and a condition scorer. The option is
also available on `generate`, `generate_population_samples`, and
`GenerationSettings` (default zero).

When too few initial draws pass, the existing local search ranks edits
touching high-violation nodes, retaining random exploration. It preserves
node type inventory, node/edge counts, connectivity and hard decoder
edge-type inventories. In unrestricted molecular decoding, chemically invalid
graphs are allowed during and after repair: labeled radius-1 and three-edge
path support provide learned constraints. RDKit is strictly report-only.
The repair uses the
same actual-graph conditioning discrepancy to score edits and accepts
only a zero-violation graph passing the original Boolean predicate, with
at most 0.025 additional conditioning discrepancy relative to its initial
graph. It stops after the first successful scored batch or the budget.
Deduplication still acts on final graphs. The raw neural proposal cap is
unchanged; additional scored edits and raw edit attempts are reported
separately as `repair_evaluations` and `repair_edit_attempts`, alongside
`initially_feasible`, `repair_attempted` and `repaired`.
No retraining is required. No infeasible fallback is returned.

The [artificial 02](../notebooks/artificial/02_generate.ipynb) and
[molecular 04](../notebooks/molecular/04_generate.ipynb) generation notebooks
enable it by default with budgets 24 and 96 respectively. The latter is
higher because unrestricted decoding makes more rejected initial proposals.
The generation statistics refer to learned support, not RDKit validation.
The notebook independently reports the fraction RDKit-valid among returned
graphs and shows the decoded structure even when SMILES conversion fails.
See [feasibility-aware decoding](ARCHITECTURE.md#feasibility-aware-decoding).
Turn off repair for matched rejection-only baselines, or disable
feasibility entirely to study the unassisted generator.

### Opaque artificial conditioning and learned inventory

The current artificial training notebook enables the generic request planner:

```python
study = ArtificialStudy(
    node_transformer=transformer,
    learned_planner=True,
    learn_node_inventory=True,
    learn_edge_inventory=True,
)
```

The learner reads paired numerical conditioning vectors and actual training
graphs. It estimates node and edge counts, and optionally node-label and
edge-label counts, using regularized regression. Integer projection enforces
nonnegative counts and generic simple connected graph constraints. It fits
the inventory estimator on the entire training partition, independently of
the representation-fit sample cap.

By default, predicted label inventories are enforced by the generic decoder
only when repeated observations of the same condition show stable counts.
If counts vary, the model can predict their expected values without forcing
every generated instance to share the same category histogram. Explicit
`enforce_node_inventory` and `enforce_edge_inventory` overrides are available.
The node-type inventory, if enabled, supplies the node field's slots; edge
category counts are allocated by maximum-probability assignment after
connected topology reconstruction. No motif-to-label mapping is supplied.

With the learned planner, the artificial condition is opaque during fitting,
generation, feasibility feedback and model selection. The exact grammar
checker is reserved for independent evaluation. The learned set-to-context
map supplies the conditional discrepancy instead. The explicit analytic
planner remains available for comparisons with historical experiments, but
is not the default in the maintained notebook.
