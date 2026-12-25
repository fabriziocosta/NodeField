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
| `NodeField.fit(batch_factory)` | Train the typed head and then the matched node generator on a re-iterable factory of encoded training batches. Returns loss history. |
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

## Configuration

One hierarchical `PipelineSettings` object collects the settings.

| Section | Key settings |
|---|---|
| `TrainingSettings` | head/node steps, learning rate, graph/reverse/type loss weights, gradient clip, seed |
| `ContextReconstructionSettings` | context_reconstruction, fitted estimator path, per-node normalization, correction steps, maximum displacement, damping |
| `GenerationSettings` | draws, random seed, latent noise, dropout draws, refinement rounds |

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
  a refiner. Feasibility constraints belong in the decoder.

The generic and molecular decoders share the same connected typed-MILP
engine; chemistry supplies valence constraints and RDKit validity.

## Further workflows

The optional stationary score-field implementation supports older experiments
with `ConditionalNodeFieldGenerator` and `ConditionalNodeFieldGraphGenerator`.
Use the joint-set `NodeField` API for new work. The independent re-encoding
search is available as `GraphReencoder`; use it on an explicit graph and
objective. See the [experiment reports](experiments/README.md) for historical
comparison protocols rather than adding modes to the maintained API.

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

Fit the five-level structural support estimator using only the original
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
rejections. The optional request-local deduplicator uses AbstractGraph's
existing index with canonical non-isomeric SMILES as its molecular identity,
so relabelled nodes or equivalent aromatic bond arrangements are not counted
as new samples. Notebook 04 enables `DEDUPLICATE=True` independently of feasibility.

Notebooks 02 and 04 select this option by default; turn
`USE_FEASIBILITY=False` to disable it. For older saved models, notebook 04
fits and caches a filter using only the original training split, leaving the
model archive and checksum untouched.
