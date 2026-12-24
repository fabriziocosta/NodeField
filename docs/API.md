# NodeField API

Import the maintained pipeline from `conditional_node_field_graph_generator`.
The public API is domain-independent; no graph grammar, chemistry-specific
feature, or reference graph is required by its neural backbone.

## Construct a pipeline

```python
from conditional_node_field_graph_generator import (
    NodeField, ConditionalJointSet, TypedGraphHead, PipelineSettings,
    TrainingSettings, GenerationSettings, ContextReconstruction,
    ContextReconstructionSettings,
)
from conditional_node_field_graph_generator.domains.artificial import (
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
