# NodeField architecture

The maintained joint-generation API is `NodeField.fit()` / `NodeField.generate()`
in `pipeline.py`. All Python implementation is installed from
`src/conditional_node_field_graph_generator/`; there is no checkout-local
`scripts/` source tree. Experiment entry points are package modules, runnable
with `python -m conditional_node_field_graph_generator.experiments.<experiment>`.

## Dependency direction

| Stage | Implementation | Boundary |
|---|---|---|
| Condition and inventory | `RequestPlanner` | q → `RequestPlan` (N, E, inferred category counts, optional additive goal) |
| Joint node field | `ConditionalJointSet` | batched encoded q and mask → node vectors |
| Context reconstruction | `ContextReconstruction` | sum / linear / nonlinear; training loss and bounded latent correction |
| Typed graph head | `TypedGraphHead` | node vectors → typed label, degree and edge distributions |
| Graph realization | `GraphDecoder`, `connected_milp` | `NodeProposal` → graph or explicit failure |
| Actual graph feedback | `ReembeddingScorer`, `ConditionFeedback` | generated graphs → comparable discrepancies |
| Learned refinement | `DenoisingRefiner` | graph and condition → candidate corrected graph |
| Training | `EncodedBatch`, `joint_training_loss` | permutation matching and graph-balanced losses |

The domain adapters supply representations, inventory predictions and constraint
rows. In particular, artificial graphs use generic connected typed reconstruction;
molecules add valence/bond-category constraints and an RDKit validity predicate.
Both call the same sparse connected-MILP engine. The domain checker is used for
evaluation, not supplied to the node-field generator.

`PipelineSettings` groups training, generation and context parameters; the
pipeline receives typed callables instead of passing itself to services.
A decoder or refiner that violates requested N/E or simple-graph connectivity
is rejected. Scoring uses the actual decoded graph and requested condition, never
the target graph. Portfolio size and refinement rounds are explicit budgets.

## Public usage

```python
from conditional_node_field_graph_generator import (
    NodeField, ConditionalJointSet, TypedGraphHead, PipelineSettings,
    TrainingSettings, GenerationSettings, ContextReconstructionSettings,
)
from conditional_node_field_graph_generator.domains.artificial import (
    ArtificialRequestPlanner, GenericTypedDecoder,
)

model = NodeField(
    ConditionalJointSet(q_dim=4, node_dim=32, capacity=40),
    TypedGraphHead(node_dim=32, condition_dim=4, n_labels=9),
    planner=ArtificialRequestPlanner(),
    decoder=GenericTypedDecoder(),
    settings=PipelineSettings(
        training=TrainingSettings(head_steps=200, node_steps=1000),
        generation=GenerationSettings(draws=1),
    ),
)
# train_batches is a repeatable factory of EncodedBatch objects.
model.fit(train_batches)
graphs = model.generate([[4, 3, 2, 2]])
```

`generate()` returns `GraphCandidate` records (networkx graph, initial proposal
and solver diagnostics), with explicit `None` on decoding failure.
Learned reverse correction requires a fitted context estimator; attach one
with `context=...` or `PipelineSettings(context=ContextReconstructionSettings(...))`.
Multiple draws require a candidate scorer. Denoising is optional and accepted
only if the same scorer improves.

## Research history

The older stationary score-field and recurrent model interfaces remain
available for reproducing historical notebooks and checkpoints. No new
joint-generator algorithms should be implemented there; use the public
pipeline and reusable stage modules. The old homogeneous binary re-encoding
baseline is now an explicitly named historical experiment, not a production
algorithm switch. The old score-field neural implementation, data batching and
proposal refinement have been separated into independent modules. Encoding
receives vectorizers, settings and fitted state rather than the whole facade.
Archived pickle names from the old script tree are migrated only when loading
trusted saved artifacts. No import alias or second package is installed.

## Reproducibility

```bash
python -m pip install -r requirements/research.txt '.[dev,training,synthetic]'
python -m conditional_node_field_graph_generator.experiments.shared_pipeline_smoke
python -m pytest -q
```

The dependency manifest pins the same public AbstractGraph and NSPPK revisions
used by the trained models; newer releases have changed their encoding API.
The smoke test trains and generates small graphs in both domains without
datasets or checkpoints. GitHub Actions runs it and the regression suite.
Notebooks retain archived study outputs and can call the installed package.
Large historical checkpoints stay local and are not committed.

## Refactor verification

Against commit `f05538b`, eight genuine artificial and eight molecular requests
were replayed with the same trained weights and seeds. All 16 latent node
arrays, typed edge probability arrays, and decoded typed adjacency matrices
were bit-for-bit identical. Real-model smoke checks through the new public
pipeline generated four connected artificial graphs (three of four exact
parameter classes) and four valid count-correct molecular graphs.
These are regression checks, not a new estimate of generalization quality.

To reproduce the full checkpoint equivalence test on a machine with these
local artifacts, run:

```bash
python -m conditional_node_field_graph_generator.experiments.refactor_replay --baseline f05538b --count 8
```

The tool runs the original Git revision and the installed implementation in
separate interpreters. It exits nonzero if any of the 48 compared arrays differs.
The [verified manifest](experiment_results/shared_pipeline_refactor/manifest.json)
records the results and test environment.
