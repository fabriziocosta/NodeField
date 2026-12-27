<p align="center">
  <img src="docs/assets/nodefield-logo.png" alt="NodeField" width="420" />
</p>

# NodeField

**A domain-independent framework for conditional graph generation and optimization.**

NodeField learns to construct a graph from a vector describing a desired outcome.
The condition can be a graph descriptor, a set of structural parameters, an
external embedding or any numeric representation paired with training graphs.

The central idea is to separate the intention, the representation of the parts,
the construction of the whole, and the evaluation of what was actually made.
Domain knowledge enters through configurable structural decompositions, not
through a domain-specific generator.

## How it works

```mermaid
flowchart LR
    Q[Condition vector] --> P[Inventory planner]
    Q --> A[Joint regression anchor + noise]
    P --> A
    A --> F[Equivariant conditional flow]
    Q --> F
    F --> R[Context reconstruction]
    R --> H[Typed graph head]
    H --> D[Connected decoder]
    D --> V[Learned feasibility and repair]
    V --> E[Actual-graph feedback]
    E --> G[Generated graph]
```

1. **Represent** each training graph with node embeddings and a conditioning
   vector. Their feature spaces can be different.
2. **Plan** graph size and optional node and edge inventories from the condition.
3. **Generate jointly** a stochastic set of node embeddings. The default
   notebook workflow perturbs a learned regression anchor and integrates a
   permutation-equivariant conditional vector field, learned by flow matching,
   for four Euler steps.
4. **Reconstruct context** from the set using an exact sum or a learned
   linear/nonlinear readout. Correct the proposed vectors when appropriate.
5. **Decode** predicted node labels, degrees and typed edges into a connected
   graph using a generic mixed-integer solver. The graph head is adapted during
   training to a mixture of real and flow-generated node embeddings.
6. **Evaluate and repair** actual graphs with independently recomputed
   descriptors or learned context feedback, plus a positive-support
   feasibility estimator. Structural violations identify where repairs
   should be attempted.

The same construction pipeline serves artificial and molecular graphs.
Dataset selection, sampling, visualization and notebook setup live under
`notebooks/src/nodefield_notebooks/`; the installed library retains only the
representation, generation, reconstruction, optimization and runtime callbacks.
Experimental learning separates field supervision from decoder supervision:
measured local feasibility informs the point field, while verified
counterfactual preferences refine the frozen field's graph head. Explicit
discovery assimilation can additionally train the field. Artificial training
also learns from graded perturbations alongside pristine graphs.
The independent oracle optimizer searches for better graphs without changing
model weights.

## Getting started

Python 3.12 is the tested research environment. From the repository root:

```bash
python -m pip install -r requirements/research.txt -e '.[dev,notebooks]'
python -m nodefield.smoke
```

The smoke test trains and generates small graphs without external datasets.
CUDA or Apple Metal is selected automatically in the notebooks when available.

Run the notebooks in order for each domain, using the same Python environment.

| Notebook | Purpose |
|---|---|
| [01 · Train molecular graphs](notebooks/01_train_mol.ipynb) | Train and save a model on ZINC molecules within a selected size range. |
| [02 · Generate molecular graphs](notebooks/02_generate_mol.ipynb) | Load the model and generate from an NSPPK condition. |
| [03 · Train artificial graphs](notebooks/03_train_artificial.ipynb) | Train on configurable cycles, paths and branches. |
| [04 · Generate artificial graphs](notebooks/04_generate_artificial.ipynb) | Load the model and request structural parameters. |
| [05 · Needle in the haystack](notebooks/05_needle_in_haystack.ipynb) | Search under a scalar oracle, starting from neighbors of a hidden test molecule. |

The two training notebooks expose an identical training workflow; their
data, condition, node representation, feasibility decomposition and settings
are parameters. The molecular workflow expects the ZINC CSV at
`.artifacts/datasets/zinc/zinc.csv` (see the [notebook guide](notebooks/README.md)).
Fitted runs are local to `.artifacts/runs/`. Both training notebooks default
to anchored flow with refreshed decoder adaptation and verified preferences, and both generation notebooks
select the latest saved anchored-flow run. Direct regression and pure flow
remain explicit comparison settings. On the Mac, the available research
checkpoints can be used immediately; a fresh training run takes precedence.
See [the flow study](docs/experiments/conditional_flow.md) for evidence and
limitations, particularly generalization to unseen artificial parameters.
The [graded augmentation study](docs/experiments/quality_scaling.md) shows
that adding 30K perturbations to the same 10K pristine graphs improves
held-out best-of-eight grammar error by 17%, with increased training compute.
Replacing pristine examples under a fixed total budget instead worsens error.

## Public API: a self-contained example

This miniature example constructs labeled paths and cycles, trains the same
general pipeline used in the notebooks, and then generates and optimizes graphs.
It needs no dataset download or saved weights.

```python
import networkx as nx
from abstractgraph.operators import neighborhood, cycle
from nodefield import (
    NodeField, GraphAdapter, NSPPKCondition, FeasibilityDecomposition,
    TrainingSettings, GenerationSettings,
)
from nodefield.training.prepare import (
    Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches,
)


def labeled(graph):
    nx.set_node_attributes(graph, "node", "label")
    nx.set_edge_attributes(graph, "edge", "label")
    return graph


# Real training examples and a separate validation partition.
training_graphs = [
    labeled(make_graph(n))
    for n in (4, 5, 6)
    for make_graph in (nx.path_graph, nx.cycle_graph)
]
validation_graphs = [labeled(nx.path_graph(7)), labeled(nx.cycle_graph(7))]
corpus = Corpus(
    train=lambda: iter(training_graphs),
    validation=lambda: iter(validation_graphs),
    heldout=lambda: iter(()),
    provenance={"train_count": len(training_graphs),
                "validation_count": len(validation_graphs)},
)

# Specify the condition and node representation independently.
study = GraphAdapter(
    condition_provider=NSPPKCondition(),
    node_labels=("node",),
    edge_labels=("edge",),
    node_representation="nsppk",
    node_scaling="standard",
    feedback="direct",
    feasibility_decompositions=[
        FeasibilityDecomposition("neighborhoods", neighborhood(radius=1)),
        FeasibilityDecomposition("cycles", cycle()),
    ],
)

config = ExperimentConfig(
    "toy", capacity=7, embedding_dim=4, width=16, layers=1, heads=2,
    batch_size=4, representation_examples=6, context_mode="sum",
    pair_distance_weight=.7, max_pair_distance=6,  # default structural supervision
    training=TrainingSettings(head_steps=20, node_steps=50),
    generation=GenerationSettings(use_feasibility=True, deduplicate=True),
)

# Construct and train the actual NodeField instance.
model, train_batches = prepare_experiment(study, corpus, config)
validation_batches = prepare_validation_batches(study, corpus, config)
model.fit(train_batches, validation_batches=validation_batches,
          feasibility_examples=corpus.train())
# Learn a stochastic refinement around the fitted joint point field.
model.fit_flow(train_batches, validation_batches=validation_batches,
               node_steps=30, flow_steps=4, anchor_noise=.5)
from nodefield import DecoderPreferenceSettings
model.fit_decoder(train_batches, validation_batches=validation_batches,
                  steps=20, generated_fraction=.5, max_examples=6,
                  sample_refresh_interval=5,
                  preference_settings=DecoderPreferenceSettings(
                      steps=10, max_examples=6, validation_examples=2))
model.save("model.pkl")

# Load and generate from a reference descriptor (not a reference graph).
model = NodeField.load("model.pkl")
condition = model.domain_adapter.conditions([labeled(nx.cycle_graph(5))])[0]
samples = model.generate_samples(
    condition, n_samples=3, max_attempts=48,
    use_feasibility=True, feasibility_repair_budget=24, deduplicate=True,
)
print("Returned graphs:", len(samples.candidates))

# Optimize a scalar oracle evaluated on actual graphs.
def oracle(graph):
    return float(len(nx.cycle_basis(graph)))


result = model.optimize(training_graphs[:2], oracle, budget=12, maximize=True)
best_graph = result.best_graph
print("Best cycle count:", result.best_score)
```

The small model is an API demonstration, not a generation-quality benchmark.
It may return fewer than the requested samples when support or uniqueness
limits the candidate pool. See the [API guide](docs/03_api.md) for a custom
conditioning vector and the notebooks for realistic training settings.

Feasibility is learned from positive structural examples. It is not a
hard-coded chemical validator or a graph grammar. RDKit validity and the
artificial structural parameters are measured independently to assess the
quality of returned graphs.

## Documentation

- [01 · Philosophy](docs/01_philosophy.md): the conceptual principles.
- [02 · Architecture](docs/02_architecture.md): every module's purpose, interfaces and algorithms.
- [03 · API](docs/03_api.md): configure, train, generate, evaluate and optimize.
- [04 · Experimental learning](docs/04_experimental_learning.md): imitation, feasibility supervision and verified discoveries.
- [05 · Optimization](docs/05_optimization.md): local and global search, oracle budgets and surrogates.

## Current research release

NodeField v5 is a clean implementation of the joint architecture. It uses
a new checkpoint format; old research models must not be loaded into it.
Train a new model in notebook 01 or 03. The earlier research implementation,
notebooks, protocols and measured results are preserved at the
[pre-clean-break research tag](https://github.com/fabriziocosta/NodeField/tree/pre-clean-break-20261226).

The benefit of interleaved feasibility learning over matched additional
imitation remains an open experimental question. Learned feasibility repair,
actual-graph conditioning fidelity and oracle-guided optimization can be
evaluated independently.

## Verify

```bash
python -m pytest -q
ruff check --select F821 src
python -m nodefield.smoke
```

All implementation is in `src/nodefield/`; GitHub Actions runs the same checks.
