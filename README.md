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
    Q --> F[Joint node field]
    P --> F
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
3. **Generate jointly** an unordered set of node embeddings with a conditional
   Transformer.
4. **Reconstruct context** from the set using an exact sum or a learned
   linear/nonlinear readout. Correct the proposed vectors when appropriate.
5. **Decode** predicted node labels, degrees and typed edges into a connected
   graph using a generic mixed-integer solver.
6. **Evaluate and repair** actual graphs with independently recomputed
   descriptors or learned context feedback, plus a positive-support
   feasibility estimator. Structural violations identify where repairs
   should be attempted.

The same construction pipeline serves artificial and molecular graphs.
Its optional experimental-learning mechanism turns measured feasibility
information or verified discoveries into further training signals.
The independent oracle optimizer searches for better graphs without changing
model weights.

## Getting started

Python 3.12 is the tested research environment. From the repository root:

```bash
python -m pip install -r requirements/research.txt -e '.[dev,training,synthetic]'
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
Fitted runs are local to `.artifacts/runs/`.

## Public API

Use `GraphStudy` and the [training examples](docs/03_api.md) to prepare
a model and its batch factories. The same model lifecycle applies to both domains:

```python
from nodefield import NodeField

# After preparing a study and batch factories:
model.fit(train_batches, validation_batches=validation_batches,
          feasibility_examples=training_graphs)
model.save("model.pkl")

# Generate multiple distinct supported structures from a new condition.
model = NodeField.load("model.pkl")
samples = model.generate_samples(
    condition,
    n_samples=12,
    max_attempts=120,
    use_feasibility=True,
    feasibility_repair_budget=24,
    deduplicate=True,
)

# Optimize an arbitrary scalar oracle evaluated on actual graphs.
result = model.optimize([seed_graph], oracle, budget=384, maximize=True)
best_graph = result.best_graph
```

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
