<p align="center">
  <img src="docs/assets/nodefield-logo.png" alt="NodeField" width="420" />
</p>

# NodeField

Conditional generation of structured graphs from a vector specifying the desired
graph. The same pipeline works with explicit structural parameters, molecular
NSPPK descriptors, or other fitted context representations.

NodeField predicts an unordered set of node embeddings jointly, reconstructs
the requested context from that set, decodes a connected typed graph, and can
refine the result using feedback from its actual graph representation.
Optional feasibility-aware decoding repairs rejected structures using local
violation information before resampling, without retraining.

## Install

Python 3.12 is the tested research environment.

```bash
python -m pip install -r requirements/research.txt '.[dev,training,synthetic]'
python -m nodefield.study.smoke
```

For local development, install the package in editable mode (`pip install -e .`).
All Python implementation lives in `src/nodefield`.
The smoke check trains and generates artificial and molecular graphs without
any datasets or saved weights.

## Use

```python
from nodefield import NodeField, ExperimentalLearningSettings

# Construct the pipeline with a fitted representation, request planner,
# joint node generator, graph head and decoder. See the API guide.
# Learn from imitation.
model.fit(train_batches)
graphs = model.generate(conditions)

# Optional: repair rejected decoded graphs using a fitted feasibility estimator.
samples = model.generate_samples(
    condition, n_samples=12, max_attempts=120,
    use_feasibility=True, feasibility_repair_budget=24,
)

# Optional: learn from experiments on new conditioning hypotheses.
# independent_error(q, candidates) scores actual graphs (smaller is better).
report = model.learn_from_experiments(
    exploration_conditions, train_batches, verifier=independent_error,
    settings=ExperimentalLearningSettings(teacher_objective="verifier"),
)

# Optimize an arbitrary external scalar score on actual graphs.
result = model.optimize(seeds, oracle, budget=384, maximize=True)
best_graph = result.best_graph
```

## Documentation

The [documentation index](docs/README.md) sets out the recommended reading order.

- [01 · Philosophy: From Intention to Structure](docs/01_philosophy.md): the conceptual principles of conditional construction, collective organization, structural expertise, feedback and learning.
- [02 · Architecture](docs/02_architecture.md): the shared algorithm, modular stages and feedback.
- [03 · API](docs/03_api.md): settings, training, generation, and oracle optimization.
- [04 · Learning from experimentation](docs/04_experimental_learning.md): interleave imitation and independent hypothesis testing; distil verified outcomes.
- [05 · Oracle optimization](docs/05_optimization.md): search algorithm, surrogate learning, and budgets.
- [Feasibility-guided experimentation](docs/experiments/molecular/feasibility_experimentation/README.md): measured global and node-local search, interpolation/displacement and student-learning controls.
- [Experiments](docs/experiments/README.md): notebook reading order, data, and measured results.

Start with the [five maintained notebooks](notebooks/README.md): train and
generate molecular graphs, train and generate artificial graphs, and
[needle-in-the-haystack optimization](notebooks/05_needle_in_haystack.ipynb).

The two [molecular training](notebooks/01_train_mol.ipynb) and
[artificial training](notebooks/03_train_artificial.ipynb) workflows use the same
`GraphStudy` and identical preparation, fit and save cells. Data, conditioning
provider, node representation, context reconstruction, inventory and
feasibility decomposition are explicit parameters. Streaming is a data setting
in molecular training. In artificial training, `NUM_CYCLES = range(1, 4)` varies
the number of fused rings independently of their size; the requested vector
is `[cycle_size, path_length, branching_factor, branch_length, num_cycles]`.
Older four-coordinate checkpoints remain single-cycle models.
Historical studies and rendered outputs are in the [notebook archive](notebooks/archive/README.md).
The preferred artificial training notebook uses the structural AbstractGraph
node representation (47% lower matched grammar error than NSPPK).
Both generation notebooks enable [node-local feasibility repair](docs/02_architecture.md#feasibility-aware-decoding).
The main training notebooks also enable optional interleaved feasibility
learning; its improvement over matched additional imitation remains inconclusive.

## Verify

```bash
pytest -q
ruff check --select F821 src
```

The same tests run on GitHub Actions. Local datasets and trained weights are kept
in `.artifacts/`; measured tables and reports live under `docs/experiments/`.

NodeField uses a joint set field because graphs have no intrinsic node order.
The sequential and stationary-score graph generators, recurrent-energy model
and autonomous campaign are retired. Their source and experimental notebooks
remain at [the archived revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c). Generation of intrinsically
ordered sequences is a future, separate research question.
