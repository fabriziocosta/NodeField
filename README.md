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
python -m nodefield.experiments.shared.shared_pipeline_smoke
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

- [Philosophy: From Intention to Structure](docs/PHILOSOPHY.md): the conceptual principles of conditional construction, collective organization, structural expertise, feedback and learning.
- [Architecture](docs/ARCHITECTURE.md): the shared algorithm, modular stages and feedback.
- [API](docs/API.md): settings, training, generation, and oracle optimization.
- [Learning from experimentation](docs/EXPERIMENTAL_LEARNING.md): interleave imitation and independent hypothesis testing; distil verified outcomes.
- [Oracle optimization](docs/OPTIMIZATION.md): search algorithm, surrogate learning, and budgets.
- [Feasibility-guided experimentation](docs/experiments/molecular/feasibility_experimentation/README.md): measured global and node-local search, interpolation/displacement and student-learning controls.
- [Experiments](docs/experiments/README.md): notebook reading order, data, and measured results.

Start with [Notebook 01](notebooks/01_shared_pipeline.ipynb) for the
unified API and rendered artificial/molecular graphs. [Notebook 02](notebooks/02_artificial_conditioning.ipynb)
and [Notebook 03](notebooks/03_molecular_conditioning.ipynb)
give the detailed general-conditioning experiments. [Notebook 08](notebooks/08_abstract_structure_conditioning.ipynb) shows interchangeable AbstractGraph node transformers, learned opaque conditioning, and matched structural-prior results.

For new training, use [molecular 02](notebooks/molecular/02_train_zinc.ipynb) or
[artificial 01](notebooks/artificial/01_train.ipynb). They use the same
`GraphStudy` and identical preparation, fit and save cells. The data,
conditioning provider, node representation, context reconstruction, inventory
and feasibility decomposition are explicit parameters. Streaming is a data
setting in molecular 02. Generation follows the matched
[artificial 02](notebooks/artificial/02_generate.ipynb) and
[molecular 04](notebooks/molecular/04_generate.ipynb) notebooks. In artificial 01, `NUM_CYCLES = range(1, 4)` varies the number of fused rings independently of their size; the requested vector is `[cycle_size, path_length, branching_factor, branch_length, num_cycles]`. Older four-coordinate checkpoints remain single-cycle models.
The preferred artificial training notebook uses the structural AbstractGraph
node representation (47% lower matched grammar error than NSPPK).
Both generation notebooks enable [node-local feasibility repair](docs/ARCHITECTURE.md#feasibility-aware-decoding).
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
