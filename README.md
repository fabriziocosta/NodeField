<p align="center">
  <img src="docs/assets/nodefield-logo.png" alt="NodeField — graph nodes and edges integrated with flowing field contours" width="640" />
</p>

# Conditional Node Field for Graph Generation

NodeField is a conditional graph generation framework based on decompositional encoding and decoding, coupled with stationary node-field dynamics. Its central premise is to use an explicit graph kernel to derive node embeddings without end-to-end training while incorporating user-defined priors, thereby enabling the rapid injection of structured prior knowledge independently of the available data. The framework supports both classifier-free guidance (CFG) for target-conditioned sampling and separate post-hoc guidance through an auxiliary classifier or regressor.

The framework uses two distinct vectorization processes: one to derive node embeddings, and another to construct a graph-level context vector used as conditioning information. These representations need not coincide and may capture substantially different aspects of the graph. Conditioned on this graph-level context, which acts as an explicit latent representation, the model employs a conditional energy-based generator trained through denoising score matching under Gaussian corruption and sampled via Langevin-style dynamics. Unlike diffusion-based methods, this formulation does not rely on an explicit time variable or a reverse diffusion schedule. The explicit latent space further supports operations such as interpolation, which can be translated into meaningful graph interpolations.

Training is supplemented by auxiliary objectives, including node-degree prediction, node-label prediction, edge-label prediction, and edge-existence prediction. At sampling time, the model can either use CFG on the target-conditioning path or use a separately trained post-hoc guidance predictor, depending on the workflow. The resulting structural and semantic predictions are passed to a decoder that reconstructs the final graph through constrained combinatorial optimization, formulated as an integer programming problem that reconciles predicted degrees and edge probabilities in a globally coherent manner. When a feasibility estimator exposes violating edge sets, generation can also use that estimator as a bounded separation oracle that injects no-good cuts back into the adjacency solve before the usual post-hoc feasibility filtering stage. In the current oracle path, structural edge-set cuts remain the hard mechanism, while optional node-label and edge-label repairs are treated as soft follow-up proposals that are accepted only when they improve the full oracle state.

## Documentation

Experimental [proposal reconstruction](docs/PROPOSAL_RECONSTRUCTION.md) separates topology prediction from score-field training. See the [decoder comparison](docs/PROPOSAL_RECONSTRUCTION_EXPERIMENT.md) and [reproducible notebook](notebooks/experiments/04_proposal_reconstruction.ipynb).

[Modular graph-space re-encoding](docs/GRAPH_REENCODING.md) adds bounded discrete refinement, typed-edge and domain constraints, an explicit conditioning loss, and optional exact isomorphism encoder caching. The independent graph, molecular and NSPPK experiments are linked from the guide.

[Exact artificial graph grammar](docs/ARTIFICIAL_GRAMMAR.md) checks requested cycle–path–star parameter classes independently of the learned model. See the [conditional-generation visual notebook](notebooks/experiments/07_artificial_grammar_generation.ipynb) and [measured report](docs/ARTIFICIAL_GRAMMAR_EXPERIMENT.md).

[Real molecular NSPPK conditioning](notebooks/experiments/12_molecular_nsppk_conditioning.ipynb) tests generation given only a graph-level NSPPK vector, without the target molecule inventory or its node embeddings. [Additive conditioning and typed reconstruction](notebooks/experiments/13_molecular_additive_conditioning.ipynb) develop and compare larger-scale methods. [Arc interpolation](notebooks/experiments/14_molecular_arc_interpolation.ipynb) tests reconstruction fidelity, continuity and chemistry along the existing spherical interpolation path. [Learned joint node-set realizability](notebooks/experiments/15_molecular_joint_set_realizability.ipynb) compares permutation-matched parallel generation, structural training, actual graph feedback and extended training.

The [context reconstruction mode guide](docs/CONTEXT_RECONSTRUCTION.md) exposes one setting: sum, linear or nonlinear. The latest [general reverse-conditioning study](docs/experiment_results/condition_reverse_mapping/README.md) learns a differentiable, permutation-invariant map from the node set to an arbitrary requested condition. It recovers the molecular additive sum law as a special case, supports latent correction and actual graph re-embedding, and distills expensive reverse-guided graph search into a fast learned denoiser. See the executed [artificial graphs (19)](notebooks/experiments/19_general_reverse_conditioning_artificial.ipynb) and [real molecules (20)](notebooks/experiments/20_general_reverse_conditioning_molecular.ipynb) notebooks, including measured condition fidelity, actual graph galleries and uncertainty.

The main technical documentation lives under [`docs/`](docs/). The documents are split by responsibility so that the modeling details, orchestration layer, decoder logic, and API surface can each be read independently.

For the automatic experiment controller, start with
[`docs/AUTOMATIC_CAMPAIGN.md`](docs/AUTOMATIC_CAMPAIGN.md). It explains the
campaign loop, scientific `state.yaml`, candidate validation, CLI commands, and
artifact layout.

[`docs/1_CONDITIONAL_NODE_FIELD_GRAPH_GENERATOR_README.md`](docs/1_CONDITIONAL_NODE_FIELD_GRAPH_GENERATOR_README.md)

This document focuses on the graph-generator orchestration layer. It explains how raw graphs are vectorized, how supervision channels are assembled, how the node generator and decoder are coordinated, how graph-level sampling and interpolation work, and how feasibility filtering and graph-level guidance are exposed.

[`docs/2_CONDITIONAL_NODE_FIELD_README.md`](docs/2_CONDITIONAL_NODE_FIELD_README.md)

This is the main conceptual and modeling document. It explains the Conditional Node Field formulation itself, including the stationary energy-based interpretation, the conditioning pathway, the vector-versus-token conditioning interface used by cross-attention, and the architectural design choices.

[`docs/2B_CONDITIONAL_NODE_FIELD_TRAINING_README.md`](docs/2B_CONDITIONAL_NODE_FIELD_TRAINING_README.md)

This companion document covers the training-loss behavior of the node model. It explains the auxiliary losses, the full training objective, sampling updates, inference-time projection, and masking behavior.

[`docs/2C_CONDITIONAL_NODE_FIELD_OPTIMIZATION_README.md`](docs/2C_CONDITIONAL_NODE_FIELD_OPTIMIZATION_README.md)

This companion document covers optimization-facing practice. It explains the main hyperparameters, lambda interpretation, recorded metrics, and the semantics of the verbose epoch summaries.

[`docs/3_CONDITIONAL_NODE_FIELD_GRAPH_DECODER_README.md`](docs/3_CONDITIONAL_NODE_FIELD_GRAPH_DECODER_README.md)

This document covers the decoder and constraint-solving stage. It explains how node-level predictions are converted into final `networkx` graphs, how edge probabilities and predicted degrees are reconciled, how connectivity constraints are enforced, and how the ILP-based adjacency projection behaves.

[`docs/2D_TARGET_GUIDANCE_README.md`](docs/2D_TARGET_GUIDANCE_README.md)

This document is dedicated to target guidance. It explains the two supported approaches, classifier-free guidance (CFG) and separate post-hoc guidance through an auxiliary classifier or regressor, and makes the API split between them explicit.

[`docs/4_MAIN_CLASS_INTERFACES_README.md`](docs/4_MAIN_CLASS_INTERFACES_README.md)

This is the interface reference for the main public classes. It summarizes the constructor and workflow methods for the batch dataclasses, the node generator, the graph decoder, and the graph generator, and it explains what the main parameters mean together with the practical effect of increasing or decreasing them.

[`docs/PREFERENCES.md`](docs/PREFERENCES.md)

This is a local development conventions file. It covers documentation and notebook preferences rather than the model itself.

[`docs/extensions/molecular/README.md`](docs/extensions/molecular/README.md)

This document explains the chemistry ownership boundary after the migration to the abstractgraph ecosystem. NodeField now relies on `abstractgraph_graphicalizer.chem` for molecule conversion, loading, caching, and rendering.

[`docs/extensions/synthetic/README.md`](docs/extensions/synthetic/README.md)

This extension document covers the synthetic-graph support layer. It points to the artificial graph primitives, synthetic dataset builders, and graph-composition helpers used mainly in demos and tests.

[`docs/extensions/demo/README.md`](docs/extensions/demo/README.md)

This extension document covers the demo-oriented helper layer. It points to the reusable notebook pipeline helpers, visualization utilities, and checkpoint helpers used in the maintained example notebooks. Saved-generator serialization now lives in the core [`src/conditional_node_field_graph_generator/persistence.py`](src/conditional_node_field_graph_generator/persistence.py) module.

The repository includes:
- A trainable conditional node generator.
- A graph-level generator that handles encoding, supervision construction, and decoding.
- Notebook workflows for experiments and analysis.
- Unit tests for core utility and generation behavior.

## Project Layout

```text
NodeField/
├── src/conditional_node_field_graph_generator/
│   ├── conditional_node_field_generator.py
│   ├── conditional_node_field_graph_decoder.py
│   ├── conditional_node_field_graph_generator.py
│   ├── feasibility_utils.py
│   ├── graph_generator_state.py
│   ├── interpolation_utils.py
│   ├── oracle_utils.py
│   ├── persistence.py
│   ├── extensions/
│   ├── metrics_collection.py
│   ├── metrics_visualization.py
│   └── training_policy.py
├── docs/
│   ├── 1_CONDITIONAL_NODE_FIELD_GRAPH_GENERATOR_README.md
│   ├── 2_CONDITIONAL_NODE_FIELD_README.md
│   ├── 2B_CONDITIONAL_NODE_FIELD_TRAINING_README.md
│   ├── 2C_CONDITIONAL_NODE_FIELD_OPTIMIZATION_README.md
│   ├── 3_CONDITIONAL_NODE_FIELD_GRAPH_DECODER_README.md
│   ├── 2D_TARGET_GUIDANCE_README.md
│   ├── 4_MAIN_CLASS_INTERFACES_README.md
│   ├── extensions/
│   │   ├── demo/
│   │   │   └── README.md
│   │   └── synthetic/
│   │       └── README.md
│   └── PREFERENCES.md
├── notebooks/
│   ├── README.md                 # Task chooser and prerequisites
│   ├── 00_setup.ipynb
│   ├── synthetic/
│   ├── molecular/
│   ├── campaigns/
│   ├── experiments/
│   └── validation/
├── tests/
├── .artifacts/
└── README.md
```

Key paths:

- `src/conditional_node_field_graph_generator/`
  Core package with the Conditional Node Field model, graph-generator orchestration, decoder support, metrics helpers, and training utilities.

- `src/conditional_node_field_graph_generator/conditional_node_field_generator.py`
  Node-level generator implementation, batch dataclasses, sampling logic, and support for CFG and separate post-hoc guidance.

- `src/conditional_node_field_graph_generator/conditional_node_field_graph_generator.py`
  High-level graph generator and orchestration layer. It coordinates vectorizers, supervision planning, node-model training and inference, feasibility retries, and decoder calls.

- `src/conditional_node_field_graph_generator/conditional_node_field_graph_decoder.py`
  Decoder implementation responsible for structural reconstruction, adjacency ILP solves, node and edge label attachment, and edge-supervision helpers.

- `src/conditional_node_field_graph_generator/structural_decoder.py`
  Active-node adjacency MILP, horizon separation, incumbent validation, and
  structured solve reporting.

- `src/conditional_node_field_graph_generator/direct_graph_decoder.py`
  Direct probability-based edge selection used when ILP decoding is disabled.

- `src/conditional_node_field_graph_generator/decoder_assembly.py`
  Node/edge label validation and final `networkx` graph assembly.

- `src/conditional_node_field_graph_generator/interpolation_utils.py`
  Shared interpolation helpers used by graph-conditioning sampling and notebook-facing interpolation workflows.

- `src/conditional_node_field_graph_generator/oracle_utils.py`
  Shared oracle helper types and functions for oracle-guided decode traces, violation-set normalization, and temporary edge-memory penalties.

- `src/conditional_node_field_graph_generator/graph_generator_state.py`
  Dataclasses for grouped graph-generator configuration and mutable streaming-fit state.

- `src/conditional_node_field_graph_generator/feasibility_utils.py`
  Small formatting helpers used by the feasibility retry loop and logging path.

- `src/conditional_node_field_graph_generator/persistence.py`
  Save/load helpers for full fitted graph generators, including schema validation and saved-generator name resolution.

- `src/conditional_node_field_graph_generator/extensions/`
  Optional extension layers for demo workflows and synthetic/artificial graph utilities.

- `docs/`
  Technical documentation for the model, public interfaces, graph generator, decoder, extension layers, and local development conventions.

- `notebooks/`
  Demo and experiment notebooks. Reusable notebook support logic lives in `extensions/demo`, while chemistry loaders and drawing come from `abstractgraph_graphicalizer.chem`.

- `tests/`
  Pytest suite for generator behavior and supporting modules.

- `.artifacts/`
  Local checkpoints and generated artifacts. This directory is ignored by git.

## Installation

1. Create a Python environment (Python 3.10+ recommended).
2. Install the package:

```bash
pip install .
```

For editable local development:

```bash
pip install -e ".[dev]"
```

Optional extras:
- `pip install -e ".[ecosystem]"` to install the AbstractGraph ecosystem packages used by demo and chemistry workflows.
- `pip install -e ".[chem]"` to enable chemistry support through `abstractgraph-graphicalizer[chem]`.
- `pip install -e ".[full]"` to install both the ecosystem and chemistry extras.

Python 3.13 note:
- `abstractgraph-graphicalizer[chem]` depends on RDKit where wheels are available.
- on Python 3.13, `nodefield[chem]` and `nodefield[full]` currently install the graphicalizer package without forcing an RDKit wheel, because the standard pip RDKit path is not consistently available there.
- if your environment already provides RDKit, chemistry notebooks will still work on Python 3.13.

Additional external packages used by some notebook/demo workflows are still not bundled here:
- `NSPPK`

Notebook and demo helpers now expect `nsppk` to be installed in the active environment. NodeField no longer probes for sibling NSPPK checkouts or ships a top-level notebook bootstrap shim.

This repo no longer ships local import shims for `abstractgraph`, `abstractgraph-ml`, or
`abstractgraph-graphicalizer`. Install those packages normally instead of relying on sibling
source checkouts.

## Maintained interface

Use [the unified NodeField pipeline](docs/ARCHITECTURE.md) for new research and development.
NodeField uses a single installable source tree, shared conditional node generation,
context reconstruction, typed decoding, and actual-graph refinement.

```bash
python -m pip install -r requirements/research.txt '.[dev,training,synthetic]'
python -m conditional_node_field_graph_generator.experiments.shared_pipeline_smoke
```

The example below describes the older score-field API retained for historical
notebooks. New experiments use `NodeField.fit()` and `NodeField.generate()`.

## Score-field experiment compatibility

```python
from conditional_node_field_graph_generator import (
    ConditionalNodeFieldGenerator,
    ConditionalNodeFieldGraphDecoder,
    ConditionalNodeFieldGraphGenerator,
)
```

`ConditionalNodeFieldGraphDecoder` is the standalone decoder implementation in
[`src/conditional_node_field_graph_generator/conditional_node_field_graph_decoder.py`](src/conditional_node_field_graph_generator/conditional_node_field_graph_decoder.py)
and is re-exported from the package root for normal use.

Typical high-level workflow:
1. Prepare graphs (`networkx.Graph`) with node/edge labels as needed.
2. Build vectorizers for graph-level and node-level embeddings.
3. Instantiate `ConditionalNodeFieldGenerator`.
4. Wrap it in `ConditionalNodeFieldGraphGenerator` (optionally with a decoder).
5. Train with `.fit(...)`.
6. Generate with `.sample(...)` or `.sample_conditioned_on_random(...)`.

If training is interrupted, you can resume the training state by passing `ckpt_path=...` to `.fit(...)`, provided you point to a compatible Lightning checkpoint written under the configured checkpoint root. Incompatible checkpoints now fail explicitly instead of silently restarting from scratch.

By default, `.sample(...)` reuses cached graph-level conditioning rows from the training set. It can also be configured to stochastically interpolate between pairs of cached training embeddings in graph-conditioning space, with the same interpolation coefficient applied to graph embeddings, node counts, and edge counts.

New `ConditionalNodeFieldGraphGenerator` instances compress raw node and graph
vectorizer outputs with orchestrator-level `TruncatedSVD` by default before the
neural node-field model sees them. This keeps sparse histogram features compact
without adding an inverse reconstruction path; set `use_embedding_svd=False` to
preserve raw vectorizer dimensions.

For faster diagnostic generation, `.sample(...)` and `.decode(...)` accept
`use_ilp_decoder=False`, which bypasses the ILP adjacency optimizer and selects
edges directly from neural edge probabilities before applying the usual edge
label decode. This is faster but can return infeasible structures.

When feasibility filtering is enabled, generation now emits a final aggregate
summary covering how many requested outputs were returned as feasible graphs,
how many fell back to unfiltered decode, and how many were ultimately
rejected. The fallback behavior is controlled separately from
`feasibility_failure_mode` through `feasibility_rejection_mode`, which accepts
`"fallback_unfiltered"` or `"strict"`.

Full-generator persistence lives in `conditional_node_field_graph_generator.persistence`. `load_graph_generator(...)` accepts either the persisted filename or the original unsanitized `model_name` used during saving, so names containing characters such as `.` still resolve correctly after filename sanitization.

When guidance targets are available, sampling can also use classifier-free conditioning through
`desired_target` and `guidance_scale`. The detailed mechanics are documented in
[`docs/2D_TARGET_GUIDANCE_README.md`](docs/2D_TARGET_GUIDANCE_README.md).

At the node-field level, `ConditionalNodeFieldGenerator.predict*()` now returns
both the legacy hard decode channels and richer full-shape distribution tensors
for node labels, edge existence, and edge labels. The interface details are
documented in [`docs/4_MAIN_CLASS_INTERFACES_README.md`](docs/4_MAIN_CLASS_INTERFACES_README.md).

Notebook examples are organized by purpose rather than by a generic `demo_`
prefix. See the complete [notebook guide](docs/NOTEBOOKS.md) for the full
catalog, recommended starting points, and the distinction between training,
sampling, analysis, optimization, and validation notebooks.

For an optional LeT-inspired auxiliary objective on fixed node embedding
directions, set `lambda_embedding_mixture_importance` on the node generator.
The default is zero (the baseline is unchanged). See the
[paired synthetic experiment](notebooks/experiments/02_embedding_mixture.ipynb)
and [loss documentation](docs/2B_CONDITIONAL_NODE_FIELD_TRAINING_README.md#11-optional-directional-embedding-mixture).

Alternatively, the experimental **conditional mixture proposal** learns to
generate node embeddings sequentially from a global condition and previously
proposed nodes. Use `fit_mixture_proposals` and `decode_with_mixture_proposals`
on a fitted graph generator; optional score-field refinement is separate.
See [usage and design](docs/CONDITIONAL_MIXTURE_PROPOSALS.md) and the
[conditional set experiment](notebooks/experiments/03_conditional_mixture_proposals.ipynb).

## Running Tests

```bash
pytest -q
```

Targeted run example:

```bash
pytest tests/test_graph_generator.py -q
```

## Data and Artifacts

Large datasets and training artifacts are intentionally excluded from version control.

Ignored locations include:
- `.artifacts/`
- `notebooks/datasets/`

Keep experimental outputs in ignored paths to avoid inflating repository history.

## Notes for Notebook Development

Notebook execution flow is kept lean by design:
- Prefer assigning variables and calling functions from `.py` modules.
- Place reusable notebook logic in extension modules, especially `src/conditional_node_field_graph_generator/extensions/demo/`.
- Use `conditional_node_field_graph_generator.runtime_paths` for repo, dataset, checkpoint, and artifact resolution instead of re-implementing `Path.cwd()/parents` probes.
- Import notebook bootstrap helpers from `conditional_node_field_graph_generator.notebooks`, not from notebook-local `sys.path` setup.
- Clear transient notebook outputs before committing ordinary development notebooks; retain executed outputs in measured experiment notebooks intended for visual review.
