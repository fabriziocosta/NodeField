# Architecture

NodeField generates a graph G conditioned on a vector q. The condition and the
node representation can be different feature spaces. In particular, the
conditioning vector may be an NSPPK descriptor, a few structural parameters,
or an arbitrary continuous embedding.

## Shared pipeline

```mermaid
flowchart LR
  Q[Requested q] --> I[Inventory]
  Q --> F[Joint node field]
  I --> F
  F --> R[Context reconstruction]
  Q --> R
  R --> H[Typed graph head]
  H --> D[Connected graph decoder]
  I --> D
  D --> C[Actual graph feedback]
  Q --> C
  C --> E[Optional learned refinement]
  E --> G[Generated graph]
```

1. **Request planner:** obtains the node and edge counts and optional inferred
   category inventory from q. The artificial adapter derives counts from the
   requested parameters; the molecular adapter uses fitted inventory models.
2. **Joint node field:** a conditional Transformer generates the unordered
   set of node embeddings. Hungarian matching aligns the generated and true
   sets during training, without assuming a node order.
3. **Context reconstruction:** a fixed or learned permutation-invariant reverse
   map predicts q from the node set. Its context discrepancy augments the node
   matching loss. At inference it can correct the jointly generated vectors.
4. **Typed graph head:** predicts labels, degrees and undirected pair
   probabilities from the proposed node representations and q.
5. **Connected decoder:** realizes a discrete graph by maximizing learned
   typed-edge scores subject to requested sizes and connectivity. Both domains
   use one sparse MILP solver, with additional chemical feasibility constraints
   supplied only by the molecular adapter.
6. **Feedback and refinement:** re-embed the actual graph and score its context
   agreement. Select from a fixed candidate budget and optionally apply a
   distilled graph denoiser, accepting an edit only when its score improves.

## Training objective

The generator learns local node fidelity and global conditioning consistency.
Given a permutation-matched target node set, the objective combines
graph-balanced node embedding MSE, an optional graph-head realization loss,
and an optional differentiable reverse-context loss.

The reverse map may be a known sum, a learned affine sum/count map, or a
nonlinear permutation-invariant network. The exact sum is a special case,
not a prerequisite for conditional generation.

A teacher that performs costly graph-space search can train a fast denoiser
on generated mistakes. The inference refiner works on the actual graph, not
the hidden target.

## Code boundaries

| Component | Source module |
|---|---|
| Public orchestration and typed contracts | `pipeline.py` |
| Joint node generation and exact matching | `joint_set.py`, `joint_generation.py`, `node_matching.py` |
| Reverse context map and correction | `context_reconstruction.py`, `node_set_condition.py`, `condition_projection.py` |
| Typed graph head and shared solver | `typed_graph_head.py`, `connected_milp.py`, `typed_reconstruction.py` |
| Feedback and denoising | `condition_feedback.py`, `pipeline_feedback.py`, `graph_denoiser.py` |
| Domain input and feasibility | `domains/` |
| Experiment entry points and reporting | `experiments/` |

Every stage has explicit inputs and outputs. The generation pipeline does
not hand its mutable state to the domain adapters. All modules are installed
from `src/conditional_node_field_graph_generator/`.

## Reproducibility

Install the artifact-era public dependency revisions in
`requirements/research.txt`. The artifact-free smoke and CI verify generation
in both domains. A real-checkpoint regression against `f05538b` confirmed
bitwise-identical embeddings, edge probabilities and typed adjacencies on
eight artificial and eight molecular requests.

```bash
python -m conditional_node_field_graph_generator.experiments.refactor_replay --baseline f05538b --count 8
```

This optional regression uses local saved models; see its
[verification manifest](experiments/shared_pipeline_refactor/manifest.json).
The original stationary model remains available to support established
experiments; the autonomous campaign and recurrent-energy branch are retired.
Their source and reports remain in the pre-retirement
[Git revision](https://github.com/fabriziocosta/NodeField/tree/ca8f246).

See the [API](API.md) and [experiments](experiments/README.md).
