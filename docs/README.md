# NodeField documentation

Read the numbered documents in order, or jump to the one relevant to your work.

| Document | Purpose |
|---|---|
| [01 · Philosophy](01_philosophy.md) | Why conditional graph construction, feedback and structural knowledge belong together. |
| [02 · Architecture](02_architecture.md) | The shared pipeline, its components and data flow. |
| [03 · API](03_api.md) | The public interfaces, configuration and usage. |
| [04 · Experimental learning](04_experimental_learning.md) | Learning by imitation and from independently evaluated experiments. |
| [05 · Optimization](05_optimization.md) | Finding better graphs under a scalar oracle and a finite evaluation budget. |

For executable usage, start with the [five maintained notebooks](../notebooks/README.md).
The default workflow is a joint regression anchor, conditional equivariant
flow, and sampled-node graph-head adaptation.
Current research: [error sources](experiments/error_sources.md),
[reconstruction supervision](experiments/reconstruction_supervision.md), and
[conditional flow matching](experiments/conditional_flow.md), and
[embedding dimension](experiments/embedding_dimension.md), and
[feasibility-aligned node representations](experiments/feasibility_representation.md), and
[long-range AbstractGraph anchors](experiments/abstract_graph_anchors.md).
- [Learning curve and model capacity](experiments/learning_curve.md): data size, optimization effort, and on-policy field supervision.
- [Unlabeled shortest-path unions](experiments/shortest_path_unions.md): additional global structural anchors.
For historical evidence, protocols and measured results, see [experiments](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/README.md).
Historical notebooks and their original outputs are in the [notebook archive](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/README.md).
