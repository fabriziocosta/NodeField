# Controlled artificial graph generation: exact parameter-class evaluation

## Research question

Learn to generate graphs that belong to a requested compositional parameter class, not just connected graphs of the right size. The original artificial graph notebook defines a cycle, a path and a branching star. Each motif uses its own randomly sampled labels. The correct structure is evaluated independently from the learned model by the [exact grammar checker](ARTIFICIAL_GRAMMAR.md). The dedicated [visual notebook](../notebooks/experiments/artificial_grammar_generation.ipynb) reproduces the analysis and renders the measured graphs.

The conditional vector consists of cycle length, path length, number of rays and ray length; the number of cycles and iterations is fixed to one in these experiments. The model receives these four numerical parameters plus the normal hard node/edge counts, not a graph ID or a target adjacency. We remove constructor metadata, role annotations and deterministic node ordering from training inputs except the known training condition. No corresponding target graph is passed at generation time. Exact-class membership uses only the generated typed topology and the requested parameters.

**Two protocols:** simple follows the original notebook with one 3–8 vertex cycle, two path nodes, and three one-node rays; cycle length five is entirely held out. Grid varies cycle lengths 3–6, path lengths 1–2, rays 2–3 and ray lengths 1–2. Three parameter combinations are held out with training classes having the same node/edge counts. This tests steering rather than merely matching size.

The fitted NodeField model uses actual NodeNSPPK (radius 1, distance 2, connector 0, 1,024 hash dimensions) and training-only SVD to 32 dimensions. The whole-graph conditional sequential mixture proposes node vectors and the separately fitted noise-calibrated reconstruction head supplies pair and degree predictions. The native semantic heads supply node and edge labels. The topology of each initialized graph and the proposed embeddings are frozen across its refinement arms. Failed initializations remain failures; the explicitly projected alternative may initialize from predicted probabilities when the native ILP fails.

## Measured coverage

Only complete seed grids are included. Training sizes, budgets and sampled requests differ between studies; do not pool them as if they were matched experiments.

| Study | Seeds | Training/seed | Classes | Held out | Field epochs | Mixture steps | Head steps | Draws/class/seed | Budget | Source requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| directed | 41 | 320 | 6 | 1 | 30 | 1500 | 700 | 8 | 256 | 48 |

## Decoder and proposal interventions

- **Learned decoder:** original native predicted labels, learned degree/pair topology head, connected exact-count ILP.
- **Raw + embeddings:** the modular re-encoder minimizes re-encoded node-vector mismatch, allowing typed edge edits but keeping predicted node labels.
- **Raw + grammar:** same initial graph and target embeddings; additionally penalize the exact structural discrepancy.
- **Count projection:** Hungarian allocation of the requested counts of cycle, path and star labels to slots, using learned label probabilities. Edge categories in this single-unit family are determined by the endpoint motif categories, not predicted separately. This does not specify which pairs should connect.
- **Projection + embeddings / grammar:** search from the same count-projected graph with the same targets, feature-only or condition-aware respectively. For grammar steering the objective is node MSE plus the structural discrepancy divided by the vertex count (weight one), with zero grammar error corresponding to exact membership.
- **Directed search:** use the requested motif-to-motif degree-profile invariants and the exact checker to cheaply prioritize a broader candidate-edit pool. The final objective and expensive NSPPK evaluation budget remain the same. Some generic proposals remain for exploration.
- **Component scaffold:** build a connected edge-count-constrained subgraph in each predicted motif using learned pair probabilities, then link consecutive groups using their highest-probability cross edge. This fixes inventories and interfaces at the coarse level, but does not impose the exact internal motif topology. Refine this with embeddings, grammar, or directed search.
- **Rule-only repair** (when reported): structural search replayed on the identical archived component initializer, never querying the embedding encoder or accessing a generated target vector. It stops at zero grammar error or the same candidate cap. No node-vector fidelity is measured for this diagnostic.
- **Motif-conditioned proposal:** a shared sequential mixture conditioned on the global condition and a motif indicator. Training subsets are drawn from whole-graph contextual node embeddings. Generation samples each motif's requested number of vectors and randomly permutes all active slots together before the same learned decoder/head. The model has no target adjacency; treating motifs independently given the condition may lose cross-motif dependence. This is a model-level change, distinct from postprocessing. Compare only matched seeds/settings across scaffold (whole) and motif (factorized) studies.

The complete grammar gives an independent *evaluation* metric even when we also choose to use it as an optimization objective. Explicit steering is not proof that the learned proposal distribution alone is correct.

## Exact class recovery and errors

### directed

| Method | Draws | Seen exact | Held-out exact | Overall exact | Correct motif counts | Mean error | Node MSE | Median seconds | Mean encodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Learned decoder | 48 | 10.0% | 0.0% | 8.3% | 10.4% | 29.25 | 0.0158 | 0.000 | 0.0 |
| Count projection | 48 | 12.5% | 0.0% | 10.4% | 100.0% | 31.54 | 0.0162 | 0.000 | 0.0 |
| Projection + embeddings | 48 | 0.0% | 0.0% | 0.0% | 100.0% | 46.71 | 0.0130 | 3.192 | 220.9 |
| Projection + grammar | 48 | 35.0% | 25.0% | 33.3% | 100.0% | 8.17 | 0.0163 | 3.040 | 198.5 |
| Projection + directed search | 48 | 87.5% | 100.0% | 89.6% | 100.0% | 0.96 | 0.0165 | 3.895 | 165.4 |

![directed exact-class rates](experiment_results/artificial_grammar/directed_success.png)

[Error breakdown](experiment_results/artificial_grammar/directed_errors.png) · [Per-class success](experiment_results/artificial_grammar/directed_parameter_classes.png) · [Generated graph gallery](experiment_results/artificial_grammar/directed_generated.png) · [Held-out graph gallery](experiment_results/artificial_grammar/directed_heldout.png)

[Cycle-length conditioning sweep](experiment_results/artificial_grammar/directed_cycle_sweep.png)

### Interpretation and limits

The checker distinguishes the exact parameter class from a graph that is merely connected or has the correct total size. Feature-only and grammar-aware search may disagree: generated node vectors need not lie on the set of realizable grammar embeddings. A change in grammar error is distinct from a change in embedding MSE. We score the latter by an optimal assignment of the unordered node-vector sets in the common scaled feature space (search itself restricts reassignment to interchangeable attributes). Raw and projected methods have different hard constraints; a count-projected/scaffold result is not unconstrained learned generation.

The fixed one-unit condition specifies a unique component-colored topology up to isomorphism; label sequences still vary, and this is not in itself a guarantee of diversity. The archived label-entropy table measures marginal label frequencies within motifs, not graph-level distribution match. The class-outcomes table distinguishes failure to satisfy any tested grammar class from generating a different valid parameter class. The same-size grid is important because exact size alone is uninformative between those classes.

Median seconds are per-request refinement time (component initializer time is reported separately; native decode timing is recorded in metadata); shared CPU load affects wall times. Counts of physical encodings exclude final metric evaluation. Rule-only repair has no measured MSE because it explicitly does not access the target embeddings, and is not a substitute for evaluating the learned generator. The exact checker is used as a rule-based oracle rather than an independent learned estimator.

## Actual graph renders

The galleries show fixed first draws of the first seed for each displayed requested class, including failures. Red nodes are cycle labels, blue nodes path labels, green nodes star labels. Orange titles denote a failed exact grammar test.

![Training graph examples](experiment_results/artificial_grammar/directed_training.png)

![Generated held-out graphs](experiment_results/artificial_grammar/directed_heldout.png)

## Reproduction and evidence

The notebook reads the archived data and runs the independent checker on every reported graph. Complete raw per-seed JSON files (compressed), summary and per-condition CSVs, class outcomes, marginal label entropy and validation records are in [the results directory](experiment_results/artificial_grammar/). To reproduce training and inference, install NodeField and actual NSPPK, then use the exact recorded configurations:

    python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol simple --output artifact/artificial_grammar/directed --seeds 41 --epochs 30 --proposal-steps 1500 --head-steps 700 --train-per-class 64 --draws 8 --budget 256 --proposal-kind whole --methods initial projected_initial projected_feature projected_grammar projected_directed

For the rendering helpers, call `write_figures(directory)` in the companion plotting module against per-study result directories. Rule-only repair can be rerun directly on the archived component initializer using `repair_grammar_graph`. The exact checker and benchmark helpers are covered by independent unit tests, including a 780-colored-graph exhaustive audit.
