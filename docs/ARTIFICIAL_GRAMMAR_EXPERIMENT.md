# Controlled artificial graph generation: exact parameter-class evaluation

## Research question

Learn to generate graphs that belong to a requested compositional parameter class, not just connected graphs of the right size. The original artificial graph notebook defines a cycle, a path and a branching star. Each motif uses its own randomly sampled labels. The correct structure is evaluated independently from the learned model by the [exact grammar checker](ARTIFICIAL_GRAMMAR.md). The dedicated [visual notebook](../notebooks/experiments/07_artificial_grammar_generation.ipynb) reproduces the analysis and renders the measured graphs.

The conditional vector consists of cycle length, path length, number of rays and ray length; the number of cycles and iterations is fixed to one in these experiments. The model receives these four numerical parameters plus the normal hard node/edge counts, not a graph ID or a target adjacency. We remove constructor metadata, role annotations and deterministic node ordering from training inputs except the known training condition. No corresponding target graph is passed at generation time. Exact-class membership uses only the generated typed topology and the requested parameters.

**Two protocols:** simple follows the original notebook with one 3–8 vertex cycle, two path nodes, and three one-node rays; cycle length five is entirely held out. Grid varies cycle lengths 3–6, path lengths 1–2, rays 2–3 and ray lengths 1–2. Three parameter combinations are held out with training classes having the same node/edge counts. This tests steering rather than merely matching size.

The fitted NodeField model uses actual NodeNSPPK (radius 1, distance 2, connector 0, 1,024 hash dimensions) and training-only SVD to 32 dimensions. The whole-graph conditional sequential mixture proposes node vectors and the separately fitted noise-calibrated reconstruction head supplies pair and degree predictions. The native semantic heads supply node and edge labels. The topology of each initialized graph and the proposed embeddings are frozen across its refinement arms. Failed initializations remain failures; the explicitly projected alternative may initialize from predicted probabilities when the native ILP fails.

## Result at a glance

| Study | Native learned exact class | Structural intervention | Exact class | Held-out exact |
| --- | --- | --- | --- | --- |
| directed | 6/96 (6.2%) | Projection + directed search | 89/96 (92.7%) | 16/16 |
| grid-directed | 4/96 (4.2%) | Directed + ray balancing | 82/96 (85.4%) | 6/9 |
| motif | 34/48 (70.8%) | Adaptive exact-check gate | 47/48 (97.9%) | 8/8 |
| scaffold | 4/48 (8.3%) | Adaptive exact-check gate | 45/48 (93.8%) | 8/8 |
| simple | 34/96 (35.4%) | Projection + grammar | 60/96 (62.5%) | 12/16 |

## Measured coverage

Only complete seed grids are included. Training sizes, budgets and sampled requests differ between studies; do not pool them as if they were matched experiments.

| Study | Seeds | Training/seed | Classes | Held out | Field epochs | Mixture steps | Head steps | Draws/class/seed | Budget | Source requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| directed | 41, 73 | 320 | 6 | 1 | 30 | 1500 | 700 | 8 | 256 | 96 |
| grid-directed | 101 | 464 | 32 | 3 | 16 | 800 | 400 | 3 | 128 | 96 |
| motif | 41 | 320 | 6 | 1 | 30 | 1500 | 700 | 8 | 192 | 48 |
| scaffold | 41 | 320 | 6 | 1 | 30 | 1500 | 700 | 8 | 192 | 48 |
| simple | 41 | 480 | 6 | 1 | 35 | 1800 | 900 | 16 | 256 | 96 |

## Decoder and proposal interventions

- **Learned decoder:** original native predicted labels, learned degree/pair topology head, connected exact-count ILP.
- **Raw + embeddings:** the modular re-encoder minimizes re-encoded node-vector mismatch, allowing typed edge edits but keeping predicted node labels.
- **Raw + grammar:** same initial graph and target embeddings; additionally penalize the exact structural discrepancy.
- **Count projection:** Hungarian allocation of the requested counts of cycle, path and star labels to slots, using learned label probabilities. Edge categories in this single-unit family are determined by the endpoint motif categories, not predicted separately. This does not specify which pairs should connect.
- **Projection + embeddings / grammar:** search from the same count-projected graph with the same targets, feature-only or condition-aware respectively. For grammar steering the objective is node MSE plus the structural discrepancy divided by the vertex count (weight one), with zero grammar error corresponding to exact membership.
- **Directed search:** use the requested motif-to-motif degree-profile invariants and the exact checker to cheaply prioritize a broader candidate-edit pool. The final objective and expensive NSPPK evaluation budget remain the same. Some generic proposals remain for exploration.
- **Component scaffold:** build a connected edge-count-constrained subgraph in each predicted motif using learned pair probabilities, then link consecutive groups using their highest-probability cross edge. This fixes inventories and interfaces at the coarse level, but does not impose the exact internal motif topology. Refine this with embeddings, grammar, or directed search.
- **Ray balancing** (grid diagnostic): exact-profile wrong-topology cases can have linear branches of unequal lengths. A targeted terminal-vertex relocation transfers leaves from overlong rays to shorter rays, preserving labels, typed edge inventory, connectivity and count. Retain the repair only if the independent checker decreases. This is an explicit structural-only postprocessor, with no additional NSPPK calls; the post-edit embedding MSE is not measured. We replay it after both the directed embedding/grammar search and the rule-only repair.
- **Adaptive exact-check gate:** choose an exact native/projected/scaffold initializer immediately; otherwise choose the available lower-error initializer before calling its directed refinement. This is a replay of a deterministic pre-refinement policy on the measured paired outcomes, not selection by the final outcomes. Reported time is the selected search plus scaffold construction (shared native decode and tiny gate evaluation excluded).
- **Rule-only repair** (when reported): structural search replayed on the identical archived component initializer, never querying the embedding encoder or accessing a generated target vector. It stops at zero grammar error or the same candidate cap. No node-vector fidelity is measured for this diagnostic.
- **Motif-conditioned proposal:** a shared sequential mixture conditioned on the global condition and a motif indicator. Training subsets are drawn from whole-graph contextual node embeddings. Generation samples each motif's requested number of vectors and randomly permutes all active slots together before the same learned decoder/head. The model has no target adjacency; treating motifs independently given the condition may lose cross-motif dependence. This is a model-level change, distinct from postprocessing. Compare only matched seeds/settings across scaffold (whole) and motif (factorized) studies.

The complete grammar gives an independent *evaluation* metric even when we also choose to use it as an optimization objective. Explicit steering is not proof that the learned proposal distribution alone is correct.

## Exact class recovery and errors

### directed

| Method | Draws | Seen exact | Held-out exact | Overall exact | Correct motif counts | Mean error | Node MSE | Median seconds | Mean encodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Learned decoder | 96 | 6.2% | 6.2% | 6.2% | 8.3% | 29.08 | 0.0160 | 0.000 | 0.0 |
| Count projection | 96 | 8.8% | 6.2% | 8.3% | 100.0% | 29.55 | 0.0163 | 0.000 | 0.0 |
| Projection + embeddings | 96 | 0.0% | 0.0% | 0.0% | 100.0% | 45.03 | 0.0132 | 4.132 | 223.2 |
| Projection + grammar | 96 | 40.0% | 37.5% | 39.6% | 100.0% | 8.02 | 0.0163 | 3.955 | 197.6 |
| Projection + directed search | 96 | 91.2% | 100.0% | 92.7% | 100.0% | 0.71 | 0.0167 | 5.300 | 165.9 |

![directed exact-class rates](experiment_results/artificial_grammar/directed_success.png)

[Error breakdown](experiment_results/artificial_grammar/directed_errors.png) · [Per-class success](experiment_results/artificial_grammar/directed_parameter_classes.png) · [Generated graph gallery](experiment_results/artificial_grammar/directed_generated.png) · [Held-out graph gallery](experiment_results/artificial_grammar/directed_heldout.png)

[Cycle-length conditioning sweep](experiment_results/artificial_grammar/directed_cycle_sweep.png)

### grid-directed

| Method | Draws | Seen exact | Held-out exact | Overall exact | Correct motif counts | Mean error | Node MSE | Median seconds | Mean encodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Learned decoder | 96 | 4.6% | 0.0% | 4.2% | 8.3% | 30.43 | 0.0146 | 0.000 | 0.0 |
| Count projection | 96 | 8.0% | 0.0% | 7.3% | 100.0% | 30.89 | 0.0148 | 0.000 | 0.0 |
| Component scaffold | 96 | 9.2% | 0.0% | 8.3% | 100.0% | 14.69 | 0.0168 | 0.001 | 0.0 |
| Scaffold + grammar | 96 | 18.4% | 22.2% | 18.8% | 100.0% | 8.36 | 0.0154 | 1.160 | 101.6 |
| Scaffold + directed search | 96 | 75.9% | 55.6% | 74.0% | 100.0% | 1.20 | 0.0154 | 1.521 | 81.3 |
| Scaffold + rule-only repair | 96 | 81.6% | 77.8% | 81.2% | 100.0% | 1.06 | — | 1.038 | 0.0 |
| Adaptive exact-check gate | 96 | 77.0% | 55.6% | 75.0% | 100.0% | 1.19 | 0.0155 | 1.383 | 71.3 |
| Directed + ray balancing | 96 | 87.4% | 66.7% | 85.4% | 100.0% | 1.08 | — | 1.547 | 81.3 |
| Rule-only + ray balancing | 96 | 88.5% | 77.8% | 87.5% | 100.0% | 1.00 | — | 1.038 | 0.0 |

![grid-directed exact-class rates](experiment_results/artificial_grammar/grid-directed_success.png)

[Error breakdown](experiment_results/artificial_grammar/grid-directed_errors.png) · [Per-class success](experiment_results/artificial_grammar/grid-directed_parameter_classes.png) · [Generated graph gallery](experiment_results/artificial_grammar/grid-directed_generated.png) · [Held-out graph gallery](experiment_results/artificial_grammar/grid-directed_heldout.png)

### motif

| Method | Draws | Seen exact | Held-out exact | Overall exact | Correct motif counts | Mean error | Node MSE | Median seconds | Mean encodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Learned decoder | 48 | 70.0% | 75.0% | 70.8% | 95.8% | 6.46 | 0.0165 | 0.000 | 0.0 |
| Count projection | 48 | 82.5% | 100.0% | 85.4% | 100.0% | 5.58 | 0.0167 | 0.000 | 0.0 |
| Projection + grammar | 48 | 85.0% | 100.0% | 87.5% | 100.0% | 2.35 | 0.0153 | 2.495 | 142.0 |
| Projection + directed search | 48 | 92.5% | 100.0% | 93.8% | 100.0% | 0.79 | 0.0145 | 3.499 | 121.1 |
| Component scaffold | 48 | 20.0% | 0.0% | 16.7% | 100.0% | 13.21 | 0.0175 | 0.001 | 0.0 |
| Scaffold + embeddings | 48 | 0.0% | 0.0% | 0.0% | 100.0% | 39.04 | 0.0128 | 2.414 | 163.5 |
| Scaffold + grammar | 48 | 35.0% | 25.0% | 33.3% | 100.0% | 6.85 | 0.0151 | 2.529 | 148.3 |
| Scaffold + directed search | 48 | 95.0% | 100.0% | 95.8% | 100.0% | 0.25 | 0.0146 | 3.897 | 121.0 |
| Scaffold + rule-only repair | 48 | 100.0% | 100.0% | 100.0% | 100.0% | 0.00 | — | 0.450 | 0.0 |
| Adaptive exact-check gate | 48 | 97.5% | 100.0% | 97.9% | 100.0% | 0.08 | 0.0164 | 0.002 | 17.1 |

![motif exact-class rates](experiment_results/artificial_grammar/motif_success.png)

[Error breakdown](experiment_results/artificial_grammar/motif_errors.png) · [Per-class success](experiment_results/artificial_grammar/motif_parameter_classes.png) · [Generated graph gallery](experiment_results/artificial_grammar/motif_generated.png) · [Held-out graph gallery](experiment_results/artificial_grammar/motif_heldout.png)

[Cycle-length conditioning sweep](experiment_results/artificial_grammar/motif_cycle_sweep.png)

### scaffold

| Method | Draws | Seen exact | Held-out exact | Overall exact | Correct motif counts | Mean error | Node MSE | Median seconds | Mean encodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Learned decoder | 48 | 10.0% | 0.0% | 8.3% | 10.4% | 29.06 | 0.0158 | 0.000 | 0.0 |
| Count projection | 48 | 12.5% | 0.0% | 10.4% | 100.0% | 31.83 | 0.0162 | 0.000 | 0.0 |
| Projection + grammar | 48 | 32.5% | 25.0% | 31.2% | 100.0% | 10.48 | 0.0165 | 2.210 | 150.2 |
| Projection + directed search | 48 | 77.5% | 100.0% | 81.2% | 100.0% | 2.38 | 0.0165 | 3.086 | 126.9 |
| Component scaffold | 48 | 10.0% | 0.0% | 8.3% | 100.0% | 16.25 | 0.0184 | 0.001 | 0.0 |
| Scaffold + embeddings | 48 | 0.0% | 0.0% | 0.0% | 100.0% | 42.06 | 0.0138 | 2.747 | 165.9 |
| Scaffold + grammar | 48 | 25.0% | 0.0% | 20.8% | 100.0% | 9.04 | 0.0164 | 2.336 | 146.9 |
| Scaffold + directed search | 48 | 92.5% | 100.0% | 93.8% | 100.0% | 0.33 | 0.0167 | 2.855 | 121.0 |
| Scaffold + rule-only repair | 48 | 90.0% | 100.0% | 91.7% | 100.0% | 0.42 | — | 0.895 | 0.0 |
| Adaptive exact-check gate | 48 | 92.5% | 100.0% | 93.8% | 100.0% | 0.33 | 0.0168 | 2.804 | 95.9 |

![scaffold exact-class rates](experiment_results/artificial_grammar/scaffold_success.png)

[Error breakdown](experiment_results/artificial_grammar/scaffold_errors.png) · [Per-class success](experiment_results/artificial_grammar/scaffold_parameter_classes.png) · [Generated graph gallery](experiment_results/artificial_grammar/scaffold_generated.png) · [Held-out graph gallery](experiment_results/artificial_grammar/scaffold_heldout.png)

[Cycle-length conditioning sweep](experiment_results/artificial_grammar/scaffold_cycle_sweep.png)

### simple

| Method | Draws | Seen exact | Held-out exact | Overall exact | Correct motif counts | Mean error | Node MSE | Median seconds | Mean encodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Learned decoder | 96 | 35.0% | 37.5% | 35.4% | 45.8% | 14.20 | 0.0149 | 0.000 | 0.0 |
| Raw + embeddings | 96 | 1.2% | 0.0% | 1.0% | 45.8% | 30.70 | 0.0114 | 3.504 | 230.0 |
| Raw + grammar | 96 | 38.8% | 50.0% | 40.6% | 45.8% | 11.51 | 0.0140 | 3.546 | 216.2 |
| Count projection | 96 | 43.8% | 43.8% | 43.8% | 100.0% | 16.04 | 0.0150 | 0.000 | 0.0 |
| Projection + embeddings | 96 | 1.2% | 0.0% | 1.0% | 100.0% | 39.49 | 0.0120 | 3.384 | 222.1 |
| Projection + grammar | 96 | 60.0% | 75.0% | 62.5% | 100.0% | 4.32 | 0.0147 | 3.106 | 197.6 |

![simple exact-class rates](experiment_results/artificial_grammar/simple_success.png)

[Error breakdown](experiment_results/artificial_grammar/simple_errors.png) · [Per-class success](experiment_results/artificial_grammar/simple_parameter_classes.png) · [Generated graph gallery](experiment_results/artificial_grammar/simple_generated.png) · [Held-out graph gallery](experiment_results/artificial_grammar/simple_heldout.png)

[Cycle-length conditioning sweep](experiment_results/artificial_grammar/simple_cycle_sweep.png)

### Interpretation and limits

The checker distinguishes the exact parameter class from a graph that is merely connected or has the correct total size. Feature-only and grammar-aware search may disagree: generated node vectors need not lie on the set of realizable grammar embeddings. A change in grammar error is distinct from a change in embedding MSE. We score the latter by an optimal assignment of the unordered node-vector sets in the common scaled feature space (search itself restricts reassignment to interchangeable attributes). Raw and projected methods have different hard constraints; a count-projected/scaffold result is not unconstrained learned generation.

The fixed one-unit condition specifies a unique component-colored topology up to isomorphism; label sequences still vary, and this is not in itself a guarantee of diversity. The archived label-entropy table measures marginal label frequencies within motifs, not graph-level distribution match. The exact labeled-isomorphism diversity table separately counts distinct accepted graphs per requested class/seed; this still does not prove distribution matching. The class-outcomes table distinguishes failure to satisfy any tested grammar class from generating a different valid parameter class. The same-size grid is important because exact size alone is uninformative between those classes.

Median seconds are per-request refinement time (component initializer time is reported separately; native decode timing is recorded in metadata); shared CPU load affects wall times. Counts of physical encodings exclude final metric evaluation. Rule-only repair has no measured MSE because it explicitly does not access the target embeddings, and is not a substitute for evaluating the learned generator. The exact checker is used as a rule-based oracle rather than an independent learned estimator.

## Improve the proposal itself: matched whole vs motif-conditioned models

The two studies have identical training graphs per matched seed, field architecture, training step counts, proposal component count, reconstruction-head training length and requested test conditions. The motif proposal has three extra conditional coordinates and generates the groups independently. The topology head is fitted separately for each proposal using its own calibrated noise; the comparison is of the resulting model pipelines, not an isolation of mixture weights. The requested motif counts are imposed when factorized embeddings are sampled, while the native decoder still predicts semantic labels and topology. The models use different proposal draws, so these are matched request-level comparisons, not identical embedding targets.

| Model | Condition split | Method | Draws | Exact class | Correct motif counts | Mean error |
| --- | --- | --- | --- | --- | --- | --- |
| motif | seen | Adaptive exact-check gate | 40 | 97.5% | 100.0% | 0.10 |
| motif | seen | Scaffold + directed search | 40 | 95.0% | 100.0% | 0.30 |
| motif | seen | Scaffold + embeddings | 40 | 0.0% | 100.0% | 39.42 |
| motif | seen | Scaffold + grammar | 40 | 35.0% | 100.0% | 6.75 |
| motif | seen | Scaffold + rule-only repair | 40 | 100.0% | 100.0% | 0.00 |
| motif | seen | Component scaffold | 40 | 20.0% | 100.0% | 13.35 |
| motif | seen | Learned decoder | 40 | 70.0% | 95.0% | 7.55 |
| motif | seen | Projection + directed search | 40 | 92.5% | 100.0% | 0.95 |
| motif | seen | Projection + grammar | 40 | 85.0% | 100.0% | 2.83 |
| motif | seen | Count projection | 40 | 82.5% | 100.0% | 6.70 |
| motif | held out | Adaptive exact-check gate | 8 | 100.0% | 100.0% | 0.00 |
| motif | held out | Scaffold + directed search | 8 | 100.0% | 100.0% | 0.00 |
| motif | held out | Scaffold + embeddings | 8 | 0.0% | 100.0% | 37.12 |
| motif | held out | Scaffold + grammar | 8 | 25.0% | 100.0% | 7.38 |
| motif | held out | Scaffold + rule-only repair | 8 | 100.0% | 100.0% | 0.00 |
| motif | held out | Component scaffold | 8 | 0.0% | 100.0% | 12.50 |
| motif | held out | Learned decoder | 8 | 75.0% | 100.0% | 1.00 |
| motif | held out | Projection + directed search | 8 | 100.0% | 100.0% | 0.00 |
| motif | held out | Projection + grammar | 8 | 100.0% | 100.0% | 0.00 |
| motif | held out | Count projection | 8 | 100.0% | 100.0% | 0.00 |
| scaffold | seen | Adaptive exact-check gate | 40 | 92.5% | 100.0% | 0.40 |
| scaffold | seen | Scaffold + directed search | 40 | 92.5% | 100.0% | 0.40 |
| scaffold | seen | Scaffold + embeddings | 40 | 0.0% | 100.0% | 42.25 |
| scaffold | seen | Scaffold + grammar | 40 | 25.0% | 100.0% | 8.85 |
| scaffold | seen | Scaffold + rule-only repair | 40 | 90.0% | 100.0% | 0.50 |
| scaffold | seen | Component scaffold | 40 | 10.0% | 100.0% | 16.65 |
| scaffold | seen | Learned decoder | 40 | 10.0% | 12.5% | 29.85 |
| scaffold | seen | Projection + directed search | 40 | 77.5% | 100.0% | 2.85 |
| scaffold | seen | Projection + grammar | 40 | 32.5% | 100.0% | 10.80 |
| scaffold | seen | Count projection | 40 | 12.5% | 100.0% | 32.15 |
| scaffold | held out | Adaptive exact-check gate | 8 | 100.0% | 100.0% | 0.00 |
| scaffold | held out | Scaffold + directed search | 8 | 100.0% | 100.0% | 0.00 |
| scaffold | held out | Scaffold + embeddings | 8 | 0.0% | 100.0% | 41.12 |
| scaffold | held out | Scaffold + grammar | 8 | 0.0% | 100.0% | 10.00 |
| scaffold | held out | Scaffold + rule-only repair | 8 | 100.0% | 100.0% | 0.00 |
| scaffold | held out | Component scaffold | 8 | 0.0% | 100.0% | 14.25 |
| scaffold | held out | Learned decoder | 8 | 0.0% | 0.0% | 25.12 |
| scaffold | held out | Projection + directed search | 8 | 100.0% | 100.0% | 0.00 |
| scaffold | held out | Projection + grammar | 8 | 25.0% | 100.0% | 8.88 |
| scaffold | held out | Count projection | 8 | 0.0% | 100.0% | 30.25 |

![Matched model comparison](experiment_results/artificial_grammar/model_comparison.png)

[Matched model graph renders](experiment_results/artificial_grammar/model_examples.png)

## Actual graph renders

The galleries show fixed first draws of the first seed for each displayed requested class, including failures. Red nodes are cycle labels, blue nodes path labels, green nodes star labels. Orange titles denote a failed exact grammar test.

![Training graph examples](experiment_results/artificial_grammar/scaffold_training.png)

![Generated held-out graphs](experiment_results/artificial_grammar/scaffold_heldout.png)

![Unseen combinations with familiar sizes](experiment_results/artificial_grammar/grid-directed_heldout.png)

## Reproduction and evidence

The notebook reads the archived data and runs the independent checker on every reported graph. Complete raw per-seed JSON files (compressed), summary and per-condition CSVs, class outcomes, marginal label entropy and validation records are in [the results directory](experiment_results/artificial_grammar/). To reproduce training and inference, install NodeField and actual NSPPK, then use the exact recorded configurations:

    python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol simple --output artifact/artificial_grammar/directed --seeds 41 73 --epochs 30 --proposal-steps 1500 --head-steps 700 --train-per-class 64 --draws 8 --budget 256 --proposal-kind whole --methods initial projected_initial projected_feature projected_grammar projected_directed

    python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol grid --output artifact/artificial_grammar/grid-directed --seeds 101 --epochs 16 --proposal-steps 800 --head-steps 400 --train-per-class 16 --draws 3 --budget 128 --proposal-kind whole --methods initial projected_initial component_initial component_grammar component_directed

    python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol simple --output artifact/artificial_grammar/motif --seeds 41 --epochs 30 --proposal-steps 1500 --head-steps 700 --train-per-class 64 --draws 8 --budget 192 --proposal-kind motif --methods initial projected_initial projected_grammar projected_directed component_initial component_feature component_grammar component_directed

    python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol simple --output artifact/artificial_grammar/scaffold --seeds 41 --epochs 30 --proposal-steps 1500 --head-steps 700 --train-per-class 64 --draws 8 --budget 192 --proposal-kind whole --methods initial projected_initial projected_grammar projected_directed component_initial component_feature component_grammar component_directed

    python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol simple --output artifact/artificial_grammar/simple --seeds 41 --epochs 35 --proposal-steps 1800 --head-steps 900 --train-per-class 96 --draws 16 --budget 256 --proposal-kind whole --methods initial raw_feature raw_grammar projected_initial projected_feature projected_grammar

For the rendering helpers, call `write_figures(directory)` in the companion plotting module against per-study result directories. Rule-only repair can be rerun directly on the archived component initializer using `repair_grammar_graph`. The exact checker and benchmark helpers are covered by independent unit tests, including a 780-colored-graph exhaustive audit.

## Additional complete matched pilot and grid replication

- [Lower-budget matched proposal pilot](experiment_results/artificial_grammar_pilot/README.md): on the 32-class grid, native exact recovery improved from 0/64 (whole proposal) to 16/64 (motif-conditioned); projection improved from 3/64 to 18/64. The held-out native result was only 1/6 vs 0/6. A separate lower-budget pilot, not pooled with the main studies.
- [Additional grid experiments and independent seed](experiment_results/artificial_grammar_replication/README.md): a seed-103 repeat of directed search recovered 74/96 (7/9 held-out), versus 8/96 native. Combined with seed 101, the original directed search recovered 145/192 (12/18 held-out) versus 12/192 native. The larger earlier ordinary-grammar baseline is documented separately because its training and search budgets differ.

Across the main studies and these separate archives, 4,896 method outputs are checked, with raw graphs, validation records, and fixed-sample graph renders available. The two-seed directed-search experiments support the structural intervention; the matched proposal comparisons remain single-seed pilot evidence and should be repeated.

## Parameter-level control

The [requested-versus-realized parameter report](experiment_results/artificial_parameter_control/README.md) measures each of the four structural parameters independently of exact graph validity, across all 4,896 archived graph outputs. It includes Pearson/Spearman correlations, conditional MAE, coverage and unconditional exact parameter match rates, plus figures in notebook section 11.

In the matched four-parameter pilot, the native motif-conditioned proposal improves conditional Pearson correlation from 0.22 to 0.97 for cycle length, 0.36 to 1.00 for path length, 0.07 to 0.84 for arm count, and 0.69 to 0.93 for arm length. The corresponding measurable fractions are only 39%, 69%, 59% and 59%: the model increasingly learns length/count control, but recognizable component topology remains a bottleneck.

## Transfer to NSPPK-conditioned molecular generation

The artificial grammar is an independent **evaluation oracle**, not a proposed molecular-generation algorithm. It uses explicit motif alphabets, node/edge inventories and known composition parameters. In the realistic molecular task only a target graph-level NSPPK vector is given; the target graph, atom/bond inventory, branch count and structural decomposition are not available unless that information is independently inferred from the vector.

The transferable observations are (i) clean, realizable node embeddings reconstruct considerably better than unconstrained sampled embeddings, (ii) graph-level conditioning and node-level reconstruction losses need not agree and (iii) compositional context can improve the proposal, but must be learned rather than supplied as structural privileges.

A staged molecular experiment should therefore:

1. **Measure the inverse problem separately.** Reconstruct true node NSPPK embeddings of molecules held out by scaffold, with and without controlled embedding noise. This is a diagnostic, not conditional generation. The existing actual-NSPPK molecular test recovered 20% → 70% exactly after feature refinement for clean embeddings, but 30% → 30% for noisy embeddings (10 paired requests each).
2. **Condition only on the target graph NSPPK vector.** Fit the proposal and size/inventory prediction on the training molecules. Sample multiple proposals per target, treating graphs with failed decoding or sanitization as failures. Do not expose the target's node embeddings, adjacency, node/edge counts or atom/bond multiset to the actual generation arm. A nearest-training-graph retrieval baseline helps interpret vector agreement when structural collisions occur.
3. **Re-embed both scales.** Optimize a calibrated combination of the generated set's node-vector discrepancy, graph NSPPK discrepancy to the supplied vector, and a graph plausibility estimate trained only on the training population. Chemical hard constraints (allowed bond types, valence and sanitization) are legitimate domain constraints; requested branch count and target-specific inventory are not. Use identical initial proposals to compare embedding-only, graph-level conditioning, and conditioning plus learned feasibility.
4. **Learn compositional context.** Motif conditioning is a toy diagnostic for structured dependencies. Investigate automatically discovered local molecular fragments or neighborhoods and their interfaces as a latent conditional proposal, rather than assigning cycle/path/star labels. Evaluate an unconstrained whole proposal alongside the learned composition proposal at matched budgets.

Report chemical validity, exact graph NSPPK similarity/distance, novelty relative to training, conditional diversity, reconstruction diagnostic success, and physical re-encoding cost. Graph NSPPK matching is a meaningful objective but not proof of unique molecular identity. The existing [molecular benchmark](MOLECULAR_REENCODING.md) is an intermediate step: it explicitly supplies atom and bond inventories and branching conditions, so its exact-condition results do not establish performance in the vector-only task.
