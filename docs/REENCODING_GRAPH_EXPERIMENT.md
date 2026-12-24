# Graph-space re-encoding: synthetic families, steering and scaling

**Companion notebook:** [05_reencoding_graphs.ipynb](../notebooks/experiments/05_reencoding_graphs.ipynb)
**Reconstruction API:** [GRAPH_REENCODING.md](GRAPH_REENCODING.md)  
**Code:** [benchmark](../conditional_node_field_graph_generator/extensions/demo/reencoding_graph_experiment.py) and [visualization helpers](../conditional_node_field_graph_generator/extensions/demo/reencoding_graph_plots.py)  
**Measurements:** [experiment_results/reencoding_graphs](experiment_results/reencoding_graphs/)

## Executive result

Across three independent fitted models, 648 freely generated proposals and 270 clean held-out inversions were compared using identical starting graphs. All 9,828 method-output rows retained connectivity and the requested node/edge count. The final modular, condition-aware re-encoder reconstructed all 270 known clean graph identities at a 512-evaluation cap. The initial decoder recovered 204/270 (75.6%).

For free generation the explicit condition matters much more than merely improving the search. At the same 128-evaluation budget, moving the condition weight from 0 to 4 raises family recovery from 58.0% to 81.6% and exact descriptor matching from 64.5% to 91.4%. At weight 4, the previously omitted middle-cycle family was recovered in 62/72 draws (86.1%), including 29/36 at the unseen 12-node size. The optimizer never receives family labels. Exact descriptor satisfaction still does not uniquely identify every graph family, especially the chorded-ring alternatives. The stronger condition weight was a prespecified sensitivity, not selected after observing a holdout to assert universal optimality.

For clean inversion, the modular solver can stop when loss reaches zero; at 10 nodes it uses an average of 15.2 encodings at budget 512, compared with 500.8 for the previous search, with identical 100% exact reconstruction. For generated vectors, both consume most of their budget and the previous search can be faster with very cheap encoders. The modular improvement is robustness, controllability, early stopping and efficient use of expensive encoders, not guaranteed lower wall time on every configuration. A faster maximum-probability tree initializer offers a speed/quality trade-off, rather than a replacement for the learned degree-aware initializer.

## Research question

The node proposal, edge-probability predictions and degree predictions can disagree. Even a realizable graph satisfying predicted degrees can have node embeddings quite different from the generated node embeddings. The proposed embedding set itself may also not be exactly realizable by any graph.

The re-encoder treats the graph as the decision variable. It starts from an initial adjacency, proposes valid edge edits and re-encodes each candidate. The objective is the mismatch to generated node embeddings, optionally combined with the mismatch to requested graph-level statistics. For homogeneous vertices we permit optimal assignment of re-encoded node representations to generated node slots. Every candidate preserves node count, edge count and connectivity.

This benchmark separates conditional generation from clean reconstruction on independent held-out graph embeddings, and adds an optimizer audit on tiny and larger sparse graphs. All search methods see the same frozen proposal, initial graph and conditioning. No family labels or held-out adjacencies enter the optimizer.

## Controlled families and explicit conditioning

Three independent model/data seeds (401, 409, 419) each train on 384 graphs: eight families × 2 sizes (10, 14) × 24 draws. Families cover paths, bounded-degree random branching trees, stars, random unicyclic graphs with short/long cycles, rings and rings with one of two chord patterns. Rigid graph templates are controlled steering examples, not evidence of topological novelty; random attachment trees give multiple families structural variation.

No 12-vertex graph or intermediate-cycle family is used for training. Test cells contain 12 generated draws and five clean reconstruction targets for every family-size combination at sizes 10 and 12. The middle cycle is a ninth, omitted conditioning family. Thus there are 648 generated samples and 270 clean reconstruction targets before optimizer ablations.

The conditioning vector contains three explicit descriptors, not a family identifier: maximum degree divided by n−1, fraction of vertices in the 2-core, and number of triangles per vertex. NodeField supplies node and edge counts separately. The rooted node encoder describes degree, triangle count, 2-core membership, leaf and branching neighbors, and distance shells one to seven. The matrix-based batched encoder is verified to reproduce the same NodeField local-structure representation exactly. Both scalers are fitted on training graphs only.

![Eight representative training-family graphs](experiment_results/reencoding_graphs/training_families.png)

These are representative draws from the training-family definitions. Blue denotes 2-core membership. The graphs are drawn independently, since node identities may be reassigned in refinement.

### Actual learned model and initialization

The experiment fits the existing NodeField score field (32-dimensional hidden representation, 2 Transformer layers, 35 epochs), direct sequential conditional Gaussian mixture proposal (48 components, hidden size 48, 1,600 steps), and separate learned topology reconstruction head (hidden size 48, 800 steps). Reconstruction-head augmentation is calibrated on training conditions only. New proposals are generated by the public mixture-prediction API, with no Langevin relaxation. The exact-count NodeField adjacency solver supplies the same initial graph to each comparator, fixing the requested active slots.

If the five-second ILP fails to find a feasible graph, a shared deterministic maximum-probability spanning tree followed by highest-scoring extra edges supplies a connected exact-count initializer. This fallback uses only learned probabilities and the requested count; every fallback is recorded. The direct public graph facade is separately checked on one request per family and size. A separate ablation compares the cheaper initializer directly to the ILP.

### Objective and metrics

The minimized objective is assignment-aware mean squared node embedding error plus an optional weight w times mean squared graph-condition error. Both terms use training-scaled coordinates. We disable edge-likelihood priors to isolate the shared re-encoding objective. The main condition weight is specified in advance (0 or 1), not tuned on held-out outcomes. A separate weight-4 sensitivity and counterfactual sweep expose the fidelity trade-off. The legacy optimizer uses the same conditioned objective through appropriately scaled feature concatenation, differing only by a positive constant multiplier.

- **Valid:** exact requested size and edge count, connected, simple, undirected.
- **Exact condition:** all three requested graph statistics match, plus validity.
- **Requested family:** the family-specific structural definition matches, including exact chorded-ring isomorphism.
- **Clean isomorphism:** graph is isomorphic to the independent held-out reconstruction target.
- **Supported shape diversity:** exact number of distinct isomorphism classes among supported draws in each randomly attached family-size-method cell, to check mode collapse.
- **Scaled node and condition errors:** measured separately.
- **Cost:** actual candidate evaluations and elapsed optimizer/initializer time.

The family-specific metric is stricter than the scalar condition for chorded rings: distinct chord placements can have identical maximum degree, core fraction, and triangle count. The class and condition percentages include invalid/missing outputs in the denominator; numeric errors are defined only for realizable valid graphs.

## Generation and clean reconstruction results

Completed 3 independent model seeds, 918 paired source inputs and 9,828 individual method evaluations. Search budgets are [128, 512]; all methods within each pair share the same target embeddings and initializer.

### Generated proposals

| Nodes | Method | N | Valid | Family | Exact condition | Isomorphic | Node MSE | Mean encodes | Median ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | Initial | 324 | 100.0% | 54.6% | 57.4% | — | 0.0205 | 0.0 | 124.3 |
| 10 | Legacy | 324 | 100.0% | 75.6% | 78.7% | — | 0.0070 | 490.7 | 98.2 |
| 10 | Legacy + cond | 324 | 100.0% | 79.3% | 82.7% | — | 0.0077 | 490.6 | 73.4 |
| 10 | Modular | 324 | 100.0% | 75.6% | 78.1% | — | 0.0069 | 509.8 | 213.1 |
| 10 | Modular + cond | 324 | 100.0% | 79.9% | 82.7% | — | 0.0076 | 510.0 | 263.1 |
| 12 | Initial | 324 | 100.0% | 41.4% | 43.5% | — | 0.0332 | 0.0 | 239.8 |
| 12 | Legacy | 324 | 100.0% | 53.1% | 66.0% | — | 0.0144 | 500.9 | 52.8 |
| 12 | Legacy + cond | 324 | 100.0% | 66.0% | 80.6% | — | 0.0150 | 500.9 | 57.6 |
| 12 | Modular | 324 | 100.0% | 53.4% | 66.0% | — | 0.0137 | 510.5 | 158.6 |
| 12 | Modular + cond | 324 | 100.0% | 67.0% | 80.2% | — | 0.0144 | 510.5 | 151.4 |

### Held-out clean embeddings

| Nodes | Method | N | Valid | Family | Exact condition | Isomorphic | Node MSE | Mean encodes | Median ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | Initial | 135 | 100.0% | 83.7% | 88.9% | 79.3% | 0.0043 | 0.0 | 87.7 |
| 10 | Legacy | 135 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0000 | 500.8 | 66.5 |
| 10 | Legacy + cond | 135 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0000 | 501.5 | 80.0 |
| 10 | Modular | 135 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0000 | 15.2 | 2.3 |
| 10 | Modular + cond | 135 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0000 | 15.2 | 8.3 |
| 12 | Initial | 135 | 100.0% | 77.0% | 77.0% | 71.9% | 0.0099 | 0.0 | 216.9 |
| 12 | Legacy | 135 | 100.0% | 98.5% | 98.5% | 97.0% | 0.0002 | 512.0 | 54.6 |
| 12 | Legacy + cond | 135 | 100.0% | 100.0% | 100.0% | 97.8% | 0.0001 | 512.0 | 80.5 |
| 12 | Modular | 135 | 100.0% | 98.5% | 98.5% | 98.5% | 0.0001 | 33.2 | 5.1 |
| 12 | Modular + cond | 135 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0000 | 30.4 | 4.8 |

The isomorphism recovery metric applies to clean held-out inversion only; generated draws have no unique ground-truth graph. Initializer timing includes the constrained decoder; refinement timing excludes it. All rates use all requests. The numeric MSE is conditional on a valid graph.

![Generation: sample 1 of each training-size request](experiment_results/reencoding_graphs/generation_seen.png)

![Generation: sample 1 of each unseen-size request](experiment_results/reencoding_graphs/generation_unseen.png)

![Reconstructing held-out embeddings](experiment_results/reencoding_graphs/clean_unseen.png)

### Conditioning fidelity and trade-off

| Search | Weight | N | Family | Exact condition | Node MSE | Condition MSE |
| --- | --- | --- | --- | --- | --- | --- |
| Modular | 0.0 | 648 | 58.0% | 64.5% | 0.0113 | 0.0043 |
| Modular + cond (4) | 4.0 | 648 | 81.6% | 91.4% | 0.0135 | 0.0013 |
| Modular + cond | 1.0 | 648 | 67.3% | 74.8% | 0.0121 | 0.0020 |

![Condition weight sensitivity](experiment_results/reencoding_graphs/condition_weight_sensitivity.png)

| Condition | Method | N | Family | Exact condition |
| --- | --- | --- | --- | --- |
| Held-out middle cycle | Initial | 72 | 6.9% | 6.9% |
| Held-out middle cycle | Legacy | 72 | 11.1% | 11.1% |
| Held-out middle cycle | Legacy + cond | 72 | 13.9% | 13.9% |
| Held-out middle cycle | Modular | 72 | 8.3% | 8.3% |
| Held-out middle cycle | Modular + cond | 72 | 15.3% | 15.3% |
| Seen | Initial | 576 | 53.1% | 55.9% |
| Seen | Legacy | 576 | 71.0% | 80.0% |
| Seen | Legacy + cond | 576 | 80.0% | 90.1% |
| Seen | Modular | 576 | 71.5% | 80.0% |
| Seen | Modular + cond | 576 | 80.7% | 89.8% |

![Conditioning sweep](experiment_results/reencoding_graphs/conditioning_sweep.png)

![Budget, quality and time](experiment_results/reencoding_graphs/quality_efficiency.png)

### Counterfactual steering: freeze the node vectors and change the request

| Weight | Target family | N | Target 2-core vertices | Actual 2-core vertices | Exact condition | Family | Node MSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | long_cycle | 24 | 10.00 | 5.42 | 0.0% | 0.0% | 0.0231 |
| 0.0 | middle_cycle | 24 | 6.00 | 5.42 | 8.3% | 8.3% | 0.0231 |
| 0.0 | short_cycle | 24 | 3.00 | 5.42 | 0.0% | 0.0% | 0.0231 |
| 1.0 | long_cycle | 24 | 10.00 | 8.46 | 16.7% | 16.7% | 0.0417 |
| 1.0 | middle_cycle | 24 | 6.00 | 5.58 | 20.8% | 20.8% | 0.0270 |
| 1.0 | short_cycle | 24 | 3.00 | 3.00 | 70.8% | 70.8% | 0.0531 |
| 4.0 | long_cycle | 24 | 10.00 | 9.58 | 58.3% | 58.3% | 0.0516 |
| 4.0 | middle_cycle | 24 | 6.00 | 6.00 | 100.0% | 100.0% | 0.0326 |
| 4.0 | short_cycle | 24 | 3.00 | 3.00 | 100.0% | 100.0% | 0.0547 |

Weight zero ignores the counterfactual target. Changing the weight changes the trade-off, not the underlying generated embedding distribution. The same initial graph and the same sampled vectors are used throughout.

![Counterfactual measured sweep](experiment_results/reencoding_graphs/counterfactual.png)

![Counterfactual first-draw graphs](experiment_results/reencoding_graphs/counterfactual_examples.png)

### Cheaper graph initialization

| Nodes | Initializer | Refine | N | Family | Exact condition | Median initialization ms | Median total ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | ilp | No | 324 | 54.6% | 57.4% | 124.27 | 124.27 |
| 10 | ilp | Yes | 324 | 79.9% | 82.7% | 124.27 | 396.40 |
| 10 | mst | No | 324 | 13.3% | 13.3% | 0.45 | 0.45 |
| 10 | mst | Yes | 324 | 70.1% | 72.5% | 0.45 | 164.60 |
| 12 | ilp | No | 324 | 41.4% | 43.5% | 239.77 | 239.77 |
| 12 | ilp | Yes | 324 | 67.0% | 80.2% | 239.77 | 529.94 |
| 12 | mst | No | 324 | 12.7% | 12.7% | 0.48 | 0.48 |
| 12 | mst | Yes | 324 | 49.7% | 58.3% | 0.48 | 169.69 |

MST means a maximum-probability spanning tree followed by the highest-scoring remaining edges. It optimizes the edge-only additive likelihood exactly under connectivity and count (and optional fixed-pair masks), not degree consistency. The paired comparison tests whether downstream refinement compensates for this distinction.

## Exact small-graph oracle

The graph atlas provides every unlabelled connected seven-node graph shape with 6, 7, 8 and 9 edges (11, 33, 67 and 107 shapes, respectively). Across three seeds, six target draws per edge count, and clean or Gaussian-jittered embeddings, we exhaustively evaluate the exact objective minimum over all these shapes.

Since full assignment is allowed in this homogeneous setting and there are no slot-dependent edge priors, evaluating one representative per isomorphism class suffices. Neither optimizer sees the catalogue. It supplies a lower bound specific to the objective.

| Objective | Evaluation budget | Previous: exact optimum | Modular: exact optimum | Previous mean encodes | Modular mean encodes |
|---|---:|---:|---:|---:|---:|
| Node only | 128 | 83.3% | **93.1%** | 127.7 | 107.0 |
| Node + condition | 128 | 83.3% | **93.1%** | 127.7 | 107.0 |
| Node only | 512 | 100% | 100% | 375.2 | 259.8 |
| Node + condition | 512 | 100% | 100% | 384.6 | 259.6 |

These are 72 independent initial/target cases (36 clean and 36 jittered), each evaluated under two objectives and two budgets by both optimizers, for 576 paired rows. At budget 128, the noisy-target optimum rate is 97.2% modular versus 83.3% previous, with nearly identical evaluation counts. The smaller overall modular mean at budget 512 is mainly from early exit on clean targets with exact zero loss (about 103 modular encodes versus 397–404 previous). On noisy targets the exact minimum is typically nonzero and unknown during search; modular uses more evaluations at that larger budget (about 417 versus 353–365). Wall time therefore is not uniformly lower for very cheap seven-node encoders. No general optimality guarantee follows from this restricted audit.

## Larger sparse graph stress test

A controlled stress benchmark starts from preferential-attachment graphs, random trees and grid lattices at sizes 16, 32, 64 and 96. The initial graph is corrupted by random edge relocations preserving connectivity and count; the original graph's node encoding is the target. Features use fixed normalization (degree and triangle count scale 8, core membership scale 1, distance-shell and leaf/branch counts scale by vertex count). This is an optimizer reconstruction benchmark, not evidence that the learned generator extrapolates to 96 nodes.

Mean fraction of the initial assignment-aware embedding MSE removed, over three seeds and three graph families per size:

| Vertices | Evaluation budget | Previous search | Modular search | Previous median ms | Modular median ms |
| --- | --- | --- | --- | --- | --- |
| 16 | 256 | 76.5% | **88.3%** | 35 | 73 |
| 16 | 768 | 82.4% | **96.4%** | 72 | 166 |
| 32 | 256 | 49.1% | **71.2%** | 254 | 793 |
| 32 | 768 | 52.9% | **90.3%** | 724 | 2,001 |
| 64 | 256 | 30.8% | **56.7%** | 1,045 | 1,308 |
| 64 | 768 | 32.7% | **74.9%** | 2,250 | 3,611 |
| 96 | 256 | Unsupported | **52.0%** | — | 2,217 |
| 96 | 768 | Unsupported | **69.2%** | — | 6,672 |

The previous implementation is restricted to 64 vertices; the modular version has no fixed 64-node cutoff. All tested optimizer results retained exact counts and connectivity and did not worsen the objective. At size 64, modular with a 256-evaluation budget removes substantially more error; compare the measured median times separately. At higher budgets and some sizes, the modular search has greater proposal/bookkeeping cost; the advantage is improved search quality, not a universal speed claim.

![Sparse scaling and time-to-quality](experiment_results/reencoding_graphs/scaling.png)

The batch interface also admits a fast implementation of this particular local structure encoder. For 64-candidate batches of equivalent vertex permutations, the vectorized implementation produced identical features to the NetworkX implementation, with median speedups of 59.7× (16 nodes), 62.7× (32), 63.4× (64), and 21.2× (96). The timing excludes adjacency/NetworkX batch construction and was collected under shared CPU load. It demonstrates the payoff of batch-capable encoder design, not a claim that every graph encoder can be vectorized.

## Reproduction

The notebook defaults to reading recorded measurements and rendering figures. Set RUN_EXPERIMENT=True to rerun a quick or full grid. The CLI is resumable at a seed/split/size/method granularity after preparation:

```bash
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment prepare
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment compare --budgets 128 512
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment scale
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment steer
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment initializers
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment oracle
python -m conditional_node_field_graph_generator.extensions.demo.reencoding_graph_experiment aggregate --budgets 128 512
```

The CPU benchmark uses Python 3.12, PyTorch 2.7.1 CPU, NumPy, NetworkX 3.7, PuLP 3.3.2/CBC, and one Torch thread. Wall times depend on encoder and CPU contention; scientific evaluation and rendering are outside the refinement timer. RNG seeds and every per-draw method comparison are saved. Preparation retains frozen target embeddings, learned probabilities, initial matrices and requested conditions in a local artifact cache, so comparison does not retrain or redraw models.

### Raw result files

- generation_samples.csv.gz: per-draw paired generated/clean measurements, including initialization status/time, method and budget, validity, family/condition support, shape IDs, and errors.
- fit_metadata.json: training configuration and seconds, facade probes, representative graphs and initializer counts.
- generation_examples.json: first draw per family, first seed, selected methods; no selection based on success.
- initializers.csv.gz: paired connected-MST versus ILP initialization and refinement.
- counterfactual.csv and counterfactual_examples.json.gz: same generated node embeddings, changed graph-space conditions, weights 0/1/4.
- scaling.csv, scaling_examples.json.gz, encoder_scaling.csv: isolated sparse graph optimization and exact batch encoder.
- exact_catalogue.csv: exact tiny-graph oracle.

The synthetic protocol tests validate family construction, batch-encoder parity, explicit conditioning contents, distinction between family and scalar condition and deterministic connected initializer constraints. Separate core tests exercise generic moves, objectives, constraints, caching, edge typing and public facade behavior.


The archived [validation record](experiment_results/reencoding_graphs/validation.json) independently checks all 918 source cases, complete paired method grid, 9,828 method rows, preserved hard graph validity, non-worsening modular objectives on 5,238 rows, and complete counterfactual, initializer, oracle and scaling grids. The archive-mode notebook executed every code cell successfully.
