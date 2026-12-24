# Re-encoding attributed molecular graphs

[Run the visual notebook](../notebooks/experiments/08_molecular_reencoding.ipynb) ·
[Experiment script](../src/conditional_node_field_graph_generator/experiments/run_molecular_reencoding.py) ·
[Plots and summaries](../src/conditional_node_field_graph_generator/experiments/plot_molecular_reencoding.py)

## What is being tested

The discrete re-encoder is not a chemistry-specific model. It takes a graph state, a target set of node embeddings, an encoder, a validity predicate, and an optional graph-level condition objective. Here we test whether this separation works for **real molecules with heterogeneous atom and bond labels**, and whether explicitly optimizing a desired molecular graph property improves conditioning beyond reconstructing the embeddings alone.

There are three conceptually distinct tasks.

1. **Held-out inversion.** Start with the known embeddings of a molecular graph that is absent from training. The initializer and optimizer receive the embeddings and the requested count vector, but not the graph connectivity. Use both clean embeddings and the same embeddings with independent Gaussian noise of standard deviation 0.20 in scaled coordinates.
2. **Direct generation.** Sample node embeddings from the actual `ConditionalMixtureProposal` given only a count vector. Reconstruct a valid typed graph from these new embeddings. Compare the exact same proposal draw and initial graph across refinement methods. There is no paired ground-truth molecule in this task.
3. **Counterfactual steering.** Keep a generated set of embeddings and its starting graph fixed, and vary only the requested branch count in the objective. This isolates graph-space steering from the learned mixture's conditioning. It is post-hoc steering, not a separate generative-model training run.

The experiment uses the NodeField conditional sequential proposal module, the actual modular re-encoder, and a separate transparent typed initializer. It is **not a performance comparison of the full NodeField score-field or existing full graph-generator/decoder pipeline**. The chemistry-specific adapter is deliberately confined to this experiment; the core public NetworkX adapter also accepts heterogeneous edge attributes and a validity callback.

## Data and split

The source is the public NCI sample `Data/NCI/first_5K.smi` distributed with [RDKit](https://github.com/rdkit/rdkit/blob/master/Data/NCI/first_5K.smi). For the measured run the RDKit release was 2026.09.3, and SHA-256 of the exact input file was:

```
91e71c015f14939837f2943dcc904f7c87e5a3a0124d82b05c28ad2f23004def
```

Filter to single-component neutral C/N/O/F molecules with implicit hydrogens, no radical, charge or isotope distinctions, and simple supported valence. Canonicalize without stereochemical distinctions and deduplicate before splitting. Only molecules whose atom/bond-matrix representation round-trips to the same canonical molecule are retained. The main training/test range is 6–14 heavy atoms. Larger 15–22-heavy-atom molecules are completely held out to test size extrapolation.

The primary experiment excludes aromaticity. The sensitivity experiment includes aromatic molecules using deterministic Kekulé single/double/triple bond orders; RDKit reperceives aromaticity and sanitizes every reconstructed candidate. This means an aromatic molecular identity is evaluated up to its sanitized canonical graph, not by comparing a particular alternating single/double-bond notation. Aromaticity itself is not locked as an atom attribute in this sensitivity run: a valid candidate can change aromaticity while preserving its explicit Kekulé inventory. A separate application could instead preserve aromatic bond labels and use a validity predicate adapted to that richer representation.

The complete train/test SMILES sets are disjoint. Splitting is stratified by size and branch count except for the chosen fixed-inventory steering sweep. The sweep is selected by corpus count-cell coverage alone, not model performance. At that inventory one interior branch-count class is withheld completely. This is a holdout of a **condition combination**, not a holdout of that integer branch count at every other molecular composition. All encoders' fitted transforms, atom/degree predictors, pair classifier, and mixture parameters use training data only. The source condition vectors for varied-inventory generation are just count vectors, never source topology or source embeddings.

For an additional stricter cohort, we identify test molecules whose *unlabelled connectivity* is not isomorphic to any training graph. A Weisfeiler–Lehman hash only shortlists candidates; exact graph isomorphism determines membership. This is a post-split cohort, not an independently trained scaffold split.

![Real nonaromatic example classes](experiment_results/molecular_reencoding/real_classes.png)

## The molecular adapter and constraints

Use a matrix (A) with 0 for nonbonded pairs and 1, 2, or 3 for explicit bond order. Atom labels form a separate fixed list.

The requested condition is the eight-dimensional count vector

```
(C atoms, N atoms, O atoms, F atoms, single bonds, double bonds,
 triple bonds, number of branch atoms)
```

A branch atom has at least three heavy-atom neighbors (degree ≥ 3), including functional-group centers if they meet that graph definition. Green circles in the molecule drawings mark these exact atoms. The first seven coordinates are **hard inventory constraints**. Since connectivity, node count and edge count are fixed, the cyclomatic number is fixed too. The last coordinate is a **soft structural condition**, not already implied by the others.

The fixed molecular feature encoder is permutation-equivariant. It concatenates atom class, degree and bond-order valence, neighbor counts by bond type and atom label, distance-two and distance-three atom counts, per-node triangle counts and a branch indicator. Training-derived feature scaling has a minimum feature scale to avoid rare features receiving arbitrarily high weight. This makes the inverse problem transparent. A separate NSPPK sensitivity replaces this encoder with actual typed NodeNSPPK features, compresses to a train-fitted 32-dimensional SVD basis, and fits atom/degree auxiliary predictors because those values are no longer raw feature coordinates.

The initializer assigns the requested atom inventory to the generated node slots using minimum-cost bipartite assignment. A train-fitted symmetric ExtraTrees classifier predicts categorical pair probabilities: nonbond/single/double/triple. The typed integer program maximizes edge log odds with soft degree deviations, exact bond inventory, one bond type per pair, and per-atom maximum valence (C=4, N=3, O=2, F=1). Connectivity cuts reject disconnected solutions. After constructing a candidate RDKit sanitization checks the molecule. Failed initializations remain failed and count against feasibility; the optimizer does not silently repair them.

During refinement, edge relocations and paired edge swaps preserve the supplied edge-label multiset and node/edge counts. Constraint screening rejects disconnected or chemically invalid candidates. Grouped Hungarian assignment exchanges only slots with the same atom label. No atom mutation, charge invention, atom addition, or bond-inventory expansion occurs. The user-facing `reencode_graph` adapter preserves the original full edge attribute dictionaries, not just integer tokens, and a dedicated mixed-bond roundtrip test verifies the adapter with RDKit validity.

Minimize:

```
L = mean_squared_scaled_node_error + lambda * (observed_branches - requested_branches)^2
```

Compare `lambda = 0` with 0.08 on paired draws. For counterfactual steering only, also test a pre-specified stronger value 0.4. Neither weight compromises the hard validity predicate. All reported searches have a finite graph evaluation budget, return the best visited valid state, and are not claimed globally optimal.

## Results

### Run coverage and data sizes

A completed development pilot (seed 41, budget 350) is archived separately, with its earlier core hash and independent validation: [pilot data and visuals](experiment_results/molecular_reencoding_pilot/). Do not pool it with the final-core measurements below.

| Run | Training | Held-out 6–14 | 15–22 pool | Seeds | Paired requests | Measured rows | Budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nonaromatic | 476 | 147 | 218 | 2 | 194 | 668 | 128 |
| Aromatic-inclusive | 993 | 313 | 883 | 1 | 92 | 322 | 128 |
| Actual NSPPK | 476 | 147 | 0 | 2 | 74 | 270 | 64 |
| Higher-budget final replication | 476 | 147 | 218 | 1 | 229 | 763 | 350 |

The aromatic-inclusive corpus overlaps the nonaromatic corpus; counts are not independent datasets. The primary final-core experiment uses seeds 73/109, 800 mixture steps, 15 small held-outs, 3 larger held-outs and 8 draws per fixed-inventory branch class. The aromatic sensitivity uses seed 73, 800 steps, 12 small held-outs, 2 large held-outs and 6 draws per class. Actual NSPPK uses the same nonaromatic split, 500 steps, 5 small held-outs and 3 draws per class. A separate high-budget run repeats seed 41 with 1,500 steps, 36 small and 10 larger held-outs and 24 draws per class. Keep these settings separate rather than pooling results with different budgets. Each direct-generation request is decoded only once; refinement methods receive that identical initial graph and identical embeddings.

| Training domain | Acyclic | Cyclic | Aromatic | Has double | Has triple | Has N | Has O | Has F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nonaromatic | 329 | 147 | 0 | 326 | 48 | 211 | 429 | 9 |
| Aromatic-inclusive | 330 | 663 | 517 | 835 | 70 | 542 | 810 | 17 |
| Actual NSPPK | 329 | 147 | 0 | 326 | 48 | 211 | 429 | 9 |
| Higher-budget final replication | 329 | 147 | 0 | 326 | 48 | 211 | 429 | 9 |

The training data cover multiple true connectivity families and heterogeneous bonds; these counts overlap and describe molecule-level support. See each run's data distribution JSON for size, edge and branch histograms. Multiple seeds use the same deduplicated split and some test molecules may be drawn in more than one seed; percentages are paired descriptive summaries, not independent-sample significance claims.

### Exact held-out molecule reconstruction

| Domain | Embeddings | Requests | Valid initial | Exact canonical graph (initial / embed / +cond) | Morgan similarity¹ | Scaled node RMSE¹ |
| --- | --- | --- | --- | --- | --- | --- |
| Nonaromatic | clean | 30 | 100.0% | 60.0% / 90.0% / 90.0% | 0.734 / 0.931 / 0.931 | 0.198 / 0.030 / 0.030 |
| Nonaromatic | noisy | 30 | 96.7% | 60.0% / 90.0% / 90.0% | 0.767 / 0.954 / 0.954 | 0.313 / 0.208 / 0.208 |
| Nonaromatic | large clean | 6 | 66.7% | 0.0% / 16.7% / 16.7% | 0.293 / 0.522 / 0.522 | 0.536 / 0.260 / 0.260 |
| Nonaromatic | large noisy | 6 | 83.3% | 0.0% / 50.0% / 50.0% | 0.494 / 0.939 / 0.939 | 0.448 / 0.223 / 0.223 |
| Aromatic-inclusive | clean | 12 | 100.0% | 50.0% / 91.7% / 91.7% | 0.670 / 0.970 / 0.944 | 0.156 / 0.012 / 0.013 |
| Aromatic-inclusive | noisy | 12 | 100.0% | 33.3% / 91.7% / 91.7% | 0.563 / 0.964 / 0.964 | 0.329 / 0.201 / 0.201 |
| Aromatic-inclusive | large clean | 2 | 100.0% | 0.0% / 50.0% / 50.0% | 0.287 / 0.756 / 0.720 | 0.356 / 0.106 / 0.163 |
| Aromatic-inclusive | large noisy | 2 | 100.0% | 0.0% / 100.0% / 100.0% | 0.434 / 1.000 / 1.000 | 0.294 / 0.195 / 0.195 |
| Actual NSPPK | clean | 10 | 90.0% | 20.0% / 70.0% / 70.0% | 0.430 / 0.862 / 0.862 | 0.584 / 0.120 / 0.120 |
| Actual NSPPK | noisy | 10 | 90.0% | 30.0% / 30.0% / 30.0% | 0.488 / 0.547 / 0.547 | 0.650 / 0.514 / 0.504 |
| Higher-budget final replication | clean | 36 | 100.0% | 58.3% / 91.7% / 94.4% | 0.723 / 0.956 / 0.960 | 0.189 / 0.025 / 0.012 |
| Higher-budget final replication | noisy | 36 | 100.0% | 66.7% / 100.0% / 100.0% | 0.800 / 1.000 / 1.000 | 0.313 / 0.200 / 0.200 |
| Higher-budget final replication | large clean | 10 | 90.0% | 30.0% / 60.0% / 60.0% | 0.525 / 0.785 / 0.759 | 0.331 / 0.104 / 0.114 |
| Higher-budget final replication | large noisy | 10 | 100.0% | 30.0% / 80.0% / 90.0% | 0.605 / 0.937 / 0.938 | 0.383 / 0.209 / 0.211 |

¹ Similarity and RMSE only among valid molecular graphs. Exact identity uses canonical non-stereochemical SMILES with RDKit sanitization, and failures count as nonrecoveries. Morgan fingerprints use radius 2 and 2,048 bits; similarity is descriptive, not proof of graph equality.

![Nonaromatic held-out reconstructions](experiment_results/molecular_reencoding/reconstructed_examples.png)

[Larger 15–22-heavy-atom reconstructions](experiment_results/molecular_reencoding/large_reconstructed_examples.png) · [Aromatic-inclusive larger reconstructions](experiment_results/molecular_reencoding_aromatic/large_reconstructed_examples.png)

### Conditioning with constant atom and bond inventory

**Nonaromatic:** 7 C, 2 O, 7 single, 1 double. An asterisk marks the branch/inventory combination withheld entirely from training.

| Requested branches | Training graphs in cell | Draws | Mean realized branches (initial / embed / +cond) | Exact branches (initial / embed / +cond) |
| --- | --- | --- | --- | --- |
| 0 | 1 | 16 | 1.25 / 0.81 / 0.31 | 12.5% / 25.0% / 68.8% |
| 1* | 0 | 16 | 1.50 / 1.25 / 1.06 | 43.8% / 62.5% / 93.8% |
| 2 | 4 | 16 | 1.75 / 1.81 / 2.00 | 75.0% / 81.2% / 100.0% |
| 3 | 1 | 16 | 2.38 / 2.69 / 2.94 | 43.8% / 68.8% / 93.8% |

![Paired conditioned molecule generations](experiment_results/molecular_reencoding/generated_examples.png)

![Molecular performance and conditioning](experiment_results/molecular_reencoding/molecular_benchmark.svg)

![Requested versus realized branches](experiment_results/molecular_reencoding/branch_confusion.svg)

**Aromatic-inclusive:** 10 C, 2 O, 8 single, 4 double. An asterisk marks the branch/inventory combination withheld entirely from training.

| Requested branches | Training graphs in cell | Draws | Mean realized branches (initial / embed / +cond) | Exact branches (initial / embed / +cond) |
| --- | --- | --- | --- | --- |
| 2 | 1 | 6 | 3.17 / 2.83 / 2.00 | 16.7% / 16.7% / 100.0% |
| 3* | 0 | 6 | 3.33 / 3.33 / 3.00 | 66.7% / 66.7% / 100.0% |
| 4 | 1 | 6 | 3.83 / 3.50 / 4.00 | 50.0% / 50.0% / 100.0% |
| 5 | 2 | 6 | 4.67 / 4.50 / 4.83 | 66.7% / 50.0% / 83.3% |
| 6 | 1 | 6 | 4.67 / 4.17 / 4.83 | 0.0% / 0.0% / 0.0% |

[Class drawings](experiment_results/molecular_reencoding_aromatic/real_classes.png) · [Generated molecules](experiment_results/molecular_reencoding_aromatic/generated_examples.png) · [Held-out reconstructions](experiment_results/molecular_reencoding_aromatic/reconstructed_examples.png) · [Recovery and conditioning plot](experiment_results/molecular_reencoding_aromatic/molecular_benchmark.svg)

**Actual NSPPK:** 7 C, 2 O, 7 single, 1 double. An asterisk marks the branch/inventory combination withheld entirely from training.

| Requested branches | Training graphs in cell | Draws | Mean realized branches (initial / embed / +cond) | Exact branches (initial / embed / +cond) |
| --- | --- | --- | --- | --- |
| 0 | 1 | 6 | 1.00 / 0.83 / 0.33 | 16.7% / 33.3% / 66.7% |
| 1* | 0 | 6 | 1.33 / 1.00 / 1.17 | 16.7% / 33.3% / 50.0% |
| 2 | 4 | 6 | 2.17 / 1.83 / 1.83 | 50.0% / 50.0% / 83.3% |
| 3 | 1 | 6 | 2.17 / 2.00 / 2.33 | 16.7% / 16.7% / 33.3% |

[Class drawings](experiment_results/molecular_reencoding_nsppk/real_classes.png) · [Generated molecules](experiment_results/molecular_reencoding_nsppk/generated_examples.png) · [Held-out reconstructions](experiment_results/molecular_reencoding_nsppk/reconstructed_examples.png) · [Recovery and conditioning plot](experiment_results/molecular_reencoding_nsppk/molecular_benchmark.svg)

**Higher-budget final replication:** 7 C, 2 O, 7 single, 1 double. An asterisk marks the branch/inventory combination withheld entirely from training.

| Requested branches | Training graphs in cell | Draws | Mean realized branches (initial / embed / +cond) | Exact branches (initial / embed / +cond) |
| --- | --- | --- | --- | --- |
| 0 | 1 | 24 | 1.04 / 0.50 / 0.04 | 16.7% / 50.0% / 95.8% |
| 1* | 0 | 24 | 1.33 / 0.96 / 1.00 | 58.3% / 62.5% / 100.0% |
| 2 | 4 | 24 | 2.04 / 2.04 / 2.00 | 79.2% / 79.2% / 100.0% |
| 3 | 1 | 24 | 2.54 / 2.75 / 2.96 | 62.5% / 75.0% / 95.8% |

[Class drawings](experiment_results/molecular_reencoding_high_budget/real_classes.png) · [Generated molecules](experiment_results/molecular_reencoding_high_budget/generated_examples.png) · [Held-out reconstructions](experiment_results/molecular_reencoding_high_budget/reconstructed_examples.png) · [Recovery and conditioning plot](experiment_results/molecular_reencoding_high_budget/molecular_benchmark.svg)

The hard atom/bond inventory is exactly maintained for each valid initialized/refined molecule; exact branch count is not hard-coded into the initializer or the move constraints. The improvement from the feature-only arm measures the embedding encoder/decoder's learned consistency. The increase in the explicitly conditioned arm is **objective-based control**, not evidence that the mixture alone learned the condition perfectly.

### Counterfactual: identical embeddings, different branch request

**Nonaromatic.** Each row uses the same 6 source draws per seed from branch 2, initialized once. The four values are initial / embedding-only / +0.08 condition / +0.4 condition.

| Target | Realized branch means | Exact branch fractions | Scaled node RMSE¹ |
| --- | --- | --- | --- |
| 0 | 1.75 / 1.92 / 0.75 / 0.67 | 0.0% / 0.0% / 25.0% / 33.3% | 0.475 / 0.424 / 0.496 / 0.506 |
| 1 | 1.75 / 1.92 / 1.00 / 1.00 | 25.0% / 16.7% / 100.0% / 100.0% | 0.475 / 0.424 / 0.471 / 0.479 |
| 2 | 1.75 / 1.92 / 2.00 / 2.00 | 75.0% / 75.0% / 100.0% / 100.0% | 0.475 / 0.424 / 0.434 / 0.437 |
| 3 | 1.75 / 1.92 / 2.92 / 3.00 | 0.0% / 8.3% / 91.7% / 100.0% | 0.475 / 0.424 / 0.485 / 0.494 |

![Frozen-proposal steering](experiment_results/molecular_reencoding/counterfactual_steering.svg)

**Aromatic-inclusive.** Each row uses the same 6 source draws per seed from branch 5, initialized once. The four values are initial / embedding-only / +0.08 condition / +0.4 condition.

| Target | Realized branch means | Exact branch fractions | Scaled node RMSE¹ |
| --- | --- | --- | --- |
| 2 | 4.67 / 4.50 / 3.00 / 2.83 | 0.0% / 0.0% / 16.7% / 33.3% | 0.571 / 0.481 / 0.545 / 0.562 |
| 3 | 4.67 / 4.50 / 3.17 / 3.17 | 0.0% / 0.0% / 83.3% / 83.3% | 0.571 / 0.481 / 0.536 / 0.536 |
| 4 | 4.67 / 4.50 / 4.00 / 4.00 | 33.3% / 50.0% / 100.0% / 100.0% | 0.571 / 0.481 / 0.509 / 0.510 |
| 5 | 4.67 / 4.50 / 4.83 / 4.83 | 66.7% / 50.0% / 83.3% / 83.3% | 0.571 / 0.481 / 0.494 / 0.494 |
| 6 | 4.67 / 4.50 / 4.83 / 4.83 | 0.0% / 0.0% / 0.0% / 0.0% | 0.571 / 0.481 / 0.494 / 0.494 |

[Counterfactual steering plot](experiment_results/molecular_reencoding_aromatic/counterfactual_steering.svg)

**Actual NSPPK.** Each row uses the same 3 source draws per seed from branch 2, initialized once. The four values are initial / embedding-only / +0.08 condition / +0.4 condition.

| Target | Realized branch means | Exact branch fractions | Scaled node RMSE¹ |
| --- | --- | --- | --- |
| 0 | 2.17 / 2.00 / 1.00 / 0.83 | 0.0% / 0.0% / 16.7% / 33.3% | 1.093 / 0.898 / 0.926 / 0.962 |
| 1 | 2.17 / 2.00 / 1.50 / 1.17 | 16.7% / 16.7% / 50.0% / 83.3% | 1.093 / 0.898 / 0.902 / 0.924 |
| 2 | 2.17 / 2.00 / 1.83 / 2.00 | 50.0% / 66.7% / 83.3% / 100.0% | 1.093 / 0.898 / 0.901 / 0.926 |
| 3 | 2.17 / 2.00 / 2.00 / 2.83 | 33.3% / 16.7% / 16.7% / 83.3% | 1.093 / 0.898 / 0.898 / 0.977 |

[Counterfactual steering plot](experiment_results/molecular_reencoding_nsppk/counterfactual_steering.svg)

**Higher-budget final replication.** Each row uses the same 6 source draws per seed from branch 2, initialized once. The four values are initial / embedding-only / +0.08 condition / +0.4 condition.

| Target | Realized branch means | Exact branch fractions | Scaled node RMSE¹ |
| --- | --- | --- | --- |
| 0 | 2.17 / 2.17 / 0.50 / 0.00 | 0.0% / 0.0% / 50.0% / 100.0% | 0.591 / 0.493 / 0.555 / 0.595 |
| 1 | 2.17 / 2.17 / 1.00 / 1.00 | 0.0% / 0.0% / 100.0% / 100.0% | 0.591 / 0.493 / 0.531 / 0.530 |
| 2 | 2.17 / 2.17 / 2.00 / 2.00 | 83.3% / 83.3% / 100.0% / 100.0% | 0.591 / 0.493 / 0.499 / 0.499 |
| 3 | 2.17 / 2.17 / 3.00 / 3.00 | 16.7% / 16.7% / 100.0% / 100.0% | 0.591 / 0.493 / 0.534 / 0.534 |

[Counterfactual steering plot](experiment_results/molecular_reencoding_high_budget/counterfactual_steering.svg)

The unconditioned curve is identical for the counterfactual targets by construction. A stronger branch objective can trade off embedding consistency; this is expected when the requested condition contradicts the frozen proposal. The validity and inventory constraints do not change.

### Varied-inventory generation and size extrapolation

| Domain | Request type | Draws | Valid initial | Exact branches (initial / embed / +cond) | Branch MAE¹ | Novel¹ | Unique¹ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nonaromatic | fixed inventory | 64 | 100.0% | 43.8% / 59.4% / 89.1% | 0.688 / 0.422 / 0.109 | 87.5% / 90.6% / 82.8% | 67.2% / 67.2% / 68.8% |
| Nonaromatic | other varied | 8 | 100.0% | 50.0% / 62.5% / 87.5% | 0.750 / 0.500 / 0.125 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Nonaromatic | other large | 2 | 100.0% | 50.0% / 0.0% / 100.0% | 0.500 / 1.000 / 0.000 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Aromatic-inclusive | fixed inventory | 30 | 100.0% | 40.0% / 36.7% / 76.7% | 0.733 / 0.800 / 0.267 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Aromatic-inclusive | other varied | 3 | 100.0% | 33.3% / 66.7% / 100.0% | 0.667 / 0.333 / 0.000 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Aromatic-inclusive | other large | 1 | 100.0% | 0.0% / 0.0% / 100.0% | 1.000 / 1.000 / 0.000 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Actual NSPPK | fixed inventory | 24 | 100.0% | 25.0% / 33.3% / 58.3% | 0.833 / 0.750 / 0.417 | 87.5% / 91.7% / 91.7% | 95.8% / 95.8% / 95.8% |
| Actual NSPPK | other varied | 6 | 100.0% | 16.7% / 0.0% / 50.0% | 1.000 / 1.000 / 0.500 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Higher-budget final replication | fixed inventory | 96 | 100.0% | 54.2% / 66.7% / 97.9% | 0.531 / 0.333 / 0.021 | 93.8% / 89.6% / 87.5% | 67.7% / 62.5% / 65.6% |
| Higher-budget final replication | other varied | 12 | 100.0% | 66.7% / 91.7% / 91.7% | 0.333 / 0.083 / 0.083 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Higher-budget final replication | other large | 5 | 80.0% | 0.0% / 20.0% / 60.0% | 1.000 / 0.750 / 0.250 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |

Novel means the canonical molecule is absent from training; unique is the number of distinct canonical outputs divided by the number of valid draws across that scenario. Neither is a utility or safety metric. Size-extrapolation requests never have a training graph with the same node count. Larger graphs have a more difficult initialization and search problem; do not confuse meeting inventory constraints with reconstructing a plausible unseen distribution.

### Stricter connectivity generalization and paired recoveries

| Domain | Embedding input | Unseen-connectivity requests | Exact molecule (initial / embed / +cond) |
| --- | --- | --- | --- |
| Nonaromatic | heldout_clean | 15 | 46.7% / 80.0% / 80.0% |
| Nonaromatic | heldout_noisy | 15 | 46.7% / 80.0% / 80.0% |
| Aromatic-inclusive | heldout_clean | 6 | 50.0% / 100.0% / 100.0% |
| Aromatic-inclusive | heldout_noisy | 6 | 33.3% / 83.3% / 83.3% |
| Actual NSPPK | heldout_clean | 5 | 0.0% / 60.0% / 60.0% |
| Actual NSPPK | heldout_noisy | 5 | 20.0% / 20.0% / 20.0% |
| Higher-budget final replication | heldout_clean | 17 | 47.1% / 88.2% / 94.1% |
| Higher-budget final replication | heldout_noisy | 17 | 58.8% / 100.0% / 100.0% |

These requests have no training graph with the same unlabelled connectivity (explicit isomorphism test). The raw paired-delta tables also give how many cases gain or lose exact identity and how many improve or worsen RMSE/branch error. No single illustrative drawing is used to infer a frequency.

### Computation and bounded optimization

| Domain | Task | Requests | Median initialization sec | Median refinement sec (embed / +cond) | Mean evaluated states (embed / +cond) |
| --- | --- | --- | --- | --- | --- |
| Nonaromatic | heldout_clean | 30 | 0.052 | 0.021 / 0.011 | 33.9 / 33.9 |
| Nonaromatic | heldout_noisy | 30 | 0.055 | 0.224 / 0.227 | 122.9 / 123.2 |
| Nonaromatic | heldout_large_clean | 6 | 0.342 | 0.256 / 0.169 | 128.0 / 128.0 |
| Nonaromatic | generated | 64 | 0.067 | 0.238 / 0.180 | 128.0 / 128.0 |
| Aromatic-inclusive | heldout_clean | 12 | 0.084 | 0.026 / 0.023 | 39.6 / 39.6 |
| Aromatic-inclusive | heldout_noisy | 12 | 0.078 | 0.404 / 0.458 | 119.2 / 119.7 |
| Aromatic-inclusive | heldout_large_clean | 2 | 0.193 | 0.340 / 0.761 | 88.5 / 88.5 |
| Aromatic-inclusive | generated | 30 | 0.128 | 0.394 / 0.373 | 128.0 / 128.0 |
| Actual NSPPK | heldout_clean | 10 | 0.173 | 0.416 / 0.276 | 41.0 / 41.0 |
| Actual NSPPK | heldout_noisy | 10 | 0.167 | 0.740 / 0.422 | 64.0 / 64.0 |
| Actual NSPPK | generated | 24 | 0.140 | 0.607 / 0.372 | 64.0 / 64.0 |
| Higher-budget final replication | heldout_clean | 36 | 0.059 | 0.012 / 0.010 | 55.4 / 51.1 |
| Higher-budget final replication | heldout_noisy | 36 | 0.048 | 0.444 / 0.554 | 300.1 / 306.0 |
| Higher-budget final replication | heldout_large_clean | 10 | 0.146 | 0.105 / 0.046 | 149.3 / 149.3 |
| Higher-budget final replication | generated | 96 | 0.049 | 0.422 / 0.450 | 340.7 / 348.2 |

Timings are CPU wall times on a shared machine with other benchmark jobs; they are not dedicated production latency estimates. The search budgets are hard upper bounds on unique evaluated states; the process may finish earlier at zero loss or when no new candidate is available. Screening and batched encodings are distinguished from the graph-evaluation budget.

| Domain | Matched valid draws | Targeted RMSE | Uniform RMSE | Targeted median sec | Uniform median sec |
| --- | --- | --- | --- | --- | --- |
| Nonaromatic | 37 | 0.291 | 0.296 | 0.105 | 0.096 |
| Aromatic-inclusive | 16 | 0.307 | 0.311 | 0.136 | 0.155 |
| Actual NSPPK | 13 | 0.577 | 0.614 | 0.521 | 0.527 |
| Higher-budget final replication | 50 | 0.283 | 0.284 | 0.302 | 0.380 |

The uniform-move ablation uses a prespecified quarter of the non-counterfactual requests with the same graph-evaluation budget. It is a search-heuristic comparison, not a different proposal model.

**Actual NSPPK cache:** 9 matched valid draws. Mean physical encoder inputs 55.3 without cache versus 37.1 with exact typed-isomorphism caching. Median refinement seconds 0.518 versus 0.506. Canonical-molecule agreement 100.0%; maximum absolute final objective difference 0. Caching is exact graph-isomorphism memoization inside one search, with the same group-preserving atom labels and bond types.

### Independent result validation and archived evidence

- **Nonaromatic:** 668 measured rows, 194 paired requests, 655 valid method-output rows and 210 distinct valid canonical molecules. [Configuration](experiment_results/molecular_reencoding/configuration.json), [data distribution](experiment_results/molecular_reencoding/data_distribution.json), [raw rows](experiment_results/molecular_reencoding/paired_results.csv), [summary](experiment_results/molecular_reencoding/summary.csv), [per-seed summary](experiment_results/molecular_reencoding/per_seed_summary.csv), [paired deltas](experiment_results/molecular_reencoding/paired_deltas.csv), [validation](experiment_results/molecular_reencoding/validation.json).

- **Aromatic-inclusive:** 322 measured rows, 92 paired requests, 322 valid method-output rows and 144 distinct valid canonical molecules. [Configuration](experiment_results/molecular_reencoding_aromatic/configuration.json), [data distribution](experiment_results/molecular_reencoding_aromatic/data_distribution.json), [raw rows](experiment_results/molecular_reencoding_aromatic/paired_results.csv), [summary](experiment_results/molecular_reencoding_aromatic/summary.csv), [per-seed summary](experiment_results/molecular_reencoding_aromatic/per_seed_summary.csv), [paired deltas](experiment_results/molecular_reencoding_aromatic/paired_deltas.csv), [validation](experiment_results/molecular_reencoding_aromatic/validation.json).

- **Actual NSPPK:** 270 measured rows, 74 paired requests, 262 valid method-output rows and 110 distinct valid canonical molecules. [Configuration](experiment_results/molecular_reencoding_nsppk/configuration.json), [data distribution](experiment_results/molecular_reencoding_nsppk/data_distribution.json), [raw rows](experiment_results/molecular_reencoding_nsppk/paired_results.csv), [summary](experiment_results/molecular_reencoding_nsppk/summary.csv), [per-seed summary](experiment_results/molecular_reencoding_nsppk/per_seed_summary.csv), [paired deltas](experiment_results/molecular_reencoding_nsppk/paired_deltas.csv), [validation](experiment_results/molecular_reencoding_nsppk/validation.json).

- **Higher-budget final replication:** 763 measured rows, 229 paired requests, 755 valid method-output rows and 264 distinct valid canonical molecules. [Configuration](experiment_results/molecular_reencoding_high_budget/configuration.json), [data distribution](experiment_results/molecular_reencoding_high_budget/data_distribution.json), [raw rows](experiment_results/molecular_reencoding_high_budget/paired_results.csv), [summary](experiment_results/molecular_reencoding_high_budget/summary.csv), [per-seed summary](experiment_results/molecular_reencoding_high_budget/per_seed_summary.csv), [paired deltas](experiment_results/molecular_reencoding_high_budget/paired_deltas.csv), [validation](experiment_results/molecular_reencoding_high_budget/validation.json).

The result validator independently parses every reported valid canonical SMILES, checks atom inventory, connectivity and actual branch counts, checks nonaromatic bond counts and that no valid initialization was invalidated, verifies one-to-one paired draws, complete branch/seed grids, fixed counterfactual initial and unconditioned outputs, monotonic objective and evaluation budget. The runner additionally validates the raw bond matrix for every accepted output. Eight optional chemistry tests cover round-trip conversion, valence rejection, encoder equivariance and batching, typed initialization, constrained correction, aromatic Kekulé representation, the public NetworkX adapter, and actual NodeNSPPK label sensitivity/cache equivalence.

## How to reproduce

From the repository root, install the usual NodeField dependencies, RDKit, matplotlib, pandas and notebook support. To reproduce the actual molecular encoder sensitivity, install NSPPK too (the experiment used the repository revision recorded by file hash).

```bash
python src/conditional_node_field_graph_generator/experiments/run_molecular_reencoding.py --seeds 73 109 --steps 800 --heldout 15 --draws 8 --budget 128 --large-holdout 3 --output artifact/molecular_reencoding
python src/conditional_node_field_graph_generator/experiments/plot_molecular_reencoding.py --output artifact/molecular_reencoding
python src/conditional_node_field_graph_generator/experiments/run_molecular_reencoding.py --allow-aromatic --seeds 73 --steps 800 --heldout 12 --draws 6 --budget 128 --large-holdout 2 --output artifact/molecular_reencoding_aromatic
python src/conditional_node_field_graph_generator/experiments/plot_molecular_reencoding.py --output artifact/molecular_reencoding_aromatic
python src/conditional_node_field_graph_generator/experiments/run_molecular_reencoding.py --encoder nsppk --seeds 41 73 --steps 500 --heldout 5 --draws 3 --budget 64 --large-holdout 0 --output artifact/molecular_reencoding_nsppk
python src/conditional_node_field_graph_generator/experiments/plot_molecular_reencoding.py --output artifact/molecular_reencoding_nsppk
python src/conditional_node_field_graph_generator/experiments/run_molecular_reencoding.py --seeds 41 --output artifact/molecular_reencoding_high_budget
python src/conditional_node_field_graph_generator/experiments/plot_molecular_reencoding.py --output artifact/molecular_reencoding_high_budget
```

`--quick` is a small end-to-end smoke run, not the full evidence grid. The checked-in notebook defaults to loading the measured result files and can rerun the training/optimization in a separate artifact directory.

The saved figures show actual RDKit molecule drawings: class examples and fixed-order paired initial/reconstructed outputs. Missing/failed structures are shown explicitly. The per-draw CSVs record initial/final canonical SMILES, requested branch counts, validity/inventory checks, similarity where applicable, embedding error, evaluation counts, and separate initialization/refinement times. Tables include every draw. Conditional means and similarity/error are computed on valid molecules, whereas feasibility and exact recovery/branch fractions count failed draws as failures.

## Limits

- This benchmark is restricted to small neutral connected simple C/N/O/F heavy-atom graphs, with an explicitly larger size-extrapolation cohort. It does not establish a universal molecular generator.
- RDKit sanitization under this representation is a necessary structural validity check, not evidence of stability, synthetic accessibility, pharmacological activity, toxicity, or safety.
- Chemistry feasibility is provided by an explicit callback, not inferred by the generic graph optimizer. A user with another domain or richer molecular representation must specify the corresponding constraints and labels.
- The hard atom/bond inventory is supplied by the experiment. Exact satisfaction of those conditions alone is not a demonstration of learned conditioning. The branch sweep and the fixed-embedding intervention probe the separate soft property.
- Molecular graph identity and nearest-embedding fidelity are different: feature collisions and approximate searches can produce another valid molecule. For generated draws there is no single correct target molecule.
- The held-out graphs come from the same public sample; this is not a prospective chemical-discovery benchmark. The strict connectivity cohort and size holdout help assess generalization but do not replace a scaffold-disjoint external test set.
