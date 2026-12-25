# Conditional mixture proposals: experimental results (23 December 2026)

[Notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/03_conditional_mixture_proposals.ipynb) ·
[Architecture and API](CONDITIONAL_MIXTURE_PROPOSALS.md) ·
[Raw per-seed tables](conditional_mixture_proposals)

## Main result

The change is not another auxiliary loss. It learns a conditional probability distribution for the **next node given the graph condition and previously sampled nodes**. The first test removes the graph decoder. Randomly ordered six-node sets come from two orientations (revealed condition), two possible latent families per orientation (not revealed), and exactly three points near each opposite endpoint. Within-mode standard deviation is 0.05; family radii are 0.85 and 1.20. Individual marginals are ambiguous, but an observed node identifies the family.

Both mixture methods use the same 12-component trainable Gaussian dictionary and one-layer, width-32 context Transformer. Each receives the same training sets, 1,200 Adam steps, batch size 64, component initialization only from training data, and paired generation seeds. The independent model learns with an empty visible set. The sequential model learns with random visible prefixes; no-feedback uses **the same fitted sequential weights** but hides preceding draws at generation.

The score comparison uses the repository's stationary scalar-energy module and denoising score objective, with a fixed Gaussian noise scale of 0.15 and no structural heads used for this toy. Raw input LayerNorm is disabled to preserve magnitude and direction in two dimensions. It uses 1,200 Adam steps, width 32, one layer, refinement step size 0.005 and no Langevin noise. The *same fitted score field* is used in all random-init and warm-start arms. Training budget between proposal and score is not parameter- or FLOP-matched; the warm-start model has both modules.

Five paired seeds (11, 29, 47, 61, 83) at each training size (32 and 256 graphs/sets), generating 1,000 sets per fitted method. Valid means correct condition, one family, correct 3:3 count and all six points within 0.15 of their true centers. TV is total variation averaged across conditions, with an explicit failure bin. Ideal independent draws with exactly uniform four-category marginals have only `2 * choose(6,3) / 4^6 = 0.98%` probability of meeting the family and count constraints before jitter is considered.

### 32 training sets

| Method | Valid sets ↑ | Individual-node support ↑ | Set TV ↓ |
|---|---:|---:|---:|
| Independent mixture | 1.7% | 98.8% | 0.983 |
| Sequential model, feedback disabled | 2.5% | 98.8% | 0.975 |
| Sequential mixture | 92.2% | 98.8% | 0.141 |
| Random-start score, 10 steps | 0.4% | 21.0% | 0.996 |
| Random-start score, 60 steps | 37.1% | 90.0% | 0.629 |
| Independent mixture + 60 score steps | 41.2% | 91.3% | 0.588 |
| Sequential mixture + 10 score steps | 99.1% | 99.9% | 0.100 |
| Sequential mixture + 60 score steps | 99.3% | 100.0% | 0.099 |

### 256 training sets

| Method | Valid sets ↑ | Individual-node support ↑ | Set TV ↓ |
|---|---:|---:|---:|
| Independent mixture | 1.2% | 98.9% | 0.988 |
| Sequential model, feedback disabled | 1.0% | 98.9% | 0.990 |
| Sequential mixture | 93.0% | 98.9% | 0.085 |
| Random-start score, 10 steps | 0.5% | 21.0% | 0.995 |
| Random-start score, 60 steps | 37.0% | 91.0% | 0.630 |
| Independent mixture + 60 score steps | 48.8% | 96.0% | 0.512 |
| Sequential mixture + 10 score steps | 99.1% | 99.9% | 0.047 |
| Sequential mixture + 60 score steps | 99.3% | 100.0% | 0.046 |

Sequential vs independent improves valid-set fraction on **10/10 paired fits** (mean +91.2 percentage points). Warm-start vs the same score-only field improves on **10/10** (mean +62.0 points). These are training-run pairs, not independent generated points. The small number of seeds does not establish universal significance.

| Training sets | Condition correct, sequential | One known node: no feedback | One known node: sequential |
|---:|---:|---:|---:|
| 32 | 99.5% | 31.4% | 91.2% |
| 256 | 99.7% | 29.8% | 92.9% |

In completion, one real held-out node is provided to both arms; it remains unchanged. Both arms use the same sequentially trained model. Feeding back the newly sampled nodes dramatically improves balance beyond merely supplying the first observation.

## Distribution fidelity, not only validity

On three **fresh** paired seeds (101, 103, 107) at 32 training sets, additionally measured the marginal sliced W1 and the sliced distance between permutation-invariant sorted-projection set representations. These are empirical distribution distances, not exact multivariate Wasserstein distances. The reference uses fresh true sets. RMSE is the per-coordinate error around the nearest correct center among supported nodes, so lower is not automatically better; the true jitter is about 0.05.

| Method | Valid sets ↑ | Set-projection W1 ↓ | Node sliced W1 ↓ | Supported coordinate RMSE |
|---|---:|---:|---:|---:|
| Independent | 2.7% | 0.329 | 0.097 | 0.049 |
| Sequential | 90.0% | 0.066 | 0.071 | 0.049 |
| Score, 60 steps | 35.2% | 0.270 | 0.101 | 0.044 |
| Sequential + 10 score steps | 98.4% | 0.086 | 0.091 | 0.020 |
| Sequential + 60 score steps | 99.1% | 0.090 | 0.096 | 0.020 |
| True reference | 93.8% | 0.007 | 0.007 | 0.049 |

The direct sequential model retains near-true within-mode spread (0.049 vs reference 0.049); deterministic refinement contracts that spread (0.020 after 10 steps). Strict valid-set recovery can exceed the true reference because the reference itself occasionally lies outside a 3-sigma radius. Thus validity alone would overstate improvement. The geometry experiment also measures held-out conditional NLL; compare it only within this corrected evaluation.

## Variable-sized conditional sets

Train one model on 128 sets of each size (4, 6, 8), with explicit padding/presence masks and observed/total counts. Test all three sizes plus an unseen size 10. Three paired data/training seeds, 1,000 sets per size/seed. The true support rate drops with the number of nodes (all must lie within the 3-sigma radius), so count and family consistency are shown separately.

| Nodes | Seen in training? | Valid sets ↑ | Count balance ↑ | Family consistency ↑ |
|---:|---|---:|---:|---:|
| 4 | yes | 95.4% | 99.7% | 99.6% |
| 6 | yes | 92.9% | 99.3% | 99.5% |
| 8 | yes | 90.4% | 99.2% | 99.3% |
| 10 | no | 87.6% | 98.6% | 99.2% |

## Actual NodeField graph bridge

As a secondary diagnostic, reuse the original balanced 3-cycle/7-cycle graph experiment: 200 connected unicyclic eight-node graphs per seed, 3 seeds (11, 29, 47), 120 requested graphs per method per seed. LocalStructureEmbedding uses fixed rooted structural counts. The graph condition contains only the common size and a constant, hiding the cycle family. Fit the ordinary 2-layer/width-32 field and structural heads for 30 epochs, then fit a separate proposal module with 48 Gaussian prototypes, width 48, two layers, 1,500 optimization steps, minimum scaled SD .005. The production field is unchanged, including its LayerNorm, noise and decoder. Test direct proposals (zero field steps) and the same proposal followed by 10 or 60 normal refinement steps, plus the normal random-start 100-step score baseline.

The predecoder signature probe requires all eight nodes' degree, triangle and 2-core coordinates within 0.25 of integers, degree sum 16, and core/triangle counts consistent with a 3- or 7-cycle. This is deliberately strict and **not** proof of graph realizability. The graph output metric uses the actual ILP/edge heads, with all requested graphs counted. A true-adjacency/degree control checks the decoder wiring.

| Method | Predecoder motif signature ↑ | Predecoder 7-cycle signature | Decoded target-family support ↑ | Decoded 7-cycle fraction | Decoded TV ↓ |
|---|---:|---:|---:|---:|---:|
| Normal score sampler | 0.0% | 0.0% | 76.9% | 3.6% | 0.464 |
| Direct sequential proposal | 66.9% | 56.4% | 84.2% | 40.8% | 0.239 |
| Proposal + 10 normal field steps | 1.1% | 1.1% | 63.1% | 6.7% | 0.433 |
| Proposal + 60 normal field steps | 0.0% | 0.0% | 60.3% | 8.6% | 0.422 |
| True adjacency/degree control | 100.0% | 45.0% | 100.0% | 45.0% | 0.050 |

| Seed | Baseline decoded 7-cycle | Proposal decoded 7-cycle | Baseline TV | Proposal TV |
|---:|---:|---:|---:|---:|
| 11 | 0.8% | 7.5% | 0.492 | 0.425 |
| 29 | 5.0% | 63.3% | 0.450 | 0.192 |
| 47 | 5.0% | 51.7% | 0.450 | 0.100 |

The raw embedding signature and final graph can differ, which separates the proposal problem from the edge-head/decoder problem. The true adjacency and degree control supplies actual target structure and is not a learned baseline. Its first 20 graphs per seed need not be exactly balanced, so its TV against the 50:50 population is sampling-dependent. The direct proposals recover both families more evenly; the mean number of distinct accepted isomorphism classes is also recorded in the CSV. The 7-cycle family has only one unlabeled eight-node shape, whereas the 3-cycle family has many, so a raw unique count is not interchangeable with balanced family recovery.

## Exhaustive small-graph reconstruction diagnostic

For eight-node connected unicyclic graphs there are 89 graph shapes up to isomorphism (44 with cycle length 3, 28 with length 4, 10 with length 5, 5 with length 6, 1 with length 7 and 1 with length 8). Enumerate all of them, encode their structural features, and choose the graph minimizing the squared feature discrepancy under optimal node assignment. The scaler is fitted on training graphs only. The catalogue does **not** restrict candidates to the target two families. This uses the known graph size/edge count and connectedness and is intentionally non-scalable. It tests whether the generated node embeddings themselves contain motif information, not whether the existing ILP can recover it.

Three paired seeds, 200 training graphs and 120 outputs per method per seed, same independent/sequential architecture and budget.

| Embeddings | Predecoder motif signature ↑ | Decoded target support ↑ | Decoded 7-cycle fraction | Decoded TV ↓ |
|---|---:|---:|---:|---:|
| True embeddings | 100.0% | 100.0% | 50.0% | 0.000 |
| Independent mixture | 0.0% | 26.4% | 9.7% | 0.736 |
| Sequential mixture | 66.9% | 99.4% | 54.7% | 0.053 |

## Exploratory gentle refinement

One additional seed (11), same graph data/training budget, direct proposal vs 2 or 10 steps at step size 0.001 and no Langevin noise. This is a small exploratory check, not a tuned cross-seed result.

| Method | Predecoder motif signature ↑ | Decoded target support ↑ | Decoded 7-cycle fraction | Decoded TV ↓ |
|---|---:|---:|---:|---:|
| Direct proposal | 65.8% | 66.7% | 7.5% | 0.425 |
| Gentle 2 steps | 65.8% | 67.5% | 7.5% | 0.425 |
| Gentle 10 steps | 65.0% | 68.3% | 7.5% | 0.425 |

## Interpretation and recommendation

The sequential conditional distribution is the useful change: the model learns which nodes belong together, not just which individual embeddings are plausible. The masked-prefix experiment tests exactly that. Treat the learned mixture as the proposal generator, and **do not make refinement mandatory**. The simple continuous toy benefits from a small number of score steps for strict support, but distribution fidelity and discrete graph embedding signatures do not necessarily improve when the score field is applied.

Keep the existing field/decoder as an optional second stage. The graph bridge and catalogue check motivate investigating a decoder that uses the proposed embeddings' structural constraints, instead of assuming correct degree and edge-head values are sufficient. Next validate on different graph families, true NSPPK or other continuous embeddings, larger counts, and more varied conditioning. The current prototype dictionary is deliberately finite; local covariance, shared latent factors and more scalable sequential context are promising research directions. These results do not prove general graph generation superiority.

## Verification

Environment: Python 3.12.16, CPU PyTorch 2.7.1, NumPy/SciPy, Lightning 2.5.2, PuLP 3.3.2. Test and training data are synthetic and generated from fixed seeds. All requested runs contribute to the tables. No existing model weights or default sampler settings were changed.

The selected final regression suite gave **280 passed, 1 skipped, 7 failed**. All seven failures were reproduced on the unchanged parent commit in the same environment; they concern existing stream/pipeline behavior and the missing optional graphicalizer. One additional test module (batches/Lightning utilities) could not be collected because the optional abstractgraph ecosystem package is unavailable in this environment. The 13 new proposal tests and five earlier mixture tests all passed. Tests cover hidden-target leakage, permutation invariance, normalized mixture likelihood, padding/counts, feedback, reproducibility and state-dict reload, scaler mismatch, warm-start/head integration, refinement overrides, and catalogue reconstruction.

The default notebook's code cells completed in sequence on CPU, and the full experiments were run through the same imported helper functions. The actual graph facade was also exercised after the final changes: train a small score model, train a separate proposal, save/reload its configuration and state dictionary, decode direct proposals and gently refined proposals with the existing ILP. A Jupyter kernel UI and MPS/GPU execution were not verified here. All notebook outputs remain cleared in Git; the measured results are the accompanying CSV files.
