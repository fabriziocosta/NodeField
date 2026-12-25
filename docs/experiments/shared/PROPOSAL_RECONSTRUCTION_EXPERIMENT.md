# Reconstructing graphs from conditional sequential mixture proposals

![Family support and distribution TV for the three paired experiments](proposal_reconstruction/decoder_comparison.svg)

**Main finding:** re-encoding a graph after decoding it is the most effective
way to retain structural information already present in the direct mixture
proposals.

| Test | Existing decoder | Graph-space consistency | Distribution TV, before → after |
|---|---:|---:|---:|
| Original 8-node task | 84.2% | **99.4%** | 0.239 → 0.075 |
| Diverse 10-node task | 84.2% | **97.8%** | 0.442 → 0.189 |
| Unseen 9-node size (exact-count baseline) | 78.3% | **95.6%** | 0.456 → 0.361 |

The local feature-only search reaches the exhaustive minimum embedding error
on **360 out of 360** original proposal samples. The unseen-size generator still
under-represents the long-cycle mode. Neither experiment changes the proposal
architecture or applies score-field refinement.

The graph-space bar uses feature-only assignment in the original and diverse tests, and assignment with an edge likelihood prior in the unseen-size test.

## Question

The previous [conditional mixture experiment](../artificial/CONDITIONAL_MIXTURE_PROPOSALS_EXPERIMENT.md)
showed that a sequential proposal distribution preserved graph family much
better than independent node sampling or score-field sampling. An exhaustive
tiny-graph embedding-assignment diagnostic recovered 99.4% target-family
support, whereas the normal decoder recovered 84.2%. That suggested a
reconstruction problem, not an absence of structural information.

Here we hold the proposal samples fixed and ask:

1. Do errors come from degree prediction, edge prediction, or the adjacency
   solver?
2. Can a small standalone, permutation-equivariant topology head reconstruct
   observed graph/embedding pairs more reliably? Does training it with
   proposal-calibrated numerical noise improve the result?
3. Can constrained graph-space search restore embedding consistency without
   being given the true graph or the target graph family?
4. Does replacing hard point-degree targets with the full predicted categorical
   degree distribution help the solver?
5. Does the improvement hold on a more diverse conditional distribution and
   when the size condition is not observed during training?

## Protocol

The tests use the actual NodeField graph encoder interface, fitted field,
conditional sequential mixture and graph decoder. A deterministic rooted
feature map supplies each node's degree, triangle count, 2-core membership,
leaf/branching neighbor counts and distance histogram (12 dimensions).
The variable-size test uses the same feature coordinates. The feature map
is intentionally interpretable so that reconstruction errors can be
localized. The optional graph re-encoding search uses exactly those same
features (a vectorized implementation was checked against the NetworkX
feature map on all training and test graphs). It is independent of the
target motif categories. The general wrapper instead calls the fitted
user-provided node encoder; the wrapper is also independently tested.

- **Original:** 8 nodes/8 edges, connected; hidden family is a 3-cycle or a
  7-cycle, equally likely, with random tree attachments. Three paired seeds
  (11, 29, 47), 200 training graphs and 120 generated graphs per seed.
- **Diverse:** 10 nodes, either 10 or 11 edges (equally likely and revealed
  as graph-level conditioning); six target unicyclic families, cycle lengths
  3–8, and two target bicyclic families, 10-cycles with a chord spanning 2
  or 4 steps. The latter are tested by graph isomorphism, not merely triangle
  count. Three paired seeds (101, 103, 107), 240 training graphs and 120
  generated graphs per seed. No target motif ID enters the global condition.
- **Unseen size:** train on 100 eight-node and 100 ten-node graphs, both
  with hidden 3-cycle and (n-1)-cycle modes; test at nine nodes, including
  an eight-cycle mode which never appears in training. Three seeds
  (211, 223, 227), 60 requested graphs per seed plus a separate proposal-space
  probe with 300 draws per size.

In all cases node iteration order is randomized independently. The global
vector is constant except the explicit node/edge counts that NodeField appends.
Training uses a 32-wide, two-layer stationary field for 30 epochs and a
48-component, 48-wide, two-layer conditional mixture for 1500 steps.
The new topology heads use width 48, two layers, four attention heads,
800 AdamW steps, batch size 32, learning rate 0.002; clean and robust
arms use matching initial weights and minibatch seeds. Robust noise is
derived only from independent proposal draws on training graph conditions
(per-coordinate winsorized nearest-node RMS, clipped to [0.005, 0.10],
probability 0.75 per training graph). Clean held-out perturbations use
a separate fixed RNG. The topology heads do not update the mixture or field.

All generated-proposal decoder arms receive identical proposal samples
with zero score-field refinement. The original decoder uses the default
soft edge count; the exact-count control and new decoder heads impose
the supplied edge count exactly, with connectedness. The soft-degree
control reduces the old high point-deviation penalty from 1e6 to 2.
The categorical alternative uses degree log-probabilities directly
(weight 1), alongside the existing edge log-odds objective. The
consistency search explores single-edge relocations and two-edge swaps,
scoring re-encoded embeddings, optionally allowing unlabeled vertex
assignment, with beam width 2 and 1500 candidate evaluations for the
8-node task, 2500 for the diverse task, and 1800 for the unseen-size task;
all have at most 12 search iterations. Edge log-odds weight is 0.01 unless
explicitly ablated. No target adjacency or motif restriction is passed
to a generated-proposal decoder. No retries discard bad outputs.

**Metrics.** Target support is the fraction of all requested samples in
the specified conditional graph families. Total variation (TV) compares
the empirical distribution across all target/off-target/invalid categories
to the known balanced generating distribution (lower is better). The
diverse experiment also reports separate TV for 10 and 11 edges.
Clean-embedding diagnostics measure degree accuracy, pairwise edge AUC,
exact labeled adjacency, and (for new heads) graph isomorphism separately.
Mean re-embedding RMSE is measured in the same fitted scaled coordinates.
A high family support alone is insufficient: mapping all samples to just
one target family can score well on support and poorly on distribution.

The notebook [runs these experiments or loads recorded results](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/04_proposal_reconstruction.ipynb).
All per-seed rows and configuration metadata are in
[experiments/proposal_reconstruction](proposal_reconstruction).
The benchmark is a small controlled demonstration, not an evaluation of
the real NSPPK vectorizer, molecular feasibility, or large graphs.

## Result 1: the original task

With actual held-out node embeddings, replacing the predicted degree by the true
degree restored all target families, while replacing only edges was less
effective. Supplying both to the same solver recovered the exact adjacency in
every sample. This isolates reconstruction head errors rather than a solver
failure at correct inputs.

| Method | Family support | Distribution TV | Degree accuracy | Edge AUC | Exact labeled adjacency |
|---|---:|---:|---:|---:|---:|
| Existing heads | 88.6% | 0.156 | 93.8% | 0.912 | 31.4% |
| True degrees, existing edge head | 100.0% | 0.000 | 100.0% | 0.912 | 43.3% |
| Existing degree head, true edges | 91.1% | 0.108 | 93.8% | 1.000 | 68.1% |
| True degrees and edges | 100.0% | 0.000 | 100.0% | 1.000 | 100.0% |
| Separate clean head | 99.7% | 0.003 | 99.9% | 0.981 | 54.2% |
| Noise-trained head | 100.0% | 0.000 | 99.9% | 0.981 | 54.2% |

The separately learned decoder reconstructs the true unlabeled graph
(up to isomorphism) in 98.6% of clean examples without augmentation and
99.2% with augmentation. On the deliberately perturbed real embeddings these
rates are 98.6% and 99.4%. This is more meaningful than exact labeled adjacency
when nodes are structurally interchangeable.

### Generated graphs (360 fixed proposal samples per method)

| Method | Family support | Distribution TV | Embedding RMSE |
|---|---:|---:|---:|
| Existing decoder, soft count | 84.2% | 0.239 | 0.163 |
| Existing decoder, exact count | 87.5% | 0.211 | 0.163 |
| Existing decoder, soft degree | 87.2% | 0.214 | 0.164 |
| Separate clean decoder | 95.6% | 0.106 | 0.119 |
| Noise-trained decoder | 96.4% | 0.100 | 0.118 |
| New degree, old edge head | 96.9% | 0.094 | 0.113 |
| Old degree, new edge head | 89.2% | 0.211 | 0.166 |
| Noise-trained, soft degree | 95.3% | 0.097 | 0.137 |
| Categorical degree likelihood | 96.7% | 0.100 | 0.116 |
| Existing heads + consistency | 99.4% | 0.075 | 0.084 |
| Noise-trained + consistency | 99.4% | 0.075 | 0.086 |
| Noise-trained + assignment consistency | 99.2% | 0.078 | 0.086 |
| Soft degree + assignment consistency | 99.2% | 0.078 | 0.086 |
| Assignment consistency, feature loss only | 99.4% | 0.075 | 0.083 |
| Degree likelihood + assignment consistency | 99.2% | 0.078 | 0.086 |
| Exhaustive same-draw catalogue oracle | 99.4% | 0.075 | 0.083 |

The new learned head alone is a useful cheap improvement: 96.4% support versus
84.2% previously, or 87.5% when the previous decoder is given exact edge counts.
The head swap corroborates the diagnostic: replacing degrees alone improves
the existing exact-count decoder to 96.9%, while replacing edges alone gives 89.2%.
Noise augmentation provides a modest improvement over training on clean
vectors (95.6% versus 96.4%); it is not the main gain.

Graph-space re-encoding is the bigger improvement. Even the original heads
followed by consistency recover 99.4% of target families. The separately trained
heads provide a better initialization and a useful direct alternative when
optimization is too expensive. In this tiny task, the feature-only assignment
search recovers the same per-seed distribution and mean embedding MSE as
exhaustively checking all 89 connected unicyclic 8-node shapes. The catalogue reference
uses the *same generated nodes*, not another proposal fit. It is not available
to the local search. A second paired verification compared the objective
per generated set: the feature-only local search reached the exhaustive
minimum on **all 360/360 samples**, with maximum absolute loss gap
1.1e-17 and mean 466 evaluated candidates. This is a verified tiny-graph
result, not a general optimality theorem or speed comparison: this particular
tiny catalogue has only 89 unlabeled shapes and is itself extremely fast.

This is a strong reconstruction result, but it does not make the proposal's
sampled family frequencies magically uniform.

The categorical degree objective improves direct recovery only slightly here
(96.7% versus 96.4%); the consistency search is much more important. Retaining
uncertainty is a useful optional mechanism when the predicted degree is
ambiguous, rather than a reason to discard the excellent point-degree result.


## Result 2: more diverse conditional graphs

The original degree diagnosis is not universal. For genuinely observed
embeddings in the diverse task, substituting true **edges** brings distribution
TV down from 0.406 to 0.028, while substituting true degrees alone barely
changes TV (0.394). The model originally decodes every 11-edge result as the
triangle-containing chorded cycle or an off-target graph, despite the non-triangle
mode being equally likely. The learned edge scores are a major bottleneck here.

| Method | Family support | Distribution TV | Degree accuracy | Edge AUC | Exact labeled adjacency |
|---|---:|---:|---:|---:|---:|
| Existing heads | 91.7% | 0.406 | 96.2% | 0.861 | 4.4% |
| True degrees, existing edge head | 91.7% | 0.394 | 100.0% | 0.861 | 6.4% |
| Existing degree head, true edges | 100.0% | 0.028 | 96.2% | 1.000 | 80.8% |
| True degrees and edges | 100.0% | 0.000 | 100.0% | 1.000 | 100.0% |
| Separate clean head | 89.7% | 0.228 | 99.8% | 0.950 | 32.5% |
| Noise-trained head | 90.0% | 0.231 | 99.9% | 0.950 | 31.9% |

The same 360 generated proposal draws per method give:

| Method | Family support | Distribution TV | Embedding RMSE | TV: 10 edges | TV: 11 edges |
|---|---:|---:|---:|---:|---:|
| Existing decoder, soft count | 84.2% | 0.442 | 0.185 | 0.383 | 0.500 |
| Existing decoder, exact count | 86.1% | 0.442 | 0.186 | 0.383 | 0.500 |
| Existing decoder, soft degree | 86.1% | 0.444 | 0.187 | 0.389 | 0.500 |
| Separate clean decoder | 89.4% | 0.425 | 0.174 | 0.389 | 0.461 |
| Noise-trained decoder | 86.7% | 0.431 | 0.171 | 0.383 | 0.478 |
| New degree, old edge head | 89.2% | 0.458 | 0.178 | 0.417 | 0.500 |
| Old degree, new edge head | 83.6% | 0.417 | 0.180 | 0.356 | 0.478 |
| Noise-trained, soft degree | 82.8% | 0.456 | 0.191 | 0.433 | 0.478 |
| Categorical degree likelihood | 86.9% | 0.400 | 0.168 | 0.322 | 0.478 |
| Existing heads + consistency | 97.5% | 0.192 | 0.087 | 0.211 | 0.172 |
| Noise-trained + consistency | 97.2% | 0.194 | 0.088 | 0.211 | 0.178 |
| Noise-trained + assignment consistency | 97.5% | 0.192 | 0.087 | 0.211 | 0.172 |
| Soft degree + assignment consistency | 97.5% | 0.192 | 0.086 | 0.211 | 0.172 |
| Assignment consistency, feature loss only | 97.8% | 0.189 | 0.085 | 0.211 | 0.167 |
| Degree likelihood + assignment consistency | 97.5% | 0.192 | 0.087 | 0.211 | 0.172 |

The predecoder motif probe also explains why the diverse task is harder. For
10-edge proposals only 19.4% meet the strict degree/triangle/core signature
and only 25.6% have the exact rounded degree sum. For 11-edge proposals the
corresponding rates are 89.4% and 93.9%. In the latter group, 36.7% of the
generated node sets have zero rounded triangle memberships, despite the old
decoder recovering **none** of the exact no-triangle target graphs. The probe
is not proof of graph realizability: it measures simple necessary structural
signatures in the proposal coordinates. It is never used to choose edges.

The noise-trained head by itself is not a universal improvement: on diverse
generated graphs the clean head gives 89.4% support, whereas the noise-trained
head gives 86.7%. The categorical degree objective slightly improves TV
relative to the noise-trained point-degree head (0.400 versus 0.431), but
neither approach solves the harder edge reconstruction problem by itself.

Structural consistency does: the noise-trained decoder with assignment
consistency raises support from 84.2% to 97.5% and lowers TV from 0.442 to
0.192. The category that the original decoder completely lost (the 11-edge
no-triangle chorded cycle) now appears in 17.8% of all outputs, or 35.6% of
the 11-edge conditional outputs, close to the available 36.7% rounded
triangle-free proposal mass. This is distinct from forcing the desired 50%
conditional mass, which was not provided to the decoder. The feature-only
assignment variant does slightly better again: 97.8% family support and
0.189 TV. For the new tests the substantial gain is the graph-space
re-encoding objective, not a universally improved learned edge head.


## Result 3: conditioning at an unseen size

Training graphs have eight or ten nodes. Test graphs have nine nodes, including
a previously unseen eight-cycle family. This is size interpolation in the
condition, and is deliberately a harder generator test.

| Method | Family support | Distribution TV | Long cycle frequency |
|---|---:|---:|---:|
| Existing decoder, exact count | 78.3% | 0.456 | 4.4% |
| Noise-trained decoder | 82.8% | 0.417 | 8.3% |
| Noise-trained + assignment consistency | 95.6% | 0.361 | 13.9% |

Both old and new decoders reconstruct the correct family for 100% of genuine
held-out nine-node embeddings, though the new head has substantially better
degree/edge prediction accuracy. On actual proposals, consistency increases family support
from 78.3% to 95.6%, with exact node/edge counts and connectivity. However, the
desired 50% long-cycle frequency is still far from achieved.

The separate 900-proposal-per-size probe exposes the generator problem:

| Method | Strict motif signature | Short signature | Long signature | Correct degree sum |
|---|---:|---:|---:|---:|
| Eight (seen) | 43.0% | 13.8% | 29.2% | 51.6% |
| Nine (held out) | 22.6% | 10.8% | 11.8% | 34.4% |
| Ten (seen) | 42.0% | 3.9% | 38.1% | 52.0% |

At the unseen size, only 14.3% of proposal sets have eight rounded core
vertices (the expected property of the long family). The re-encoding decoder
recovers a similar long-family frequency, rather than inventing unsupported
modes. This indicates that the next issue lies in the proposal distribution and
its count conditioning, not just in reconstructing an existing embedding set.


## Conclusion and recommendation

The strongest consistent finding is **reconstruction in graph space using
re-encoding consistency**. The original direct decoder frequently lost
information already present in the proposal. Exact graph counts and
separate topology prediction help, but fixing the graph itself using
embedding mismatch brings the substantial additional gain on both
synthetic distributions. The best feature-only assignment search reaches
the paired exhaustive original reference; it also improves the diverse
conditional distribution without a catalogue. Use a learned topology head
for faster direct initialization, and refine only where the additional
encoding cost is justified. The categorical degree objective is optional;
we did not find a decisive advantage over point degrees plus the graph-space
search. Noise augmentation is similarly an option, not a universally
superior training recipe.

The unseen-size probe identifies a different next problem: improve the
**conditional proposal distribution**, rather than making the decoder
hallucinate missing modes. A possible next experiment is to sample a
shared graph-level latent mixture variable once per graph and condition
every sequential node proposal on it, with size-normalized context counts.
Test interpolation in graph size and condition on a distinct validation grid.

The new public APIs and constraints are documented in
[PROPOSAL_RECONSTRUCTION.md](PROPOSAL_RECONSTRUCTION.md).
The ordinary NodeField generation path is unchanged. The graph-space
search is bounded and only for simple graphs with homogeneous edge
attributes; node assignment requires homogeneous node attributes too.
A real NSPPK/attributed-graph and scalability benchmark is still needed.

## Verification

- All 8 new reconstruction tests passed, including the actual graph
  facade, categorical degree ILP, permutation training/masking, re-encoding
  budget and monotonic loss, degree/edge-count constraints, and a
  nonconstant graph-conditioning test (a requested triangle property can
  steer graph reconstruction).
- All 13 maintained conditional-mixture tests also passed. Broader selected
  suite: 360 passed, one skipped, 13 failed; every failure reproduced on
  the unchanged parent. Four optional ecosystem test modules were excluded
  because the associated AbstractGraph/graphicalizer packages were not
  available in the test environment. The reproduced failures include
  old stream-fit/feasibility tests, notebook outputs and optional dependency
  problems; none were introduced by this experiment.
- The notebook schema and Python cells were validated, its quick original
  branch executed, and the final refactored comparison/resume helpers
  were exercised with a small real run. All default notebook cells loaded and
  displayed the 186 recorded rows successfully. CPU PyTorch 2.7.1, Lightning 2.5.2,
  PuLP 3.3.2. GPU/MPS was not tested.
- Direct tiny-graph job-level ILP execution was checked against the normal
  batch decoder. The optimized local connectivity test is exact for its
  supported size range; timings were measured with concurrent jobs and
  should not be interpreted as a matched performance benchmark.

[Raw per-seed results](proposal_reconstruction/paired_results.csv)
include all measured arms, with per-sample optimality gaps in the JSON.
