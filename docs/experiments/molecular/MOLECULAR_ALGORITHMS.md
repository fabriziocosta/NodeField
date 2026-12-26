# Molecular graph generation from a raw NSPPK condition

Read the executed notebooks in this order:

1. [12 — Molecular NSPPK conditioning](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb): real ZINC learning curve, scaffold-disjoint baselines, inventory estimation, population/edge-count bias, and initial root-sum generation.
2. [13 — Molecular additive conditioning](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/13_molecular_additive_conditioning.ipynb): controlled algorithmic improvements, actual generated molecules, joint refinement and typed reconstruction, and fresh-scaffold confirmation.
3. [14 — Molecular NSPPK arc interpolation](../../../notebooks/archive/04_molecular_interpolation.ipynb): reconstruction error along the magnitude-aware spherical interpolation path and linear control, continuity and actual molecular renderings.

## Conditioning and invariants

The sole input to generation is an unweighted raw structural NSPPK descriptor with the specified graph kernel. No hidden molecular graph, node embeddings, atom inventory, or independent target counts are supplied. With this NSPPK schema, reserved coordinates encode the node count and sum of degrees: q[0] = N, q[1] = 2E. A connected graph therefore has cycle rank q[1]/2 − q[0] + 1. These are exact descriptor-derived constraints, not oracle inputs. Normalizing the descriptor or changing to weighted/attribute kernels can invalidate this direct interpretation. The atom and bond type inventories remain learned predictions.

The structural root contributions sum exactly to the raw graph vector when the same radius, distance, connector and hash width are used. This was checked on actual molecular graphs and independent training samples. The installed public NodeNSPPK wrapper currently has an argument-position mismatch after the edge-attribute parameter was added; the exact unweighted structural primitive is called with named arguments for the additive representation. The existing local node descriptor is retained for comparison.

A common linear root/graph projection preserves the additive identity. The additive node field concatenates local node descriptors with this projected root-contribution block. Sequential residual conditioning uses the average remaining contribution; the joint field projects the active rows onto the requested sum after every update. Exact agreement in this projection is **not** sufficient for graph realizability, so all algorithms are judged by actual graph NSPPK re-embedding, chemistry validity, feasibility and novelty after decoding.

## Main algorithmic variants

- **Population-aware joint field:** preserve the condition-derived active-node mask so padded rows cannot participate in attention or generation. Exact descriptor-derived edge count prevents the decoder's soft sparsity preference from creating unintended trees.
- **Proposal-aware joint field:** train a conditional energy on errors from actual sequential-proposal node sets, aligned permutation-invariantly to clean training sets, with Gaussian corruptions as a local regularizer. In the additive representation, project training corruptions and denoising directions onto the sum-preserving tangent. The original condition is supplied directly at each joint step.
- **Typed reconstruction:** an equivariant transformer sees the entire node set and raw graph condition. It predicts atom types, degrees, edge existence and edge types; the decoder enforces valence, connectivity and exact edge count. Train on proposal-corrupted (and optionally actual joint-refined) sets rather than only clean embeddings.
- **Empirical root-sum selection:** choose a multiset of observed training roots by coordinate exchange minimizing raw NSPPK sum error subject to an inferred atom inventory. This is a joint additive constraint rather than independent nearest-node projection. A root-set initialization can be used by the joint field, optionally regularized toward a sequential proposal.
- **Local compatibility and joint decoding:** training root metadata supplies typed-neighbor demand; cross-label/bond stubs must balance and same-label stubs must occur in pairs. Soft neighborhood constraints aid graph reconstruction, while joint atom-label/edge ILP can resolve atom assignment and topology together.
- **Actual graph consistency:** graph re-encoding remains the final test. Root residuals can prioritize incident-edge moves; the root-sum decoder can alternate between a coherent realized graph and a query-consistent root set. All comparisons retain invalid requests in the denominator.

## Measured interim results

These pilot comparisons have distinct query sets and budgets; compare within a pair, not across rows as though all designs were identical.

| Pilot | Comparator | Improvement |
|---|---|---|
| 16k, 16 query molecules x 2 draws | soft edge count may yield trees | exact inferred count: 32/32 valid and exact rank, zero trees; cosine .831 for masked score sampler |
| 4k, same 16 x 2 | zero-step original typed field reconstruction: 31/32, cosine .799 | proposal-aware joint field + proposal-trained typed head, 5 steps: 32/32, .832 |
| 4k, additive representation | unprojected sequential 31/32, cosine .801 | exact projected sum, 32/32 and .827; residual-conditioned projected zero-step .829 |
| 16k, 32 fresh query scaffolds x 2, budget128 | nearest-training seed + raw re-encoding: .867 cosine, .494 raw L2 | root-sum selection + node/graph re-encoding: **64/64 valid and novel, .896 cosine, .380 raw L2** |
| 4k root dictionary, fixed rank | root-sum degree-profile + node/graph re-encoding: .849/.516 | same type of root set with soft typed-neighborhood demands: .860/.486 |
| 4k exact additive root-set diagnostic | zero-step set RMSE 1.075 / realized-node re-embedding RMSE 1.123 | 20 joint steps: .850/.896, but decoded graph cosine .797 instead of .827; reconstruction remains a bottleneck |

Pure stochastic edge insertion/deletion guided only by graph raw distance can increase the tree bias; an explicit invariant constraint is necessary. Larger sequential mixtures and isolated-node empirical codebooks did not outperform the smaller mixture on the fresh challenge, despite closer individual node support. Joint compatibility matters. Joint atom/edge optimization improved little in the initial matched additive pilot; it is an optional decoder rather than a default replacement.

The fresh 48-scaffold confirmation and extended 30k root dictionary study evaluate larger-scale generalization. Results are added to notebook 13 when complete, and each reported archive is independently checked for chemistry, NSPPK similarity and pairing.

## Reproducibility

The scripts directory provides CLI help for the maintained molecular field experiment, exact additive root decomposition, empirical root selection, typed reconstruction, residual proposal, constrained graph decoding, and re-encoding/replay experiments. Large outcome archives and trained components are local experiment artifacts; the checked-in notebooks include rendered measured outputs.

## Additional controlled findings

- On the fresh 48-scaffold test, the 16k nearest-training baseline after 64 re-encoding evaluations had cosine .876 / raw L2 .484, but matched **both** exact node and edge counts in only 17/96 requests. Count-constrained retrieval had cosine .857 / raw L2 .518 and matched counts in 94/96; the two remaining requests had no available count-matched training seed. Raw similarity without count control is not sufficient.
- In the 4k additive node-set diagnostic, 20 projected joint steps reduced actual held-out node-set RMSE 1.075 → .850 and realized-node re-embedding RMSE 1.123 → .896. Graph cosine nevertheless declined .827 → .797, showing that more coherent node vectors do not automatically imply the decoder realizes them.
- Soft typed-neighborhood reconstruction improved the 4k root degree-profile proposal (.849 → .860 cosine, .516 → .486 raw L2). Strongly penalizing root handshake imbalance reduced the imbalance but did not improve the final descriptor, suggesting a soft consistency preference rather than a hard root-dictionary filter.
- The matched joint-label/edge ILP replay gave small or no descriptor gains on the 4k additive pilot; soft inventory sacrificed some raw fidelity. Root-residual-prioritized search alone did not outperform matched uniform search, but combining it with node consistency improved cosine .839 → .843 and raw L2 .557 → .535 at the same 128-evaluation budget.

### Extended training and fresh scaffold confirmation (30,000 training molecules)

The original 17,600-molecule training pool was extended to 31,051 unique molecules, preserving the same held-out scaffold groups; the 30,000 training subset and 48 new held-out scaffold queries (two draws per query) are fixed for these comparisons. Each of the first three methods uses 64 graph re-embedding evaluations per candidate. The higher-budget comparison starts from the same root-dictionary candidates and compares 256 additional graph evaluations (either plain graph re-encoding or two rounds of alternating root-set projection and graph realization).

| Method | Valid/all | Exact N/E | Novel/all | Mean cosine | Mean raw relative L2 |
|---|---:|---:|---:|---:|---:|
| Unconstrained nearest-training + raw graph search | 96/96 | 20.8% | 84.4% | .883 | .473 |
| Count-matched nearest-training + raw graph search | 96/96 | 97.9% | 89.6% | .864 | .505 |
| Joint root-sum dictionary + node/graph search | 96/96 | 100% | 100% | .894 | .378 |
| Same root sets, soft typed-neighborhood realization + node/graph search | 96/96 | 100% | 100% | **.906** | **.344** |
| Additional graph re-encoding (matched higher budget) | 96/96 | 100% | 100% | .921 | .301 |
| Two alternating root-set / graph projection rounds (matched higher budget) | 96/96 | 100% | 100% | **.923** | **.298** |

The latter improvement over additional graph search alone is small; feasibility violations declined from .50 to .35 on average, but the descriptor fidelity difference does not establish a substantial advantage. Both higher-budget methods improve on their matched starting molecules (.898 cosine, .369 relative L2). In contrast, improving local typed-neighborhood realization yields a clear improvement at unchanged search budget. More aggressive discrete root-set optimization (Frank-Wolfe relaxation/rounding, restricted MILP) was not better than coordinate-exchange with soft neighborhood decoding in the 48 first-draw comparison. The root bank's coordinate-wise coverage bounds are zero: insufficient feature coverage alone does not explain the remaining error; simultaneous compatible roots and coherent realization are the limiting problem.

With two independently sampled root-sum + local-neighbor candidates per query, selecting by actual raw NSPPK distance and learned feasibility (never target identity) yields 48/48 valid novel molecules, mean cosine .9165/raw relative L2 .3116. The two-decoder portfolio with four candidates per query yields .9201/.3000, not a compute-matched improvement to a single candidate. The chemical graphs are novel relative to training, not assertions of synthesizability or uniqueness of the descriptor preimage.

An exploratory midpoint test (eight pairs of held-out molecules with equal exact N/E, two draws each) yielded 16/16 valid and novel, exact cycle rank 16/16, cosine .887 and raw relative L2 .481 against the interpolated condition. Only two candidates beat both generated endpoint baselines; off-manifold queries are still difficult. The interpolation does not expose endpoint identities to the generator.

### Full raw-root surrogate (4,000 training molecules)

A learned differentiable surrogate estimates raw root contributions from the compressed node vector, preserving the exact projected sum while guiding joint updates using the remaining raw-vector residual. Train-development graph-level relative error was .318 for the linear baseline and .324 for the nonlinear model (root-level .769 and .719 respectively). Thus the nonlinearity did not improve aggregate calibration despite improving individual root reconstruction. The 16 fixed query molecules, two draws, same 64 graph-edit evaluations:

- Zero-step projected sequential mixture: 32/32 valid, mean cosine .836, target node-set RMSE 1.076.
- Five ordinary projected joint steps: 30/32 valid, mean cosine .773, node-set RMSE .875.
- Five surrogate-guided steps (strength 0.3): 31/32 valid, mean cosine .799, node-set RMSE .856.
- Twenty surrogate-guided steps (strength 0.3): 32/32 valid, mean cosine .819, node-set RMSE .828.

Full-root guidance improves over the five-step unguided arm but did not exceed the zero-step baseline after reconstruction. The gap between reconstructed node quality and full graph descriptor accuracy persists. The actual field quality must be assessed alongside a reconstruction-aware decoder, not just the latent constraint.


### Does the learned field guide reconstruction?

The original proposal-aware field was evaluated directly on 207 distinct valid actual reconstructions of 36 fresh conditioning vectors (deduplicated candidate pools from the 30k root alternating experiment). Its exact training MinMax scalers were recovered and verified against the model's saved SHA-256 signature before energy evaluation. Within a fixed query, lower conditional energy correlates with lower raw relative NSPPK error (mean within-query Spearman .517). Lowest-energy selection improves mean relative L2 from .4531 for the average candidate to .3993; exact raw descriptor selection achieves .3008.

A separate reconstruction-aware copy of the field was trained on pairs of actual training molecule node sets (6,000 training molecules; nearest and random same-N/E negatives, ranked by their known raw descriptor distance). Training-development pair-order accuracy improved .775 to .799; on the same fresh candidate pool, lowest-energy selection improved further to .3657 (cosine .9045 versus .8952 original field), although overall within-query Spearman declined to .370. Thus the reconstruction-aware energy helps top candidate selection but does not consistently improve the full ordering; it is an experimental critic, not evidence of a better generative field or a replacement for exact re-embedding.

The *oracle-node diagnostic*, deliberately supplying true held-out target node embeddings to the same 16k typed decoder while retaining inferred inventory, gave 48/48 valid novel and exact-count molecules, cosine .935 before re-encoding and .964 after node/graph re-encoding (raw relative L2 .163). This is not a vector-only generative score. It shows that the decoder can use accurate node vectors; the gap to this oracle ceiling includes errors in generated embeddings as well as decoder shifts.

### Fresh 16,000-training neural comparison (completed, 3,456 checked results)

Twelve proposal variants, 48 new scaffold-held-out conditions, two draws, three matched reconstruction methods. The raw-only + feasibility arm at 64 evaluations per candidate:

| Proposal / reconstruction | Valid and novel | Raw NSPPK cosine | Raw relative L2 | True node-set RMSE (diagnostic only) |
|---|---:|---:|---:|---:|
| Sequential mixture, original topology head | 96/96 | .838 | .565 | 1.130 |
| Sequential mixture, proposal-trained typed head | 95/96 | .835 | .544 | 1.130 |
| Five proposal-aware joint steps, same typed head | 96/96 | .846 | .544 | .911 |
| Raw empirical root dictionary + typed head | 96/96 | .882 | .437 | .650 |
| Masked score field from noise | 96/96 | .847 | .537 | 10.468 |

The fixed-head comparison is the appropriate test of the learned joint field itself. The paired mean cosine gain is +.0104 (query-level bootstrap 95% CI −.0011 to +.0293), but raw relative L2 is essentially unchanged (+.00016). Node-set RMSE clearly improves 1.130 → .911, and re-embedded node RMSE 1.129 → .968. This is a promising but not definitive improvement in final graph fidelity. The empirical dictionary produces much better node sets; the huge masked-noise RMSE despite a reasonable graph cosine shows that decoder constraints alone can carry much of the apparent conditioning performance.

At 4k, training the typed decoder on actual five-/twenty-step refined proposals rather than sequential perturbations marginally improves the 20-step graph cosine (.832 → .836, both 32/32 valid novel) and mean feasibility violations (3.34 → 3.03); the 5-step cosine remains .832. Under the identical fixed topology head, proposal-aware joint refinement itself improves .798 → .837 (32/32 vs 31/32 valid). These are pilots, not a substitute for larger fresh validation.

Matched 30k root replay is clearer: adding local typed-neighborhood compatibility changes mean cosine by +.0118 (bootstrap query-level 95% CI +.0042 to +.0212) and raw L2 by −.0337 (CI −.0654 to −.0071). Two alternating projection rounds versus matched extra graph search change cosine by +.0020 (CI −.0062 to +.0102). Thus local compatibility is the better-supported algorithmic improvement, while alternating refinement needs stronger evidence.

A separate 30k typed transformer head trained on empirical root-set corruptions replayed the identical root proposals on the fresh 48 targets. All 96/96 draws were valid, novel and exact N/E. With soft typed-neighbor information, the learned decoder reaches cosine .905/raw L2 .363 using node+graph re-encoding; the existing tree-based decoder with the same local compatibility gave .906/.344. The new head has fewer learned feasibility violations (.91 vs 1.34), but does not improve raw descriptor fidelity. Architecture alone is not a substitute for compatible root inputs and reliable local graph realization.

## Arc interpolation quality

[Notebook 14](../../../notebooks/archive/04_molecular_interpolation.ipynb) uses the maintained magnitude-aware spherical interpolation and its integer node/edge-count series. The eight disjoint endpoint pairs (four same N/E, four varying N/E) are selected using only held-out descriptor similarity and counts. Nine requested values from 0 to 1 include both endpoint reconstruction controls and seven interior points. The raw arc is not rounded to an invented discrete target graph. Each actual generated graph is independently re-embedded and scored against the exact requested vector.

In the 4k neural interpolation experiment (144 samples per arm, common stochastic seed along the same path, two draws, same refinement-aware typed decoder and 64 graph evaluations per candidate), five joint steps improve 141/144 → 144/144 chemically valid and training-novel samples, mean cosine .8266 → .8513, mean raw relative L2 of valid samples .5396 → .5267, angular progress MAE .224 → .200, monotone adjacency fraction .664 → .695 and within-path Spearman .743 → .875. The generated vector trajectories are still too jagged: path length ratios 6.13 and 6.40 respectively. Thus progress responsiveness improved, but the joint field did not deliver smooth molecular evolution. The median information to inspect is the raw reconstruction error, angular progress, off-plane deviation, count/validity and actual drawn graphs, not simply whether the molecules look plausible.

The 30k empirical-root interpolation paths are both 144/144 valid, novel and exact interpolated N/E. Linear interpolation attains cosine .8900, relative L2 .4406, progress MAE .1381, progress Spearman .9346 and monotone-adjacency fraction .7266. Spherical interpolation attains .8832, .4512, .1361, .9356 and .7812 respectively. Both path-length ratios are about 6.17. Spherical interpolation modestly improves monotonicity but not pointwise reconstruction; the paired difference in cosine is −.0067 (arc-level bootstrap 95% interval −.0198 to +.0018). There is no decisive overall winner on eight arcs. The paired neural arc comparison, by contrast, has cosine gain +.0247 (arc-level bootstrap CI +.0020 to +.0623), raw error reduction −.0136 among paired valid samples (CI −.0247 to −.0042), and decrease in angular progress MAE −.0217 (CI −.0340 to −.0097). These small exploratory experiments should be replicated on more independent arcs.

### Direct learned-field feedback during graph reconstruction

A matched 48-query first-draw replay starts from identical already-generated 30k root dictionary graphs, re-embeds their nodes using the 16k fitted field representation, corrects them given the original conditioning vector, and compares 64 additional graph edits guided by the corrected versus uncorrected node targets. The actual target node vectors are never used. All methods remain valid and exact in N/E.

- Initial: cosine .895, relative L2 .377.
- Current graph's nodes / affine projection only: .899 / .364.
- Five conditional field correction steps: .903 / .346.
- Twenty field steps: .903 / .352.
- Raw graph NSPPK + feasibility alone at the same budget: .913 / .328.

The learned field adds useful direction compared with preserving the starting nodes or just enforcing the additive affine constraint, but the raw descriptor objective alone is still better for final local graph search. The strongest evidence for the field is improvement of its node sets and neural arc conditioning; neither evidence warrants replacing exact graph re-embedding.

### Warm-start continuation exposes a fidelity–continuity tradeoff

On the four equal-N/E arcs (72 samples per arm), start from the same independently generated t=0 graph and retain its atom inventory while spending the same 64 graph-edit evaluations per subsequent step. Independent joint neural generation gives cosine .844, raw L2 .540, path-length ratio 6.11, adjacent Morgan similarity .193 and realised progress Spearman .822. Raw graph-only continuation gives .866, .499, 3.69, .544 and .626 respectively. Thus continuation cuts excessive vector-path movement by about 40% and improves local reconstruction fidelity, but progression along the prescribed arc becomes less reliable (angular-progress MAE .214 → .261; distinct molecule fraction .986 → .792). Target composition may need to change even when N/E are fixed.

Using five conditional field steps to correct the previous graph's node embeddings, then using those embeddings as the node-search target, freezes every tested path: path-length ratio zero, identical graphs at all nine points, distinct molecule fraction 1/9. Its nominal nondecreasing fraction is 100%, which is a deceptive success if stalls are not counted. Strict forward progress is zero; rank correlation for an effectively constant path is undefined. We explicitly compute stalls, strict progress and the fraction of nonconstant paths rather than treating a stationary graph as a smooth successful interpolation. The next algorithmic step is a continuation-aware reconstruction objective that adapts movement strength to the condition residual, rather than simply anchoring the next reconstruction around the current graph.

To address the frozen warm-joint path, an exploratory residual-adaptive node objective weights its squared node penalty by 0.1/(1+4r), where r is the current graph's raw relative NSPPK error to the next query. The original raw NSPPK/feasibility objective and 64-evaluation budget are unchanged. All 72 reconstructions remain valid, novel and count-correct. Adaptive weighting restores motion on all eight draws: cosine .860, raw L2 .511, path-length ratio 2.53, adjacent Morgan similarity .710, strict forward progress .344 and stall fraction .469. The fully weighted field stalled 100% of steps. However, ordinary graph-only continuation is still better in raw fidelity (.866/.499) and progress (.626 Spearman versus .518 adaptive). Giving the node term less weight removes complete collapse, but the fidelity–continuity tradeoff remains. We therefore retain graph-only continuation as the practical baseline and both independent joint reconstruction and adaptive continuation as different exploratory strategies.
