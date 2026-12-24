# Learning coherent molecular node sets

## Aim

Improve the learned conditional generator itself, rather than exploiting arbitrary reconstruction tricks. Given only an NSPPK graph descriptor, its exact N/E coordinates and training-only inferred atom/bond quotas, generate an unordered collection of rooted node vectors that can be realized as a molecular graph. Use the same fixed node representation, typed decoder, chemistry constraints and 64-evaluation graph re-embedding budget in the main comparisons. Test latent node-set errors separately from the actual graph descriptor error.

Notebook: [15 — Molecular joint set realizability](../../notebooks/experiments/15_molecular_joint_set_realizability.ipynb).

## Architecture and training

A conditional parallel slot transformer sees all active node slots simultaneously. Raw NSPPK, projected root mean, inferred atom-type totals and exact N/E enter a shared condition encoder. The transformer has train-predicted atomic type tags and learned slot embeddings; an active population mask excludes padding. A final affine projection makes the additive root block sum exactly to the graph condition. Each actual rooted node vector uses the original fixed 32-dimensional local + 64-dimensional additive standard-coordinate representation.

Unlike sequential generation, the direct decoder does not impose an arbitrary target order. During training a Hungarian assignment aligns predicted slots with true rooted node rows, matching the corresponding true atom labels and adjacency matrix. The main loss is graph-balanced standardized node-vector MSE. The realization-aware arm differentiates the existing frozen typed decoder's atom, degree, bond/edge and consistency loss back through the generated node vectors. Neither actual target nodes nor target connectivity is supplied to inference.

A 128-wide, three-layer set Transformer is trained for 2,400 shared MSE steps, then forked into 2,000 matched additional steps (MSE only) and 2,000 realization-aware steps (MSE + .20 times frozen-decoder loss). All arms contain identical architecture, source training examples and conditioning. A separate wider model, graph-aware alignment experiment, 30k extended-training continuation, actual reconstruction reward and support-aware arms are examined independently below.

## Primary 16k matched and fresh comparisons

Previous challenge: 48 scaffold-held-out molecules, two draws, same inferred inventory and search seed. New challenge: 48 additional unseen held-out scaffold queries excluding all 120 previous query identities and their scaffold groups. All data used for training is from the fixed training cohort. The new challenge uses the restored earlier residual-mixture sequential generator and score-field sampler as controls.

| Challenge | Generator | Valid novel / 96 | Actual NSPPK cosine (all) | Raw relative L2 (valid) | Latent target-set RMSE |
|---|---|---:|---:|---:|---:|
| Previous | Prior typed, 5 proposal-aware joint steps | 96 | .8457 | .5436 | .9113 |
| Previous | Parallel set, only matching loss | 96 | .8630 | .5055 | .6478 |
| Previous | Parallel set, realization-aware | 96 | .8636 | .4994 | .6584 |
| Previous | Prior empirical root + typed hybrid | 96 | .8818 | .4371 | .6498 |
| New | Prior residual sequential, no joint steps | 94 | .8355 | .5305 | 1.0846 |
| New | Prior residual sequential, 5 joint steps | 93 | .8271 | .5370 | .8852 |
| New | Parallel set, only matching loss | 96 | .8657 | .5100 | .6512 |
| New | Parallel set, realization-aware | 94 | .8480 | .5036 | .6613 |

Paired bootstrap by independent query (not by individual draw) gives matched realization-aware parallel minus previous proposal-aware joint cosine +.0178 (95% interval +.0109 to +.0257) and raw L2 −.0441 (−.0681 to −.0244). On the new set, parallel MSE-only minus residual sequential cosine +.0302 (+.0094 to +.0598) and paired-valid raw L2 −.0204 (−.0358 to −.0080). Thus directly learning the entire conditionally coupled set is a supported improvement across both evaluations. The node-set matching to the actual held-out root representation improved substantially, and matched atom identity fraction is about .99 versus .90 on the older neural proposal.

The decoder supervision is more nuanced: relative to the same parallel architecture trained only with node matching, it reduces learned feasibility violations on the original paired queries by .75 (95% interval −1.54 to −.06), but the cosine change +.0005 has an interval including zero. On the second challenge the extra loss slightly lowers paired-valid relative L2 but increases invalid requests by two and decreases all-request cosine (uncertain paired interval). **The architectural joint set prediction is the demonstrated improvement; an auxiliary reconstruction proxy is not sufficient by itself.** The raw graph re-embedding is still the final measure.

The prior empirically selected root baseline has similar latent RMSE but better graph similarity. Hence matching individual feature-row distances does not fully characterize coherent graph realizability. This supports the follow-up on actual re-embedded graph reward.

## Actual graph feedback

A frozen realization-aware set generator sampled four candidates with sum-preserving exploration perturbations for 2,048 training-only conditions. The actual discrete graph decoder produced 8,121 valid graphs from 8,192 samples; 2,044 conditions had at least one valid alternative. Actual raw relative NSPPK error was .5199 for the first valid candidate versus .4868 for the best valid sample (rank based solely on re-embedding the graph). A matched reward-distillation experiment compares using the best sampled node set, its actual re-embedded graph node rows projected back to the requested sum, random-candidate self-distillation, and an ordinary supervised continuation. This is the direct non-differentiable graph feedback test, not a claim that NSPPK hashing is differentiable.

## Capacity and structural correspondence controls

On the new held-out set, simply doubling the width (128 → 256; plus one attention layer) at the same step budget lowers node-set RMSE slightly (.651 → .636 for matching alone), but does not improve reconstructed graphs: 93/96 valid, cosine .8427, paired-valid raw L2 .4981. The decoder-aware wide arm had 92/96 valid and cosine .8309 despite true node RMSE .650. This reinforces that improving the node-feature regression by itself is not sufficient and invalid cases must remain in cosine/validity denominators.

Graph-aware training correspondence starts with Hungarian node-vector alignment and uses a linearized graph-matching cost from the frozen decoder's predicted atom/degree/edge distribution. It iteratively tries Hungarian reassignments and accepts only those reducing the combined assignment objective. Mean training assignment cost improvement was .0085; the new held-out set gave 95/96 valid novel, cosine .8601, raw L2 .4990 and learned violations 1.73. This is an interesting alternative to the ordinary graph-aware loss but does not yet establish an advantage over the simpler parallel set-only model (96/96, .8657/.5100).

## Proposal-aware learned correction field

To bridge the original sequential-plus-joint architecture to the new direct set predictor, train a permutation-equivariant residual transformer on the **actual sampled errors** of both old sequential residual proposals and the new parallel predictor. Given a proposed set plus the original query, correct all node rows jointly and retain the exact additive projection. Unlike a scalar energy gradient trained mainly on Gaussian corruption, this learned vector field directly supervises correction of realistic proposal errors. Random interpolations between a matched proposal and the clean training nodes regularize the correction; the held-out targets are never used to generate proposals.

The fixed 8,000-training/512-training-development proposal cache is constructed from the saved 16k source models. The correction model will be compared against both source proposals at matched reconstruction budget using the same frozen typed head. Its matched and realization-aware continuations use the same architecture and optimization steps.

## Extended training and full raw contribution allocation

The wider model is continued on 30,000 training molecules from the expanded cohort, preserving the 16k-fitted root/local representation and frozen typed decoder. On the second scaffold-held-out set, the 30k realization-aware learned generator gives 96/96 valid and training-novel, exact N/E; cosine .8775/raw relative L2 .4751 using raw-only search and .8814/.4643 with node+raw search. The matching-only extended arm gives .8568/.4878 and .8619/.4692 respectively (94/96 valid). In this larger-data comparison the generated node vectors are sufficiently informative that node+graph search improves actual descriptor fidelity over graph-only search, rather than automatically hurting the reconstruction.

A stronger additive model explicitly allocates each original raw NSPPK feature among nodes: r_if=q_f softmax_i(l_if). Every rooted feature quantity is nonnegative and its full raw feature-wise sum equals q, with no spurious support for any absent raw feature. The true training graph provides supervision of the raw allocation, combined with permutation-invariant node matching and optionally the frozen graph decoder's reconstruction loss. The existing compressed root representation is derived from the allocations, keeping the same decoder for comparison. Fractional predicted contributions are not guaranteed to be consistent with any actual discrete graph; the reconstruction must therefore still be judged by exact graph re-embedding.

## Confirmatory third scaffold-held-out challenge

A third 32-molecule cohort was prepared before inspecting its outcomes, excluding all 168 earlier query identities and scaffold groups. The original 16k set-matching model and both extended 30k arms were prespecified, together with the previous sequential residual-model controls. All reconstructions use 64 evaluations per method, two draws.

| Generator | Valid novel / 64 | Graph cosine, node+raw | Raw relative L2, node+raw | Graph cosine, raw only | Raw relative L2, raw only |
|---|---:|---:|---:|---:|---:|
| 16k previous sequential residual | 64 | .8522 | .5329 | .8466 | .5482 |
| 16k previous residual + five score-field steps | 62 | .8197 | .5433 | .8198 | .5434 |
| 16k parallel set-only | 62 | .8413 | .5009 | .8399 | .5090 |
| 30k extended parallel set-only | 63 | .8616 | .4817 | .8546 | .5054 |
| 30k extended realization-aware | 64 | **.8883** | **.4419** | .8723 | .4877 |

The 16k direct architecture is less consistent on this third set (lower all-request cosine from two invalid draws, although paired-valid raw error is lower). The strongest learned model is the 30k realization-aware joint transformer. In the third confirmatory cohort, the node+raw search improves the *same* model over the raw-only search by +.0160 in cosine (query bootstrap 95% CI +.0061 to +.0278) and −.0458 in raw L2 (CI −.0892 to −.0116). This is direct evidence that the learned node vectors supply useful reconstruction guidance, rather than the solver doing all the work. On the second challenge the same directional gain is smaller and its interval includes zero. The training-size comparison uses a fixed typed decoder trained on 16k, but the generator and inferred inventory model get the expanded 30k training pool.

On the original matched 48 query set, the 30k realization-aware learned generator is .8736 cosine/.4697 raw L2 (all96 valid novel, node+graph). This closes part of the gap with the previous 30k empirical-root local-compatibility result .906/.344 at the standard matched budget. It has **not surpassed** empirical joint-root selection. Additional exact graph evaluations remain useful and must not be conflated with learned generator improvement.
