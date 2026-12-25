# Learning coherent molecular node sets

## Aim

Improve the learned conditional generator itself, rather than exploiting arbitrary reconstruction tricks. Given only an NSPPK graph descriptor, its exact N/E coordinates and training-only inferred atom/bond quotas, generate an unordered collection of rooted node vectors that can be realized as a molecular graph. Use the same fixed node representation, typed decoder, chemistry constraints and 64-evaluation graph re-embedding budget in the main comparisons. Test latent node-set errors separately from the actual graph descriptor error.

Notebook: [15 — Molecular joint set realizability](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/15_molecular_joint_set_realizability.ipynb).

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

At matched per-candidate budget, selecting between two independently generated candidates based only on observable raw descriptor error and feasibility yields .887 cosine/.4502 relative L2, all 48 valid novel, for the 30k learned realization model on the second challenge. The 16k parallel set model improves best-of-two cosine .8608 → .8709 and raw L2 .5167 → .4957 relative to the earlier residual sequential model, all48 valid novel. These are bounded candidate portfolios, not compute-matched comparisons against single draws.

## Additional controlled findings

### Actual reconstruction reward distillation

The best of four sampled training node sets reduced initial actual graph raw L2 from .5199 (first candidate) to .4868 (minimum valid error over four), in 2,048 training-only conditions. Nevertheless, matched held-out optimization does not turn this advantage into a better node generator: all four 16k continuation arms generated 95/96 valid novel molecules on the second held-out challenge. Raw-only cosine/raw relative L2 were .8582/.5018 for ordinary continuation, .8609/.4912 for random valid proposal distillation, .8596/.4985 for the best actual-NSPPK-error node-set teacher, and .8586/.4985 for its realized graph-node teacher. The latter slightly lowers violations (1.90 versus 2.10 control), but random-teacher performance shows that sampling and extra regularization explain as much or more than reward selection. Actual NSPPK is an informative selection criterion, but this particular reward-distillation rule is **not demonstrated to improve the learned generator**.

### Observed prototype support

A fixed 4,096-medoid vocabulary of actually observed, type-labelled training node vectors has training quantization RMSE .618. A naive projection blending 60% nearest observed medoid into the generated row, then restoring the exact projected sum, gives .868 cosine/.498 relative L2, 96/96 valid novel on the new held-out queries. It is comparable to the stronger continuous parallel set-only generator, but involves an empirical prototype prior. A support-aware fine-tune was early-stopped at 750 updates because development errors remained inferior to the continuous generator; it yields .858/.499 with 95/96 valid. This is an exploratory learned/prototype hybrid, not an equal-step comparison.

### Direct usefulness of the 30k node targets

On the third confirmatory 32-query cohort, the realization-aware 30k generator's same starting graphs receive better corrections using its own node-vector targets plus raw NSPPK/feasibility than using raw NSPPK/feasibility alone: cosine +.0160 (paired query-bootstrap interval +.0061 to +.0278), raw relative L2 −.0458 (−.0892 to −.0116), identical 64/64 validity. This directly addresses the central research question about useful node targets. The model's held-out node-set RMSE is .6154, compared with 1.0777 for the old sequential samples on that third query set; actual continuous-node re-embedding RMSE is .7860 versus 1.1375.

### Decoder adaptation and learned residual correction

Adapting the decoder to frozen new joint realizable-set proposals reduced its training-development graph supervision loss .885 → .786. Yet at identical held-out generated node vectors, the adapted decoder produced 93/96 valid novel graphs (raw-only cosine .844, paired-valid relative L2 .4899); the original head produced 94/96 (.8480/.5036). Node RMSE remains .6613 in both because the node generator is frozen. The adapted decoder is not an established improvement in all-request fidelity.

The matched joint residual correction transformer completed 1,800 shared + 1,200 correction steps. Its graph-aware continuation was stopped at an early checkpoint to prioritize full raw allocation, so only the completed MSE-matched correction arm was evaluated. On the second held-out queries, starting from the residual sequential proposal and correcting all nodes simultaneously gives 93/96 valid novel, cosine .8311/relative L2 .5249 (raw-only), versus the old residual sequential .8355/.5305 (94/96 valid). Starting from the learned parallel set, one correction gives 96/96 valid novel, .8654/.5116 raw-only and .8680/.4955 node+raw. The unchanged parallel-set model is .8657/.5100 raw-only. Thus learned joint correction improves the training node-set prediction, but does not offer a convincing gain in actual reconstruction over the direct parallel architecture in this test.

### Full raw allocation training

The training matrix contains 320,000 padded root rows × 2,048 raw feature bins (48,894,133 nonzero values), verified to sum exactly to each of the 16,000 original graph descriptors. The direct set transformer is warm-started from the 16k set-matching checkpoint. Its new feature-allocation head is trained for 1,600 shared steps followed by two matched 1,000-step arms (with/without the typed realization objective). In the train-development set, the fully matched allocation model has node RMSE .6404, allocation KL 1.5596, decoder loss 1.3014. The realization-aware version has .6490, KL 1.5616 and decoder loss .8756. Both preserve the full raw input summation to relative numerical error around 1.37e-7. This is conservation in the predicted continuous rooted feature allocations; reconstruction quality must still be measured on the actual graph.

On the second 48-query scaffold-held-out set, the shared raw-allocation checkpoint already generates 96/96 chemically valid, training-novel graphs with exact node/edge counts, cosine .8702 and actual raw L2 .4895 at 64 raw+feasibility evaluations (initial .8490/.5487). This is a modest numerical improvement over the conventional 16k parallel set-only model (.8657/.5100) at the same budget. Adding node-guidance at this checkpoint gives .8684/.4915 rather than further improvement. All generated raw allocations have zero negative contributions or absent-feature support violations and maximum relative conservation error 1.45e-7. The raw-reembedding error is still substantial despite exact conservation of the predicted contributions: those contributions need not correspond to one realizable graph.

The allocation diagnostic makes the remaining limitation concrete: 99.89% of nonzero allocated entries are fractional, and the relative error against the matched true raw-root set is .7585 despite near-zero summed error. Sparse, discrete-like per-root support (rather than spreading every positive feature across all nodes through a softmax) is therefore a hypothesis worth testing next. Conservation alone cannot establish compatibility of the individual roots.

The query-level paired bootstrap for the shared raw-allocation checkpoint versus the conventional 16k joint generator confirms a small raw L2 gain (−.0204, 95% CI −.0431 to −.0017); the cosine gain (+.0045, CI −.0005 to +.0101) is less conclusive.

All new joint-set experiments here use genuine held-out descriptor conditions with an existing reference molecule. The separate arc-interpolation experiment (Notebook 14) tests interpolated conditions that do not generally correspond to a real molecule. The new model's improvement on those arc interiors and trajectory smoothness is not established by these reconstruction results.

The two additional matched-length raw-allocation training arms, evaluated in the same challenge, do not improve on the shared checkpoint; all values below are actual re-embeddings at the same 64-evaluation budget.

| Raw allocator | Valid novel / 96 | Cosine raw only | L2 raw only | Cosine node+raw | L2 node+raw |
|---|---:|---:|---:|---:|---:|
| Shared checkpoint | 96 | .8702 | .4895 | .8684 | .4915 |
| Matching continuation | 94 | .8502 | .4963 | .8523 | .4810 |
| Realization-aware continuation | 95 | .8574 | .5032 | .8616 | .4864 |

Every allocation preserves the full query (maximum relative discrepancy 1.78e-7, zero absent-feature support violations). Neither continuation gives a statistically established raw-only gain over the conventional projected parallel set model, and both lower validity. Node-guidance improves paired-valid descriptor error within the two continued allocators, but it does not erase the validity cost. The shared checkpoint is the best all-request allocator tested here; the 30k realization-aware projected joint-set model remains the strongest learned generator overall. The conservation result is useful in its own right but not a solution to graph realizability.
