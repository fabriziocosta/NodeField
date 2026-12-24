# Learned differentiable node-set conditioning: real molecules

## Question and scope

Can a learned map from an unordered set of node vectors to the conditioning descriptor (1) capture the known additive constraint without encoding its formula, (2) support general latent-space correction and conditional training, and (3) guide actual molecular reconstruction? This experiment separates these three claims from one another and tests the reconstructed molecules, not just latent losses.

**Condition:** the original 2048-dimensional raw molecular NSPPK count vector q. The 96-D nodes consist of 32 local coordinates and 64 standardized additive root coordinates. The known affine projection enforces the standardized projected graph goal in 64 dimensions; it is not an exact inverse to all 2048 raw counts. The general learned reverse map predicts q/N from the unordered set of node vectors. A second learned model targets the standardized projected goal/N, solely to test rediscovery of a known law. Neither reverse map is given q, graph edges, labels or molecule identity.

## Matched experiment

- Representative packed 16k real molecules: 15,084 training, 1,000 development, seed 914. Reverse model/weights selected using this training-development split; no held-out tuning. The prior 100k checkpoint is explicitly a common warm start. Thus the developmental examples are held out from the new fitting and continuation, not necessarily from the previously trained prior.
- Held-out: the existing 100 separately held-out raw molecular NSPPK query descriptors (7–37 heavy atoms) from the packed-100k throughput benchmark. The reference molecule is not supplied to the generator or reverse map; novelty is checked against the saved 109,555 canonical training-molecule identities. Actual graph similarity, node-target diagnostics, and independent validation use it only afterward.
- Same frozen typed graph head, q-derived inventory and N/E, conditioned joint-set network, Hungarian alignment, train indices and schedule. All generator continuation arms undergo 1,200 updates from the same warm checkpoint (batch 64, MPS); projection-disabled arms **train with projection disabled**, rather than bypassing a constraint only during inference. The q-derived goal remains an identical conditioning input to all generator arms.
- Actual decoding: adaptive typed graph initializer, exact N/E and connectivity, chemistry checks, then identical 64-candidate graph refinement with the original exact raw NSPPK + node error + feasibility objective. Each evaluated latent arm uses the same requested conditions/seed and matching compute. Separate graph-feedback experiment freezes initial molecule and node packet before changing the condition score.
- Main reverse estimators: generic permutation-invariant transformer (3,000 updates), pooled differentiable ridge (mean/std/max with optional random Fourier features), and ordinary affine regression for the standardized 64-vector. For ridge, 4 pool/feature settings ×4 ridge penalties were considered on train-dev and selected before the graph experiments.

## The known law is successfully learned, not programmed

| Reverse target / estimator | Clean training-dev error |
|---|---:|
| Full raw q/N, known analytic inverse of truncated root SVD | 0.287408 relative L2 |
| Full raw q/N, transformer | 0.296870 |
| Full raw q/N, selected pooled learned regression | **0.275709** |
| Standardized projected goal/N, learned affine regression | **1.0674e-7** |

The full-vector learned ridge uses mean/std/max and 1,024 Fourier features, alpha 10. The learned affine map was fit with **all 96 mean features and log-size**; no prior information identified the additive coordinates. Its maximum coefficient deviation from the exact known law is 6.13e-8 (mean 2.41e-9). This is machine-scale recovery of the exact relationship from observations.

A generic differentiable minimum-change correction, delta = J-transpose (J J-transpose + damping I)^(-1) (target − f(X)), was evaluated on 100 actual generated latent sets with fixed seeded Gaussian perturbations (sigma 0.1). Mean known condition residual: **0.274991 → 1.94e-7** through the learned Jacobian, vs 8.96e-8 for the known direct projector. Learned vs analytic corrected row RMSE difference 6.37e-8, maximum difference 4.77e-7. Mean learned Jacobian projection 1.35 ms/query vs analytic closed-form 0.0108 ms. In this linear special case, the learned generic solution reproduces the cheaper known method. In five 100-query matched learned-vs-known projection arms, 91–95% of final adjacency matrices and 91–97% of canonical final molecules are identical; small floating-point differences can propagate to distinct integer decoder/search choices despite near-identical latent correction.

Full raw inverse remains an approximate problem because the node representation is lossy. Learning a map does not recover information absent from the representation. The independently fitted full raw ridge improved on the truncated known linear inverse on actual clean train-development nodes, while the exact-law test concerns the distinct 64-D projected target.

## Generator continuation and actual graphs

The reverse-transformer fit took 44.49 s (3,000 steps, CPU). The continuation timings below are measured MPS wall time for 1,200 updates; contemporaneous artificial-domain CPU workloads varied, so timings are indicative rather than a strict speedup benchmark.

| Continuation | Dev node RMSE | Dev typed head loss | Dev learned raw relative L2 | Dev known sum residual | Wall s |
|---|---:|---:|---:|---:|---:|
| exact | 0.6451 | 0.8671 | 0.2941 | 7.351e-08 | 75.2 |
| unprojected | 0.6618 | 0.8718 | 0.3109 | 0.4466 | 58.3 |
| learned | 0.6612 | 0.8759 | 0.3055 | 0.4329 | 61.4 |
| exact_learned | 0.6451 | 0.8719 | 0.2904 | 7.303e-08 | 67.6 |
| learned_projected | 0.6619 | 0.8679 | 0.3045 | 0.3266 | 45.1 |
| learned_projected_raw | 0.6620 | 0.8714 | 0.3005 | 0.3277 | 53.4 |
| projected_high/learned_projected | 0.6952 | 0.9575 | 0.3073 | 0.2207 | 79.0 |
| raw_high/learned | 0.6667 | 0.8760 | 0.2967 | 0.3964 | 85.5 |
| raw_high/exact_learned | 0.6518 | 0.8782 | 0.2840 | 7.634e-08 | 74.8 |

The following are actual molecular graphs after the same typed decoding + 64-candidate revision. All 28 tested latent variants achieved **100/100 RDKit-valid, novel and exact N/E**. The table shows the main arms and prespecified sensitivities (all 100 requests, lower L2 is better, higher cosine/Morgan is better).

| Generator or inference intervention | Hard known sum? | Actual NSPPK cosine | Actual raw relative L2 | Target Morgan similarity |
|---|---|---:|---:|---:|
| 100k warm checkpoint | Yes | .88626 | .46553 | .16338 |
| Matched exact continuation | Yes | .88852 | .45732 | .18162 |
| Matched unprojected control | No | .88672 | .46283 | .16701 |
| Learned full raw reverse loss, lambda .5 | No | .88524 | .46581 | .16488 |
| Known sum + learned raw loss, lambda .5 | Yes | .88648 | .46107 | .17461 |
| **Learned projected reverse loss, lambda 5** | **No** | **.88887** | **.45261** | **.18065** |
| Learned projected + raw losses (5, .5) | No | .88838 | .45622 | .16838 |
| Learned projected reverse loss, lambda 50 | No | .88330 | .47082 | .15096 |
| Learned full raw reverse loss, lambda 5 | No | .88688 | .45959 | .17388 |
| Known sum + learned raw loss, lambda 5 | Yes | .89102 | .44873 | .19049 |
| Warm checkpoint + bounded learned raw latent refinement | Preserved | .88976 | .45377 | .18135 |
| Learned raw-loss arm + bounded learned raw latent refinement | No | .88683 | .46049 | .17265 |
| Learned raw-loss arm + generic learned sum projection | Learned only | .88614 | .46688 | .16278 |

The learned projected-loss arm is especially informative: at training and inference the hard analytic output projection is disabled, yet the final actual graph fidelity is competitive with the matched exact generator. Its mean known sum residual remains .335. Increasing lambda to 50 reduces that residual to .230, but worsens graph fidelity. A soft auxiliary is not equivalent to an exact constraint and a small latent conditioning error alone does not establish realizability.

The full raw reverse loss is less successful when used alone, but the larger prespecified weight improves observed graph-quality means when combined with the known affine projection. The warm exact checkpoint also benefits in observed means from **30 bounded latent-only gradient steps** against the learned raw vector, preserving the known sum. The correction uses no reference graph and is inexpensive (median .018 s per request, versus .0005 s for the warm generator). The learned-only raw arm benefits similarly in means. These do not constitute statistically established superiority.

Paired 5,000-replicate query bootstrap (alternative minus reference; 95% intervals):

| Contrast | Actual raw L2 change (lower better) | Cosine change (higher better) |
|---|---:|---:|
| Learned projected lambda 5 vs known exact matched | −.00472 [−.02616, +.01367] | +.00035 [−.00549, +.00672] |
| Learned projected lambda 5 vs unprojected control | −.01023 [−.03046, +.00472] | +.00214 [−.00326, +.00867] |
| Known exact + learned raw lambda 5 vs known exact matched | −.00859 [−.02520, +.00397] | +.00250 [−.00173, +.00759] |
| Warm checkpoint + learned raw refinement vs warm checkpoint | −.01175 [−.03074, +.00250] | +.00350 [−.00160, +.01024] |
| Learned raw-loss arm + learned raw refinement vs learned raw-loss arm | −.00532 [−.01922, +.00366] | +.00159 [−.00162, +.00613] |

These intervals include zero. The known-case rediscovery is exact and the proposed general architecture works on actual graphs, but there is not yet evidence of a universally superior method.

### Actual graph feedback: vector prediction rather than scalar learned critic

Using the same saved packed-100k generated node sets and same saved starting graph, compare four condition-feedback terms in the same generic search interface. The direct term computes actual raw NSPPK mismatch. The projected-exact term evaluates the known 64-dimensional compressed condition from candidate graph node rows. The learned reverse term predicts all 2,048 raw condition coordinates from candidate graph node rows; it does not compute the actual raw graph-level coordinate residual during selection. The hybrid uses a 50/50 weighted direct / learned reverse term. All retain the original node loss and feasibility term.

Weights are fixed by matching mean squared condition error on 255 valid local edits of 256 distinct training-development examples; no held-out weighting. Train-dev within-edit rank versus actual raw error is .763 for the learned raw estimate and .815 for the compressed exact estimate. Independent actual raw NSPPK and target Morgan/structural-profile metrics are post-selection measurements.

| Feedback | Cosine | Actual raw L2 | Actual structural-profile error | Target Morgan | Median search s |
|---|---:|---:|---:|---:|---:|
| Initial (0 evals) | .86995 | .50955 | .12255 | .14425 | — |
| Direct raw (64 evals) | .88643 | .46518 | .11575 | .16306 | .542 |
| Exact compressed projection (64 evals) | .88451 | .46926 | .11434 | .15759 | .532 |
| Learned reverse alone (64 evals) | .88339 | .47152 | .11635 | .15670 | .541 |
| 50/50 hybrid (64 evals) | .88473 | .46883 | .11523 | .16077 | .549 |

All 100 requests are valid, novel and exact N/E in every row. The direct-feedback replay reproduces the saved prior raw+feasibility baseline **100/100 identical adjacencies and canonical SMILES**, and starting graph hashes are identical across feedback arms. This is a vector estimator, not a binary classifier trained on whether the candidate satisfies the condition. Learned reverse feedback improves over no revision and is competitive with compressed feedback, but does not beat the available exact raw descriptor on raw fidelity. It also gives no important compute advantage at this graph size; actual vector extraction and search still dominate. For molecular NSPPK specifically, retain the inexpensive known exact raw feedback by default. The learned reverse option is valuable when the condition cannot be directly evaluated or no analytic constraint is available.

### Practical recommendation

1. Train a generic differentiable unordered node-set-to-vector map using actual training node sets paired with the desired condition. Test it separately on true held-out node sets; here the learned full raw map has relative L2 .28243 vs .29393 for the known truncated inverse on all 100 actual-node holdouts.
2. Use it as a soft generator-training condition objective (weight selected on train-development; avoid excessive weight). The λ5 learned affine-target auxiliary provides a successful no-hard-projector molecular arm. Keep the condition-specific exact projection as an available special case.
3. Apply a bounded minimum-change or descent correction in latent space; the known case verifiably reproduces the analytic projector. Full raw nonlinear correction can help empirical means but does not guarantee a realizable latent preimage.
4. Decode and revise the **actual** graph under graph validity constraints using node agreement and common direct/learned/hybrid feedback. When exact condition evaluation is available, do not replace it solely because an approximate learned map exists.
5. Separately test real validity, exact size, novelty, actual condition error, independent structural similarity and actual computational time. Future improvements: train the differentiable inverse on a mixture of clean real node sets and training-only generated node sets paired with their re-embedded decoded structures to better account for off-manifold proposals.

Limitations: common warm prior already knew the exact projection; inference remains conditional on q and the same 64-dimensional q-derived context, so the test is a matched continuation rather than independent cold-start general learning. No analytic projected-output constraint is used in the learned-only arms. The molecular node embeddings are lossy and condition estimates can be exploited by unconstrained latent movement; bounded refinement and independent actual graph scoring are essential. A generic learned map cannot promise exact graph preimages for arbitrary conditioning queries. Novel means absent from the saved canonical training identities, not necessarily novel to all chemistry literature. RDKit validity and N/E compliance are not evidence of synthesizability or chemical plausibility: the rendered large molecules still show substantial topology and chemistry differences from queries; mean target Morgan similarity is only about .16–.19 and raw relative L2 about .45–.47. This remains conditional generation rather than accurate molecular inversion.

## Independent validation

All 6,100 stored initial/final graph records (28 latent arms × 100 queries × 2 stages + 500 feedback rows) were independently revalidated using RDKit reconstruction, canonical novelty, exact N/E and re-embedded raw NSPPK. Recomputed raw relative L2 discrepancy was zero, maximum cosine discrepancy below 3e-8. A deterministic 10% subset (610 graph records) was transformed using the original slow raw kernel as an additional independent check; every raw feature agreed exactly. Focused regression: 10/10 tests passed, including masked gradients, permutation/padding invariance, fitted unknown affine recovery and generic projection/feedback. See compact validation JSON and paired CSVs.

## Reproducibility

Use repository root and the existing packed data, training prior and hundred-query artifacts:
```bash
export PYTHONPATH=/tmp/nodefield-py312-deps:$PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
O=.artifacts/molecular_reverse_condition
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --context-reconstruction nonlinear --nonlinear-estimator attention --fit-only
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --context-reconstruction nonlinear --nonlinear-estimator pooled --fit-only
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --context-reconstruction linear --fit-only
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --device mps --context-reconstruction sum --reverse "$O/reverse_ridge.pt" --arms exact unprojected learned exact_learned
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --device mps --reverse "$O/reverse_ridge.pt" \
  --arms learned_projected learned_projected_raw --projected-reverse "$O/reverse_projected.pt"
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --device mps --reverse "$O/reverse_ridge.pt" \
  --arms learned_projected --projected-reverse "$O/reverse_projected.pt" --projected-weight 50 --output "$O/projected_high"
python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --device mps --reverse "$O/reverse_ridge.pt" \
  --arms learned exact_learned --reverse-weight 5 --output "$O/raw_high"
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_learned_projection
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition --learned-sum-interventions unprojected learned --output "$O/evaluation_primary"
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition --arms learned_projected learned_projected_raw --interventions \
  --learned-sum-interventions learned_projected learned_projected_raw --output "$O/evaluation_projected"
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition --models "$O/projected_high" --arms learned_projected --interventions \
  --learned-sum-interventions learned_projected --output "$O/evaluation_projected_high"
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition --models "$O/raw_high" --arms learned exact_learned --interventions \
  --output "$O/evaluation_raw_high"
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_feedback
python -m conditional_node_field_graph_generator.experiments.summarize_molecular_reverse_condition
python src/conditional_node_field_graph_generator/experiments/build_molecular_reverse_conditioning_notebook.py
```
All results (raw rows, models, histories, exact conditions, generated adjacencies, timing and independent validation) are under ignored local artifacts `.artifacts/molecular_reverse_condition/`. Compact tables are archived in `molecular_results/`, and the rendered Notebook 20 presents evaluations and actual molecule drawings. Training depends on existing NodeField packed 16k and 100k training artifacts; see molecular size scaling experimental notes for their creation.

The generic projector and reverse interfaces are in `src/conditional_node_field_graph_generator/condition_projection.py` and `node_set_condition.py`. The molecular experiment is isolated in the scripts named above, without changing the production exact decoder's defaults.
