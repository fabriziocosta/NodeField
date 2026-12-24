# Learning the reverse conditioning map from unordered node vectors

A fixed additive projection assumes the conditioning vector is exactly a sum of designated node coordinates. Instead, learn a differentiable function `f({z_i}, mask)` predicting the supplied conditioning vector from the unordered node set. It can represent sum pooling as a special case, but does not assume additivity, nor depend on graph domain, motif metadata, or access to a hidden target graph. The artificial experiment supplies its original four structural parameters `[cycle_length, path_length, num_rays, ray_length]`, not a graph NSPPK target. Node coordinates are the existing fixed SVD32 local NodeNSPPK representation. Training label vectors are known parameters of the training graphs; the estimator never receives node labels, motif tags, adjacency, requested target q, or a grammar-checker score as input. Mask exposes the population size only.

`NodeSetConditionEstimator` in the common package projects each row, uses optional permutation-equivariant attention (no positional coordinates), pools masked mean, standard deviation and maximum plus logarithmic count, and predicts arbitrary conditioning vector dimension. Train-only node/condition normalizers and mild train-normalized noise on true node rows improve robustness. `normalized_prediction` and `forward` (raw condition units) are differentiable; model can be frozen for graph-feedback scoring or auxiliary inference/training. No constraint on the node sum is present. The mask excludes inactive padding. Test verifies permutation invariance and padding invariance.

## Clean actual graph reverse prediction

The original 3,072-example dataset leaves 16 old wide-design classes entirely out of fit; seed915 validation-selected test MAE .283/.210/.121/.164, Pearson .965/.970/.994/.982. A second data design uses 6,144 training examples from 192 factorial parameter classes, another 24 disjoint classdev classes only for selection, the 16 old heldout classes and 24 fresh heldout classes. All normalizers, encoder and model fit on training data. The 2-model expanded attention ensemble (seeds914/915, classdev checkpoint selection) predicts all four integer parameters correctly after rounding for every clean graph in classdev (96/96), old heldout (128/128), and fresh (192/192). This measures recovery from true node embeddings, not generated graph success.

| Reverse model (expanded) | Fresh cycle/path/rays/arm MAE | Fresh Pearson | All four integer exact |
|---|---|---|---:|
| Learned linear sum+count ridge | .219/.209/.441/.360 | .971/.954/.885/.917 | 44.3% |
| DeepSets, no attention | .140/.145/.054/.073 | .987/.978/.998/.996 | see raw metrics |
| Attention pooled ensemble | .031/.041/.036/.020 | .99944/.99897/.99945/.99974 | 100% |
| Independent judge seed916 | .053/.041/.030/.037 | .99826/.99810/.99942/.99954 | see raw metrics |

The independent judge is trained separately with a different random seed on the same train-only graphs and never optimized by the guiding ensemble; this is a useful anti-exploitation check but not fully independent information. Reverse error must still be checked on actual re-embedded decoded graphs and exact independent structure.

## Anchored latent inference guidance

For a frozen estimator ensemble and predicted node set `z0`, use normalized condition error plus ensemble disagreement and an anchored normalized displacement penalty. Optimize only the node rows, mask padding and clip each feature displacement to a fixed train-standardized radius. Retain the best objective iterate including the original. Exact grammar error is never used by the gradient or decoder. The frozen typed decoder maps the revised rows to generic labels and typed edges; connected graph realization uses only predicted scores and supplied-parameter-derived N/E. A generated vector set can lie outside the manifold of node sets realizable by graphs; low predicted condition error does **not** prove that a graph realizes it.

Original whole-set model with frozen original generic head: 32 heldout draws, baseline actual decoded grammar error42.06, anchored guidance (anchor2, radius.5, 30 steps) 38.09, anchor.25 37.63. All valid connected N/E; no exact full grammar matches in any arm. Actual re-encoded estimator MAE .966→.895/.889, node shifts .013/.016 RMSE. This is a modest improvement under a poor original decoder, not a solution. Dev on 48 seen parameter classes with an independent judge gives actual re-encoded MAE .924 baseline→.886/.876/.894 (anchor .25/2/8), 1/48→2/48 exact; anchor2 gives a reasonable conservative validation tradeoff. Detailed outputs in local artifacts.

## Matched auxiliary training test (original data)

Freeze the reverse ensemble; from the same motif-free `joint_matched` checkpoint continue generator on matched node MSE plus `w * normalized_condition_MSE`, identical steps and seeds, no exact grammar loss. Select only on dev using at most 20% increased node MSE. Original 1,000-step control vs auxiliary w=.005 (chosen on dev; .02 also tested): dev node MSE .00877→.00897, normalized condition MSE .1518→.0154; heldout node MSE .00857→.00879, condition MSE .3025→.0851. Independent judge latent MAE improves .395→.251. **Actual decoded graphs worsen:** control 1/32 exact, grammar error30.44, actual re-encoded independent judge MAE .803; selected auxiliary 0/32 exact, error36.44, re-encoded MAE .906. This is a concrete off-manifold negative control. Generator conditioning loss can improve the desired soft node-set condition while making the eventual graph less realizable. Anchor guidance and graph-level re-encoding are complementary, and final graph validity/fidelity cannot be inferred solely from latent condition loss.

## Reproduction

`python -m conditional_node_field_graph_generator.experiments.train_node_set_condition --data .artifacts/artificial_joint_set/factorial_reverse --output .artifacts/artificial_joint_set/factorial_reverse/node_set_condition --validation-split classdev --test-splits heldout fresh --steps 3200 --seeds 914 915` trains the expanded guiding models. Use seed916 and a separate output dir to make an independent judge. `--layers 0` selects the DeepSets variant. `src/conditional_node_field_graph_generator/experiments/benchmark_linear_node_condition.py` fits ridge from node sums and count, training-only, alpha selected classdev. `src/conditional_node_field_graph_generator/experiments/evaluate_node_set_guidance.py` runs baseline and anchored guidance (frozen models) on `--split dev/classdev/heldout/fresh`, takes `--models`, `--data`, `--estimators`, and `--judge` paths; `--anchors` with no values runs baseline only. `src/conditional_node_field_graph_generator/experiments/train_node_condition_auxiliary.py` performs matched generator continuations and dev-only choice, with configurable dataset/checkpoint and `--validation-split classdev --test-splits heldout fresh`. All checkpoints are in local `.artifacts/`; measured clean reverse metric summaries and initial guidance/auxiliary controls are checked in here as small JSON/CSV files. Tests `tests/test_node_set_condition.py` pass.

## Expanded factorial anchored guidance, validation and fresh confirmation

With the final expanded whole-set matched generator and proposal-adapted head, classdev has 24 entirely held-out validation classes, two draws/class. Select anchor strength from .25/2/8 by **independent estimator error on re-embedded actual candidate graphs** (not exact grammar score). Fixed radius .5, 30 gradient steps. Classdev independent re-encoded MAE baseline .460, anchor .25 .388, anchor2 .432, anchor8 .419. Corresponding exact counts 15/48,16/48,17/48,17/48 and mean grammar errors10.19,9.77,11.00,9.79. Thus select .25 by the prespecified condition-error criterion, not highest exact-class count.

Locked choice on fresh 24 classes × 2 draws: baseline 14/48 exact, grammar error10.27, independent re-encoded condition MAE .389; guided 14/48 exact, grammar error11.29, independent re-encoded MAE .373. All valid connected N/E counts. The latent guidance improves the continuous realized reverse-model criterion slightly, but not exact grammar quality. The gap between excellent reverse prediction on real node sets and uncertain latent optimization is important: differentiability alone does not guarantee membership of the realizable graph manifold. Actual graph-level re-embedding feedback and learned feasibility may still be needed.

Fresh effects are uncertain: a bootstrap over condition classes (two paired draws each) gives guided-minus-baseline exact rate delta 0, 95% interval −.146 to+.167; mean grammar error difference +1.02, interval −1.33 to+3.38; re-encoded independent condition MAE −.0162, interval −.0828 to+.0506. The locked comparison does not demonstrate a reliable graph-level benefit.

## Expanded matched auxiliary continuation

Starting from the same final expanded whole-set checkpoint, take 1,200 steps at weights 0, .005, and .02; same seeds/optimizer and frozen estimator ensemble. Select on classdev subject to node MSE ≤1.2× no-loss continuation. Weight .005 selected (its classdev condition normalized MSE .01380, control .26071; node MSE .00870 vs .00863), not .02 even when the latter has better fresh latent q error. Fresh latent condition MSE .23204→.01878, node MSE .00857→.00864. The strong latent objective improvement alone is not enough to establish actual graph quality. Both selected and control heads are adapted equally to their own generated proposal distributions before the fair actual graph comparison.

### Expanded auxiliary: equal proposal-aware head adaptation and fresh actual decoding

Train two generic heads independently from the same original clean head, on actual generated training-set proposals of matched continuation and classdev-selected auxiliary generator respectively, 2,000 equal adaptation steps. No exact checker or parameter projection in generator, adaptation, or decoder. Control and auxiliary heldout proxy graph losses after adaptation 1.420/1.358; both start near 4.98. Independent judge on generated latent vectors in fresh queries: MAE .2295 control vs .0826 auxiliary. Native typed decoding of 48 paired fresh draws:

| Model | Exact whole graph | Grammar error | Independent actual reverse condition MAE | Actual connected exact N/E |
|---|---:|---:|---:|---:|
| Matched continuation + adapted head | 19/48 | 11.02 | .3822 | 48/48 |
| Auxiliary .005 continuation + adapted head | 18/48 | 8.96 | .2770 | 48/48 |

Paired class bootstrap (24 independent conditions, average two draws per class) auxiliary-minus-control realized reverse MAE difference −.1052 (95% CI −.211 to −.016); grammar error −2.0625 (−4.50,+.188); exact rate −.0208 (−.167,+.125). **A demonstrable reduction in actual re-encoded condition discrepancy, not evidence of higher complete grammar membership**. The exact checker is evaluation only. Actual measured parameter correlation/coverage provide independent support for more precise partial structural alignment, not just a reverse model's prediction:

| Parameter | Control Pearson | Aux Pearson | Control MAE | Aux MAE | Control coverage | Aux coverage |
|---|---:|---:|---:|---:|---:|---:|
| Cycle length | .971 | 1.000 | .075 | .000 | .833 | .729 |
| Number of rays | .856 | .923 | .619 | .395 | .875 | .896 |
| Path length | .933 | .973 | .130 | .042 | .958 | 1.000 |
| Ray length | .898 | .943 | .395 | .277 | .875 | .896 |

Correlation and MAE are conditional on measurable motifs; lower cycle coverage is a real tradeoff. All-request parameter exact-rate improves for path (.833→.958), ray count (.542→.604), ray length (.438→.542), worsens for cycle (.771→.729). Classdev control13/48 vs aux14/48 exact, error10.69→9.21, reencoded MAE .414→.374. The expanded nonlinear reverse-model auxiliary, with proposal-aware re-adaptation of the graph head, yields better partial conditioning fidelity than the matched baseline. It does not by itself fully solve graph realization or establish better exact membership.

Checkpoints: `factorial_reverse/node_condition_auxiliary/{aux_0.pt,aux_0.005.pt,generic_head_control_adapted.pt,generic_head_aux_adapted.pt}`. Equal head adaptation commands:

```sh
R=.artifacts/artificial_joint_set/factorial_reverse
python -m conditional_node_field_graph_generator.experiments.train_node_condition_auxiliary --data "$R" --models "$R/models_whole" --estimators "$R/node_set_condition" --output "$R/node_condition_auxiliary" --validation-split classdev --test-splits heldout fresh --steps 1200 --weights 0 .005 .02
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_decoder --data "$R" --model-dir "$R/node_condition_auxiliary" --variant aux_0 --head-output generic_head_control_adapted --summary-name control_adapted_summary --steps 2000
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_decoder --data "$R" --model-dir "$R/node_condition_auxiliary" --variant aux_0.005 --head-output generic_head_aux_adapted --summary-name auxiliary_adapted_summary --steps 2000
python -m conditional_node_field_graph_generator.experiments.evaluate_node_set_guidance --data "$R" --models "$R/node_condition_auxiliary" --variant aux_0.005 --head-variant generic_head_aux_adapted --estimators "$R/node_set_condition" --judge "$R/node_set_condition_judge/estimator_916.pt" --output "$R/node_aux_aux_fresh" --split fresh --anchors --draws 2 --workers 4
```

Replace variant/head/output with `aux_0`, `generic_head_control_adapted`, and `node_aux_control_fresh` for the matched baseline. Use `--split classdev` and the associated output folders for validation. No further fresh-test tuning after the classdev-selected weight and fixed adaptation schedule.
