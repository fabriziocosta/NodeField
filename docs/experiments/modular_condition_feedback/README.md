# Modular conditioning feedback: molecular exact NSPPK, learned critic, hybrid

**Question:** can a common generation architecture accept arbitrary conditioning vectors and switch or combine the exact descriptor feedback and a generic learned conditional critic? Does doing both help real molecular graph generation?

## Architecture

`src/conditional_node_field_graph_generator/joint_set.py` and `typed_graph_head.py` now contain the shared conditional set generator and generic typed graph head. The existing molecular and artificial adapters retain their own data and condition semantics. The molecular checkpoint supplies an additive root-sum goal; the artificial model has ordinary non-additive output coordinates. An explicit `context_reconstruction="none"` diagnostic bypasses the projection while retaining the same checkpoint conditioning features. That is a controlled ablation, not a model trained without the constraint.

`src/conditional_node_field_graph_generator/condition_feedback.py` composes independently defined feedback terms over a candidate batch:

- `DirectDescriptorFeedback`: compare the actual candidate descriptor against the supplied descriptor.
- `ScalarErrorFeedback`: score a candidate with a nonnegative learned (or exact scalar) conditional error. Its squared residual encodes the actual scalar loss, not the square of that loss.
- `ConditionFeedback`: combine weighted terms and supply the generic reconstruction objective with numeric residuals, targets and weights.

Chemical validity, inventory, node-vector prediction and graph decoder are not part of the feedback interface. The same candidate can receive a direct error, critic error, or both; arbitrary semantic parameter conditioning uses a critic without an additive NSPPK goal. The molecular production pipeline exposes the mode and critic path, with train-development calibration and an explicit hybrid weight. Previous checkpoints and legacy direct search results are checked for equivalence.

## Molecular critic and protocol

The learned conditional target is mean mismatch in normalized structural profiles (typed inventory, degree/valence and label-degree histograms, typed edge profiles, shortest-path distribution and topology statistics), not the scalar raw NSPPK L2/cosine. The source molecule is used **only during training** to construct labels, and separately during independent evaluation. The critic sees the supplied q and candidate graph features. A generic supervised critic backend is reusable with alternative feature adapters/label targets.

The primary critic trains on 4,000 genuine molecules from the appended 100k training pool with valid edge relocations and bond edits and same-N/E hard mismatches (15,974 training candidates). Independent development: 800 training-pool molecules, 3,178 candidates. Current 138 held-out query scaffolds are excluded from all source molecules. Training took ~20.7 seconds. Its structural-error rank correlation on dev is .938 vs .894 for direct distance; among 226 within-query candidate pairs with comparable exact distance, learned critic correctly ranks actual structural error 88.1%, direct distance 65.9%. Predictions and raw distance are nevertheless strongly correlated (.932). This is complementary ranking information, not statistical independence.

The train-dev calibration matches the mean predicted structural error to the mean squared relative NSPPK L2 (scale 2.89468). The primary hybrid splits conditional score weight 50/50. All arms retain node-vector MSE, existing feasibility and connectivity/valence/immutable typed inventory constraints; nothing else is tuned by mode. The positive/negative labels do not derive from the scalar raw NSPPK distance. The paired generation benchmark uses saved 100k-model proposals and identical initial graphs for 100 distinct held-out real molecules, same seed and 64 exact candidate evaluations. The direct arm recovers all 100 saved baseline adjacency matrices bitwise; eight independent pre-refactor HEAD 00e943d executions reproduce complete search traces, final adjacency, loss, and evaluation counts exactly. Four actual artificial critic+prior cases likewise reproduce their earlier graphs, errors and budgets exactly.

## Primary matched 100-query result

| Conditional feedback | Valid novel exact N/E | Mean cosine ↑ | Raw L2 ↓ | True structural-profile error ↓ | Morgan ↑ | Predicted critic error ↓ | Median search s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct NSPPK | 100/100 | .88643 | .46518 | .11575 | .16306 | .08209 | .391 |
| Critic-only | 100/100 | .88293 | .47474 | .11423 | .15551 | .07402 | .424 |
| 50/50 hybrid | 100/100 | .88555 | .46827 | .11517 | .15806 | .07629 | .418 |

All three have 100 distinct valid novel outputs. Compared with direct, the critic-only exact L2 error increases .00956 (paired 95% bootstrap CI .00504–.01429); the true structural change −.00153 has CI −.00440 to +.00125. Hybrid actual L2 increases .00309 (CI approximately 0 to +.00674); true structural change −.00058 (CI −.00270 to +.00149), Morgan similarity change −.0050 (CI −.01317 to +.0020). Its own predicted error improves, but no clear independent actual improvement is established. The learned score improves its proxy target within the search more reliably than it improves held-out genuine structure. Direct remains the appropriate default. The prespecified sensitivity, alternative supervision and on-policy variants below confirm the limitations and quantify a small structural tradeoff.

**Key modular distinction:** exact additive node constraints can be retained across all three feedback modes, as they are in this matched test; a critic-only search does not imply a no-additive trained generator. For arbitrary semantic conditions, the same generic set architecture and scalar error interface work without an exact descriptor/sum constraint, as demonstrated previously by the four-parameter artificial benchmark.

Reproducibility: see [PROTOCOL](PROTOCOL.md), [BACKBONE](BACKBONE.md), and the rendered [Notebook 18](../../../notebooks/experiments/18_modular_condition_feedback.ipynb). Local artifacts live in `.artifacts/molecular_hybrid_feedback/` and `.artifacts/molecular_size_scaling/molecular_critic/`. To fit the molecular critic run `python -m conditional_node_field_graph_generator.experiments.molecular_condition_critic`. In the molecular pipeline add `--feedback-mode hybrid --feedback-critic .artifacts/molecular_size_scaling/molecular_critic/critic.pkl --feedback-direct-fraction .5`; the scale is loaded from the frozen train-dev summary. `direct` remains the exact legacy default.

## Sensitivity, alternative supervision and on-policy refinement

| Learned critic; direct fraction | Mean cosine ↑ | Raw L2 ↓ | True structural error ↓ | Morgan ↑ | Valid novel |
|---|---:|---:|---:|---:|---:|
| Exact direct baseline | .88643 | .46518 | .11575 | .16306 | 100/100 |
| Structural critic; .25 | .88542 | .46861 | .11425 | .15672 | 100/100 |
| Structural critic; .50 | .88555 | .46827 | .11517 | .15806 | 100/100 |
| Structural critic; .75 | .88630 | .46613 | .11524 | .15950 | 100/100 |
| Morgan-target critic alone | .88217 | .47775 | .11669 | .15837 | 100/100 |
| Morgan-target critic; .50 | .88393 | .47191 | .11697 | .16091 | 100/100 |
| On-policy structural critic alone | .88297 | .47459 | .11284 | .15591 | 100/100 |
| On-policy structural critic; .50 | .88432 | .47061 | .11401 | .15695 | 100/100 |

All use the same stored 100 starting graphs and 64 evaluation budget. For structural-hybrid direct fraction .25 the exact L2 change is +.00343 (95% paired interval +.00011 to +.00719); .75 +.00095 (−.00146 to +.00348). Neither establishes a true structural or Morgan improvement. The alternate critic supervised on true `1 − Morgan similarity` (reference used only for training labels) has dev rank .921, yet the hybrid worsens actual raw L2 by +.00673 [.00338,.01054] without reliable Morgan gain. Its critic-only arm decreased existing learned-feasibility violations by 2.62 [−5.03,−.68], but all methods are already chemically valid and it worsens descriptor fidelity.

The final on-policy structural critic puts 8× weight on 1,535 candidates generated from 192 actual seen-training queries and their valid local edits, alongside the 15,974 original training candidates. Development uses 64 independently selected scaffold-disjoint seen molecules and 512 candidate graphs. It improves rank of true structural mismatch from .589 to .845 and MAE .0301→.0186 on these generated dev graphs. The calibration (2.42280) is fixed on these dev rows. 53.8 seconds to acquire and fit. No held-out graph is used in fit or calibration.

This is the first clear *target-specific tradeoff*: critic-only true structure error changes −.00291 (paired 95% interval −.00557 to −.00047), exact raw L2 worsens +.00941 [.00525,.01369]. On-policy 50/50 hybrid changes structure error −.00174 [−.00375,−.00001] (small, borderline interval in this exploratory follow-up), but raw L2 worsens +.00542 [.00196,.00921] and Morgan mean changes −.00611 [−.01386,.00095]. We have evidence that the learned signal contains structural information not fully captured by the direct distance, not evidence that combining both yields uniformly better reconstructions. Keep direct NSPPK as the default when matching the requested NSPPK vector is the task. Select an alternative objective according to separately specified downstream needs, and validate it on independent queries.

The generated-pool diagnostics reinforce the distinction: on 100 actual generated molecules the structural-profile critic ranks true structural mismatch with Spearman .791 vs .018 for raw distance *across queries*, and on 112 within-query comparable-distance candidate pairs it ranks true structure correctly 72.3% vs 61.6% for raw distance. These rankings are not sufficient evidence for an improved search objective; the matched reconstruction experiment is the meaningful test.

## Example public and production API

```python
from conditional_node_field_graph_generator import (
    ConditionalJointSet, TypedGraphHead, ConditionFeedback,
    CandidateFeedbackBatch, DirectDescriptorFeedback, ScalarErrorFeedback,
)
# The caller supplies a batch of candidate graphs, the condition, and any
# shared computed descriptors. No scorer needs a hidden reference graph.
feedback = ConditionFeedback([
    DirectDescriptorFeedback(q, weight=0.5),
    ScalarErrorFeedback(predict_condition_error, weight=0.5,
                        scale=train_dev_calibration, name="critic"),
])
# feedback.encode(candidate_batch) returns the objective's numeric features;
# feedback.search_kwargs() returns the matched target and feature weights.
```

For molecular generation set `--feedback-mode direct`, `critic`, or `hybrid` in `conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline evaluate`. For critic/hybrid supply `--feedback-critic PATH`; `--feedback-scale` optionally overrides the calibrated artifact's scale, and `--feedback-direct-fraction` explicitly sets the direct share of conditional weight. The feasibility and node-set terms remain independent. The fitted critic is loaded once per worker from an artifact path. Old scripts/checkpoints remain import-compatible.

## Verification and deliverables

Independent validation recomputed the original graph NSPPK, true structural profile error, Morgan similarity, learned critic score, and original feasibility penalty for **1,600 graph records** across the primary, sensitivity, Morgan and on-policy runs (including their repeated initial/direct controls). Every record is chemically valid; matched starts and fixed 64-evaluation caps verified. The maximum cosine difference is 1.4e-8 and other measured differences zero. Current focused molecular/artificial/re-encoding regression suite: **201 passed, 2 skipped** (unavailable PubChem fixtures). See [critic training and diagnostics](MOLECULAR_CRITICS.md), [matched search and timing](MOLECULAR_SEARCH.md), and [machine-readable summary](summary.json). Notebook 18 is executed in py312 and contains actual generated molecule grids, paired comparisons, sensitivity and alternative critic results.
