# Exploratory decoder-aware reverse-map calibration

Separate experiment; the primary molecular reverse-conditioning results and Notebook 20 are frozen. This addresses the **distribution-shift** limitation: the original learned differentiable map is trained on true graph node rows, whereas the generated latent node sets may not be realizable. A condition estimate can be accurate on clean nodes yet fail to predict the descriptor of the graph that the typed integer decoder actually realizes.

## Design

Freeze the packed-100k warm generator and typed decoder. Use 1,200 distinct packed training condition indices and a separate 256 train-development condition indices (random split subset, not independent scaffold split), both disjoint from the actual 100 held-out test queries. For each, generate a native node set and a second node set perturbed using seeded isotropic noise (standard deviation .08) followed by the known exact affine projection. Decode with the same adaptive chemistry/N/E solver used in held-out generation, and re-embed the actual decoded graph with the raw NSPPK vectorizer. These actual raw output conditions, divided by node count, supervise the reverse predictor. The conditioning input q is not given to the reverse map.

Train a residual correction on the frozen clean-node pooled random-feature representation. Because the pooled output is a linear layer, the ridge residual coefficients can be added directly to the old output coefficients, preserving end-to-end differentiability. Select ridge alpha from 1, 10, 100, 1,000 and 10,000 by true **decoder-realized** raw relative L2 on train-development pairs only.

Test identical warm latent proposal seeds and 100 held-out raw NSPPK queries. Compare the existing warm native output, existing clean-node learned inverse refinement, and decoder-aware learned inverse refinement. Both refinements use the unchanged 30-step bounded gradient procedure (anchor 2, radius .25, learning rate .02) and preserve the known affine sum. All arms subsequently use the same actual typed decoding and exact raw + node + feasibility search budget 64.

The decoder-aware reverse map is for **latent-space correction**, not actual graph-candidate scoring, because it is trained on generated latent node sets, not re-embedded graph node sets. This is an exploratory test of whether differentiable prediction of the expected realized descriptor helps bridge the discrete decoder.

## Train-development diagnostics

All 2,912 native/perturbed decoder pairs were chemistry-valid (2,400 train, 512 train-dev). Mean actual decoded raw condition error relative to the requested condition is .49300 on train-dev. The original clean reverse map predicts the actual decoded raw condition with relative L2 .43652; the selected decoder-aware model reduces it to **.38404 (12.0% relative improvement)**. Alpha 1,000 was selected solely on train-dev predicted realized error. The resulting predictor is worse at merely predicting the requested condition (.34127 vs .29432)—expected, because its supervision now represents the discrete decoder's actual output, not the ideal input. The fitting stage took .33 s after actual graph pair collection (approximately 2 minutes).

## Held-out predictive fidelity

The trained estimator generalizes to the actual decoded graph conditions of 100 held-out native warm node sets. Its error relative to the **actual initial decoded graph raw descriptor** is .39428, vs .45486 for the original clean-node reverse map. The paired improvement is −.06057 (95% query bootstrap [−.07077, −.05084]), a 13.3% relative reduction. On the decoder-aware-refined latent sets, the corresponding prediction errors are .39833 and .45455. These are post-generation diagnostic labels, not inputs or held-out model selection.

## Actual generated molecule quality

All rows have 100/100 valid, novel and exact N/E molecules. Actual condition/structure metrics are calculated after the common 64-candidate reconstruction budget.

| Warm model latent intervention | Actual NSPPK cosine | Actual raw relative L2 | Target Morgan | Actual structural-profile error | Median latent s |
|---|---:|---:|---:|---:|---:|
| Native reference (primary run) | .88626 | .46552 | .16338 | .11621 | .00051 |
| Native exact replay (exploratory run) | .88625 | .46549 | .16332 | .11628 | .00043 |
| Clean-node reverse refinement (primary run) | .88976 | .45377 | .18135 | .11355 | .01797 |
| Decoder-aware reverse refinement | .88655 | .46490 | .16096 | .11421 | .01347 |

The new estimator predicts actual decoder descriptors substantially better, but **does not materially improve end-to-end molecular generation relative to the native warm model** under the current bounded latent gradient algorithm. The observed graph quality is worse than the original clean reverse refinement in NSPPK and Morgan means. Query-paired raw L2 change versus simultaneous native replay is −.00058 [−.00457, +.00352]; versus the clean-node inverse refinement it is +.01113 [−.00315, +.03134]. Morgan change versus clean inverse refinement is −.02039 [−.04916, +.00149]. All actual generation intervals include zero. Median decoding/search wall times from the two runs are not directly comparable because other concurrent workloads differed.

Independent verification re-embedded every stored exploratory initial/final graph (600/600 valid, novel, exact N/E), agreed exactly on raw L2, and agreed exactly with the original slow raw transform on the 60 deterministic reference checks. Native replay preserved 198/200 initial/final adjacencies from the prior run; the tiny difference is consistent with the discrete time-limited decoder/search. The same seed and query packets were used.

**Lesson:** fitting a differentiable inverse to actual realized graphs reduces predictive distribution shift. But prediction accuracy alone does not guarantee a useful gradient for a discontinuous integer graph decoder. A more directed future approach could learn the local response of the decoder to feasible latent perturbations, or alternate learned candidate proposals and actual condition-aware graph revision. Retain the primary clean-map and exact condition baselines. Do not claim this exploratory calibration improves generated molecular quality.

## Reproduction

```bash
O=.artifacts/molecular_reverse_condition/decoder_aware
python -m conditional_node_field_graph_generator.experiments.experiment_molecular_decoder_aware_reverse --train 1200 --dev 256 --workers 5
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition --arms warm_exact --interventions warm_exact --gauss-steps 0 \
  --reverse "$O/reverse_decoder_aware.pt" --output "$O/evaluation" --workers 5 --budget 64
python -m conditional_node_field_graph_generator.experiments.experiment_molecular_decoder_aware_reverse --summarize-only --workers 5
```

The original primary artifacts must exist. Compact results are stored in `molecular_results/decoder_aware/`; trained residual model, pairs, actual raw graphs and per-query scores remain in the ignored local artifact directory.
