# Learned graph-conditioned error critic (no grammar oracle at inference)

For molecular generation the raw requested NSPPK descriptor provides direct graph-space feedback. Artificial q instead contains semantic structural parameters, so there is no raw target graph vector to compare. Fit a generic learned compatibility/error regressor `C(G,q)` supervised by the existing independent exact grammar error **during training only**. It is not hard grammar repair and never calls the checker during prediction.

Training uses the expanded 3,072 actual training graphs on 48 classes only. For each graph, generate generic random edge relocations, label swaps/flips, mixed edits and edge-type perturbations preserving total N/E, plus mismatched training-class conditions of identical N/E when available. The original graph is included. 18,048 examples result (valid/invalid). Input comprises 210 cheap generic features: raw q, node/edge counts, connected-component count, node label histogram, degree histogram, typed pair/degree counts, per-type induced connectivity and within/across-type degree histograms. There is no direct realized-cycle/path/star measurement or grammar discrepancy feature. HistGradientBoostingRegressor predicts `log1p(exact_grammar_error)`, clamped nonnegative at inference. No latent or encoder fitting changes.

Validation uses independently sampled dev graphs from the training classes with analogous perturbations. The 16 held-out classes are evaluated only after the actual model is saved/frozen, on original/corrupted/mismatched graphs with the same generic procedure. Thus these scores measure generalization to perturbed graphs, not success on reconstructions or generated graphs themselves.

| Set | Examples | Rank corr. predicted vs actual log error | Valid vs invalid AUROC | MAE log error |
|---|---:|---:|---:|---:|
| Training | 18,048 | .986 | .997 | .154 |
| Dev | 2,256 | .982 | .996 | .171 |
| Held-out class | 728 | .973 | .992 | .265 |

On held-out examples, mean predicted error for actual valid graphs is .472 versus 3.078 for invalid graphs. To specifically test whether the model has learned more than N/E, score every true held-out graph under the correct q and every other wide class with identical N/E. Of 752 such comparisons, the correct q receives lower estimated error in **100%**; among 176 comparisons where both conditions are held-out classes, also 100%. Mean predicted log-error separation is 2.75. This is conditional discrimination on true graphs, not evidence that the critic will automatically steer a search into realizable graphs. That must be tested downstream on reconstructed graphs using the exact independent metric solely for evaluation.

Model fit plus held-out diagnostic took ~5.27 s (before additional exhaustive same-N/E diagnostic); one 32-candidate inference batch took ~7.85 ms on CPU with one thread. The checker is not invoked by `ArtificialCritic.predict`, `predict_graphs`, or generic feature extraction. A focused test substitutes a checker raising an exception and verifies critic prediction succeeds. Two critic tests and two independent parameter-metric tests pass.

```sh
python -m conditional_node_field_graph_generator.experiments.artificial_joint_critic
```

Saved model and metrics: `.artifacts/artificial_joint_set/wide/critic.pkl`, `critic-summary.json`, `critic-hard-negative-summary.json`. `load_critic(path).predict(labels, adjacencies, q, edge_types=None)` broadcasts fixed labels and q over candidate batches, emitting nonnegative predicted log error. Edge types are optional; if omitted they follow the visible endpoint-type convention. The exact checker remains a separate evaluation function.

## On-policy augmentation (actual generated training-class graphs)

The initial critic was trained primarily on authentic graphs with artificial corruptions; actual learned decoding can produce a different distribution. Adapt it using the fixed `joint_matched` generator and `generic_head_matched_adapted` typed decoder, with four independent draws for each of the 48 **seen training classes only** (192 initial actual graphs). Decode via the generic typed MILP at exact requested N/E, using no checker or grammar topology in proposal or decoding. For every initial graph, make 16 generic local edge rewires and edge-type changes (1–3 changes, fixed N/E and predicted node labels), then evaluate the independent checker solely to supply training labels. The 3,264 generated/neighbor examples receive weight 8 versus weight 1 for the original 18,048 examples. Train a new regressor independently; the baseline critic remains untouched. Save the new critic before generating any post-fit validation examples.

Fit completed in 24.5 seconds (four CPU workers), including actual generated graph acquisition. Evaluate independent actual seen-class generation seeds (two draws/class, eight generic neighbors each) and already archived held-out reconstruction graphs after model freeze. Duplicate archived initial graphs across method arms are removed in the unique-graph result.

| Evaluation | Examples | Baseline rank Spearman | Adapted rank Spearman | Baseline log-error MAE | Adapted log-error MAE |
|---|---:|---:|---:|---:|---:|
| Independently generated seen-class seeds + neighbors | 864 | .890 | .989 | .289 | .117 |
| Previously generated held-out archive, all records | 128 | .873 | .968 | .442 | .310 |
| Previously generated held-out archive, unique (q, graph) | 89 | .852 | .965 | .457 | .307 |
| Held-out native node-search outputs only | 32 | .772 | .965 | .559 | .395 |
| Held-out learned-prior node-search outputs only | 32 | .919 | .983 | .398 | .268 |

The archived held-out results come from `reconstruction_matched_adapted/generation.json`; they are not used in fit. These improved post-fit estimates of actual reconstruction error still do not by themselves demonstrate better graph search, which is a separate matched inference experiment. Model: `.artifacts/artificial_joint_set/wide/critic_onpolicy.pkl`; summary `critic-onpolicy-summary.json`; same `load_critic` API. Reproduce with `python -m conditional_node_field_graph_generator.experiments.artificial_joint_onpolicy_critic`.
