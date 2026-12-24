# Transferring conditional joint node sets to artificial composites

## Task and controls

The conditioning input is the **four explicit structural parameters** (cycle length, path length, number of arms, arm length), not a graph NSPPK vector. Exact graph population N and edge count E are computed from this supplied condition. The joint set generator uses learned node vectors and a shared learned conditional typed graph head, with no target graph, target node vectors or target graph NSPPK descriptor at inference. The motif-slot variant additionally supplies the component inventories implied by the condition; the no-motif-tag whole-set control does not. The 16 wide-protocol test parameter combinations are entirely absent from training; two independent dropout draws per condition make 32 held-out requests per arm. All parameter levels have four values.

The principal decoder uses predicted 9-class node labels, 4-class typed edge probabilities (absent plus three learned edge labels) and expected degrees. A generic connected fixed-N/E MILP maximizes typed-edge log odds with a soft degree discrepancy; if it cannot find a valid connected incumbent in time, a generic connected probability spanning-tree initializer fills the exact number of edges. No cycle/path/star construction or dedicated error function is supplied to either decoder. Search uses 96 unique candidate evaluations of actual **node** NSPPK re-encoding, matching the old Notebook 7 budget. It never uses a graph NSPPK target, realized parameter vector, motif-scaffold repair or actual grammar error to rank candidate graphs.

The dedicated label-aware ArtificialGrammar checker and separately identified realized parameter metrics are run only after each output. They identify invalid/unmeasurable motifs rather than silently assigning zero error. Exact rate and coverage are over all requests; correlations and MAE are conditional on the motif being measurable. Old notebook outputs are historical context rather than a controlled training-step/architecture ablation.

## Native generated graphs: frozen typed head

All graph-generation requests below produced connected, exact N/E graphs. Exact grammar membership is much stricter. This table uses native learned labels and typed edges; it does not use motif-count reallocation or the old endpoint edge-type convention.

| Training/model | Initial exact / 32 | Initial mean checker error | After node-only search exact / 32 | After node-only mean error |
|---|---:|---:|---:|---:|
| Historical 576 motif, matching-only | 2 | 20.56 | 0 | 33.22 |
| Historical 576 motif, realization-aware | 5 | 34.00 | 0 | 51.56 |
| Expanded 3,072 motif, matching-only | 5 | 25.00 | 0 | 34.72 |
| Expanded 3,072 motif, realization-aware | 3 | 34.09 | 0 | 50.44 |
| Expanded 3,072 whole/no motif tags, matching-only | 0 | 39.78 | 0 | 48.50 |
| Expanded 3,072 whole/no motif tags, realization-aware | 0 | 63.19 | 0 | 69.72 |

The node reconstruction error does decrease with node-only re-embedding. For the expanded matching-only motif model, node MSE .00953 → .00628, but grammar error rises 25.00 → 34.72. For the realization-aware arm, MSE .02280 → .01644 while grammar error rises 34.09 → 50.44. Node-only search even destroys the originally exact examples. Learned node vectors are therefore **not sufficient as the only reconstruction objective on this structured toy domain**. Unlike molecular NSPPK inversion, the four external semantic parameters do not define a graph embedding to re-encode and compare directly.

Motif conditioning is useful but not proof of general compositional control. The expanded motif model already predicts the correct motif inventories on all32 held-out queries; explicit q-derived count projection makes identical outputs. In contrast, the no-tag whole model produces correct motif counts on only 4/32 matching and 1/32 realization requests. Larger training data improves matching-only exact rate 2→5/32 but not mean grammar error, and no larger-data advantage is established for realization training. The frozen-decoder graph loss is an auxiliary proxy and not reliably aligned with realized grammar membership here.

Historical Notebook 7 held-out results (576 training graphs): whole native initializer 0/32 exact, mean error36.22; motif native initializer 2/32 exact, mean error15.19. The historical motif component-directed grammar-guided search gave 9/32 exact and mean error12.125: it uses direct grammar knowledge and is not a purely learned comparator. The new native joint matching method improves on the old native exact fraction (5 vs 2 out of32), but has higher mean error and more training data. It does not yet outperform the old grammar-aware procedure.

## Generic learned typed-head prior

Node-only refinement tends to introduce edges that mismatch the learned typed probabilities. In the expanded matching model the independent edge-label error component rises .94→6.88, alongside topology errors. Add a regularizer using the frozen head's typed edge/nonedge negative log probability and degree discrepancy, normalized per requested edge. This is a generic learned conditional plausibility term, not a grammar checker or parameter metric. The objective still re-embeds actual candidate node rows, and uses the same 96 candidate evaluations.

| Expanded motif method | Exact grammar / 32 | Mean checker error |
|---|---:|---:|
| Matching initial | 5 | 25.00 |
| Matching node-only | 0 | 34.72 |
| Matching node + typed-head prior .005 | **7** | **23.72** |
| Matching node + typed-head prior .02 | 6 | 24.09 |
| Realization initial | 3 | 34.09 |
| Realization node-only | 0 | 50.44 |
| Realization node + typed-head prior .005 | 4 | 34.31 |
| Realization node + typed-head prior .02 | 3 | 32.97 |
| Realization adapted-head initial | 3 | 32.06 |
| Realization adapted-head node-only | 0 | 48.00 |
| Realization adapted-head node + prior .02 | 5 | 30.59 |

A learned conditional typed-head plausibility signal is useful to stabilize node guidance here. It preserves plausible edges during the search and gives an actual 7/32 exact composite generation rate with matching-only nodes. These coefficients are exploratory, not a calibrated optimum or independent confirmatory selection.

The independent matching-only parameter metrics clarify the failure:

| Parameter | Initial coverage / all-draw exact | Node-only coverage / exact | Node+learned prior .005 coverage / exact | Prior MAE, measurable only | Prior Pearson, measurable only |
|---|---:|---:|---:|---:|---:|
| Cycle length | .375 / .375 | .344 / .344 | .438 / .438 | 0 | 1.000 |
| Path length | .750 / .750 | .719 / .719 | .750 / .750 | 0 | 1.000 |
| Arm count | .656 / .281 | .500 / .281 | .625 / .281 | 1.15 | .479 |
| Arm length (all individual arms exact) | .656 / .281 | .500 / .281 | .625 / .281 | .591 | .790 |

The perfect correlations for definable cycle/path components are largely a consequence of their requested motif inventories; low structural coverage is the real bottleneck. Both star branching and individual arm lengths remain difficult. The optional old endpoint-type convention (binary learned topology, categories deterministically assigned from predicted endpoints, no repair) is tracked separately so old and new typed-label choices can be distinguished.

## Learned condition guidance

To directly bridge semantic conditioning to graph search, a separate critic estimates `log1p(grammar_error)` from candidate graph features and the **given** four parameters. It was trained only with training classes, valid examples and generic corrupted/mismatched examples supplied supervised error labels. It does not run the grammar checker at inference. This is a learned domain-specific condition-error signal distinct from the generic typed-head prior; its training does use the toy error function as supervision.

Fixed weights .01 and .03 multiply predicted log condition error (typical node-MSE scale .01). On actual generated graphs the critic's rank correlation with independently measured error was .722, weaker than .973 on held-out synthetic corruptions; this is a meaningful distribution-shift diagnostic.

| Expanded motif method | Exact grammar / 32 | Mean grammar error |
|---|---:|---:|
| Matching node-only | 0 | 34.72 |
| Matching node + critic .01 | 0 | 28.56 |
| Matching node + critic .03 | 0 | 28.28 |
| Realization node-only | 0 | 50.44 |
| Realization node + critic .01 | 0 | 41.44 |
| Realization node + critic .03 | 0 | 41.53 |

Learned semantic condition feedback reduces the damage from node-only refinement but is not sufficient on its own at these weights. A learned graph-to-condition compatibility model is the conceptual counterpart of actual graph NSPPK re-embedding in the molecular task. The toy critic's supervision is not automatically available for arbitrary semantic conditions; treat this as a condition-specific learned reward experiment, not a general grammar repair algorithm.

Exploratory stronger critic weight .1 gives matching mean error27.69 and realization40.75 (both 0/32 exact). Combining head prior .005 and critic .1 gives matching 7/32 exact, error24.25 and realization4/32 exact, error36.75; this does not improve over the learned head prior alone (matching7/32 error23.72). Thus the more direct semantic signal helps relative to unconstrained node-MSE-only search, but the critic's training generalization to generated candidates and the generic move set remain limiting.

## Additional learned training/decoder controls

| Model and head (expanded 3,072) | Initial exact / 32 | Initial error | Node+learned-head prior .005 exact / 32 | Mean error |
|---|---:|---:|---:|---:|
| Matching nodes + proposal-adapted typed head | **7** | 24.09 | 6 | 23.66 |
| Balanced joint training of node generator + typed head | 5 | 24.75 | 5 | 23.31 |
| Realization weight .005, frozen head | 5 | 34.41 | 5 | 33.91 |
| Realization weight .015, frozen head | 2 | 35.88 | 3 | 35.34 |
| Realization weight .035, frozen head | 3 | 34.09 | 4 | 34.31 |

Adapting the head to the matching-only generated proposals improves native exact class from 5 to 7 of32 without changing the matching node generator. However, the auxiliary realization objective's improvements on graph loss and node RMSE do not reliably generalize to exact reconstructed topology. A balanced joint head/node optimization yields no established exact-class gain on these requests. Generic head prior helps retain or slightly improve structure; pure node search has zero exact output in every measured variant. These are held-out parameter-class experiments on one deterministic data split, not evidence of robust population-level generalization across arbitrary grammars.

## Known-condition-checker oracle feedback (not learned generation)

As an explicit diagnostic, replace the learned critic by the **actual dedicated ArtificialGrammar checker** within generic candidate ranking and use the matching-only node generator with its adapted learned decoder. The objective combines node re-embedding MSE with .1 × log1p(actual checker error). This is deliberately privileged condition feedback: no hand-built graph, template construction, component scaffold or grammar-directed repair is used, but the checker does participate in scoring. It cannot be advertised as a learned generation result or transferred to a domain without a known checker. The experiment probes whether the same latent proposal and generic move set can exploit direct condition feedback.

| Initializer / search | Candidate budget | Exact / 32 | Mean grammar error | Node MSE |
|---|---:|---:|---:|---:|
| Matching + adapted head (initial) | 0 | 7 | 24.09 | .01082 |
| Node-only | 96 | 0 | 36.00 | .00701 |
| Node+known checker (oracle score) | 96 | 8 | 21.19 | .00961 |
| Node-only | 256 | 0 | 48.75 | .00525 |
| Node+known checker (oracle score) | 256 | 9 | 18.50 | .00863 |

Even the oracle checker with 256 evaluations gives a modest gain from 7 to 9/32 exact and leaves substantial structural errors. This is an upper-bound **information** diagnostic, not a globally optimal reconstruction bound: the generic search neighborhood remains difficult to explore for structured composites. The historical grammar-directed method's 9/32 at 96 evaluations used domain-specific structural moves; compare separately. In contrast, more pure node-only search makes the actual condition progressively worse despite continually improving its own latent objective.

## Artifacts and reproduction

The executed generation results, independent re-scoring and sample renderings are in `.artifacts/artificial_joint_set/wide/`; each `reconstruction*` run has `generation.json`, `summary.csv`, `parameter_summary.csv`, `parameter_measurements.csv`, `generated_gallery.png`, `parameter_verified_summary.csv` and `validation.json`. The aggregate `reconstruction_comparison.csv`, `reconstruction_parameters_verified.csv`, `legacy_comparison.csv` and `comparison_gallery.png` summarize actual archived graphs, including failure coverage and a deterministic (not success-selected) view of held-out queries.

Primary examples:

```shell
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction --variants joint_matched joint_realizable --draws 2 --budget 96 --workers 4 --project-counts
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction --models .artifacts/artificial_joint_set/wide/models_whole --variants joint_matched joint_realizable --draws 2 --budget 96 --workers 3 --output .artifacts/artificial_joint_set/wide/reconstruction_whole
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction --variants joint_matched joint_realizable --draws 2 --budget 96 --workers 4 --endpoint-types --learned-priors .005 .02 --output .artifacts/artificial_joint_set/wide/reconstruction_regularized
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction --variants joint_matched joint_realizable --draws 2 --budget 96 --workers 4 --critic-path .artifacts/artificial_joint_set/wide/critic.pkl --critic-weights .01 .03 --output .artifacts/artificial_joint_set/wide/reconstruction_critic
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction --variants joint_matched --head-variant generic_head_matched_adapted --draws 2 --budget 96 --workers 4 --critic-path known_checker --critic-weights .1 --output .artifacts/artificial_joint_set/wide/reconstruction_known_checker96
python -m conditional_node_field_graph_generator.experiments.summarize_artificial_joint_reconstruction
```

All reconstruction searches retain exact N/E, connectivity, immutable predicted node labels (permutation within equivalent labels allowed), no fabricated topology, and actual candidate-evaluation budgets. The known-checker oracle is explicitly opt-in and never part of the learned-primary method.

## Final on-policy learned condition feedback and larger cheap move pool

A second condition critic is trained on the original train-class data plus actual learned initializers from **seen training condition classes** and generic rewires/relabels of those initializers (192 seen initial graphs + 3,072 nearby candidates). No held-out graph or checker result is used to fit it. The frozen critic's rank correlation on independent seen generated candidates improves .890→.989; on held-out generated records .873→.968 (these are diagnostic evaluations, not training). This addresses the proposal-distribution mismatch of the first synthetic-corruption critic.

The on-policy critic alone still fails to preserve exact graphs. Combining it with the adapted matching head's typed likelihood and broader **generic** candidate screening is more promising. Sample a four-times larger generic relocation/swap/relabel move pool, filter connectivity/duplicates, and rank cheaply using the learned typed likelihood + learned condition critic. Interleave 25% uniform exploration. Only the selected candidates consume the unchanged 96 expensive node re-embedding evaluations. All moves are generic; no grammar repair, parameter-specific candidate construction or actual checker enters this learned search.

| Matching-adapted generator, actual held-out | Exact / 32 | Mean grammar error | Node evaluations |
|---|---:|---:|---:|
| Initial | 7 | 24.094 | 0 |
| Pure node search | 0 | 36.000 | 96 |
| Node + typed head .005 | 6 | 23.656 | 96 |
| Node + on-policy critic .03 | 0 | 27.531 | 96 |
| Node + on-policy critic .1 | 0 | 27.063 | 96 |
| Node + head .005 + on-policy critic .03 | 8 | 21.563 | 96 |
| On-policy critic .1 + screened move pool (no head prior) | 2 | 17.375 | 96 |
| On-policy critic .03 + screened move pool (no head prior) | 2 | 17.781 | 96 |
| **Node + head .005 + on-policy critic .03 + screened move pool** | **11** | **15.094** | **96** |

The final combined screened arm gives 34.4% exact full-grammar membership on 32 held-out requests versus 21.9% in the adapted initializer, with all32 exact N/E and connected. It uses on average 1,283.5 cheap critic-ranked candidate scores (1,873.8 generic moves generated before filtering) and 96 actual embeddings, median wall time .646 s. It improves upon the actual-checker generic search at 96 and 256 budgets (8/32 and 9/32 exact respectively), although the older grammar-directed repair's mean error12.125 remains below this method's 15.094. This is an exploratory same-held-out comparison of several algorithmic variants, **not** an independent confirmation after method selection.

The final independent parameter metrics:

| Parameter | Coverage | Exact over all draws | MAE among measurable | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|
| Cycle length | 26/32 (.8125) | 26/32 (.8125) | 0 | 1.000 | 1.000 |
| Path length | 29/32 (.9063) | 29/32 (.9063) | 0 | 1.000 | 1.000 |
| Arm count | 23/32 (.7188) | 17/32 (.5313) | .783 | .576 | .855 |
| Individual arm length | 23/32 (.7188) | 13/32 (.4063) | .735 | .716 | .770 |

The improved cycle/path coverage and branching control are meaningful beyond node-count matching. Their perfect measurable-only cycle/path correlations remain partly due to the supplied motif inventories. There is still a substantial failure rate and arm inconsistency.

### Cheap learned postselection

Select initial vs already-generated 96-evaluation candidate using only lowest **frozen learned** on-policy predicted log error, tie to initial. A two-search portfolio expends 192 actual embeddings, explicitly not compute matched to one search. The initial candidate is already available and costs no additional node search. Selection is done before the independent actual checker.

| Available search candidate(s) | Actual node eval | Initial selected | Search candidate(s) selected | Exact / 32 | Mean error |
|---|---:|---:|---|---:|---:|
| Unscreened combined prior+critic | 96 | 11/32 | 21/32 | 8 | 21.563 |
| Screened critic-only .1 | 96 | 0/32 | 32/32 | 2 | 17.375 |
| Screened combined prior+critic .03 | 96 | 3/32 | 29/32 | 11 | 15.094 |
| Unscreened combined + screened critic-only portfolio | 192 | 0/32 | 2 unscreened, 30 screened | 3 | 17.063 |

Postselection with the learned critic does not improve the discrete exact results over the selected standalone method; lower predicted continuous condition error can still sacrifice exact membership. The useful gain comes from the **joint learned plausibility + on-policy condition feedback + larger generic move candidate pool**, not a posthoc use of the true error checker.

Final run paths: `reconstruction_onpolicy`, `reconstruction_onpolicy_screen`, `reconstruction_onpolicy_combined_screen`, and `reconstruction_postselection` under the same artifact root. Run `src/conditional_node_field_graph_generator/experiments/postselect_artificial_joint_reconstruction.py` to reproduce the cheap selection from frozen outputs. All output graphs independently rescored with the exact checker; all hard counts/connectivity and candidate budget caps checked. The two focused generic decoder and critic screening tests pass.
