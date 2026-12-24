# Learning the reverse mapping: graph NSPPK → requested structural condition

A conditional generator may take an arbitrary semantic vector, not itself a graph embedding. To recover a graph-space feedback signal, learn a reverse map from the actual candidate graph's embedding to that condition. This experiment uses the artificial four-coordinate condition `(cycle length, path length, number of rays, ray/arm length)` but the estimator API accepts arbitrary continuous multioutput vectors. **No motif-specific interpretation, graph constructor, grammar checker, node-role tags or source graph is used by the reverse predictor at inference.** Training regression labels come only from the known conditioning vectors of valid source graphs. We never assign invalid synthetic graphs their source condition as a regression target.

## Representation and evaluation protocol

Use actual graph-level structural NSPPK (`radius=2, distance=4, connector=1, nbits=11`, 2,048-dimensional raw counts) on the original integer-labelled, typed graphs. The equivalent optimized string-label hashing path matches the reference bit-for-bit (32 initial + 64 independently selected graphs per data protocol). The selected relative-log descriptor view divides raw count coordinates by known graph size, applies log compression, and retains explicit node/edge-count coordinates separately; no structural parameter or motif statistic is inserted as a feature.

Two data protocols:

- **Wide original:** 3,072 training graphs on 48 classes; independent 384 seen and 128 graphs from 16 entirely held-out parameter classes. Selection holds out 12 of the 48 training classes internally, preferring balanced coordinate levels and same-N/E companions. Models are fit on the remaining 36 classes, and validation uses omitted class graphs plus separate dev draws. Refit chosen hyperparameters on all 48 training classes only.
- **Expanded factorial:** 6,144 training graphs on 192 classes, independent seen 768, off-design `classdev` 96 on 24 excluded classes for model selection, original heldout 128 on 16 excluded classes, and fresh test 192 on 24 additional entirely untouched classes. Model selection gives equal weight to normalized MAE in the inner omitted-class validation and explicit classdev validation; no classdev/fresh/old-heldout graph is used for fitting. The fresh test is evaluated only after the selected model is persisted.

Candidate model families include ridge, kNN, RBF kernel ridge, tree ensemble, SVD+boosting and SVD+MLP. Both protocols independently select RBF kernel ridge (`relative_log` descriptor, gamma = 0.5 / median training pair squared distance, alpha=.01) using class-disjoint validation alone. The baseline uses only exact graph N/E coordinates, assigning mean training condition at those counts. This is deliberately a strong empirical size-only shortcut control. Report per-coordinate MAE/correlation, nearest known level accuracy only as a diagnostic (inference stays continuous), all-four exact rounded rate, and exact rounded class-mean rate. Normalize each coordinate error by that coordinate's observed training range (3 for each of these four parameters).

## Reverse estimation of actual valid held-out graph conditions

| Protocol/split | Graphs | Classes | Normalized MAE (reverse / N/E baseline) | All four rounded exact (reverse / N/E) | Class-mean all four rounded exact |
|---|---:|---:|---:|---:|---:|
| Wide original, heldout | 128 | 16 | .1139 / .2604 | 39.1% / 0% | 62.5% |
| Expanded factorial, old heldout | 128 | 16 | .0944 / .2813 | 56.3% / 0% | 75.0% |
| Expanded factorial, fresh | 192 | 24 | .0957 / .2623 | 55.7% / 0% | 83.3% |

Expanded factorial fresh per-coordinate numeric MAEs: cycle .298, path .290, arms .294, arm length .266. Pearson correlations are .934, .924, .944, .952 respectively. All parameter combinations were excluded from fit. The model's good performance cannot be attributed just to knowing the graph size: when restricted to variation among graphs at identical exact N/E, fresh within-count demeaned Pearson correlations are .929, .931, .932, .910 (size-only prediction is constant within groups). Score every true held-out graph against the correct condition and all known alternative parameter vectors with the same N/E: reverse normalized squared error ranks the true condition lower in 94.68% of 752 wide pairs, 97.65% of 1,784 expanded old-heldout pairs, and **98.69% of 2,528 fresh pairs**. This strongly supports information beyond graph size, while not asserting injectivity of NSPPK or perfect identification of arbitrary graph conditions outside the trained range.

## Off-manifold compatibility support, separate from the vector predictor

Train a contrastive probability of authentic graph-condition pairing, using known authentic train graph/q pairs, hard mismatched training q of the same N/E, and lower-weight generic graph edits (edge relocation, degree-preserving swap, node-label swap, edge-type change). No grammar error or realized parameter values are used as training labels. Descriptor-preserving edits are skipped. Edited graphs are weak provenance negatives, not asserted semantically invalid graphs; some may accidentally remain valid. The reverse regression itself never learns a condition from an edited graph. The support model uses SVD96 of generic log-relative graph descriptors, explicit q, cross-fitted class-out reverse predictions/residuals, generic low-dimensional interactions, and descriptor reconstruction remainder; a histogram gradient boosting classifier predicts pair support. Reverse predictions used during support training are four-fold class-out, avoiding artificially in-sample residuals, and a separate final ridge predictor is refitted on train classes for support inference.

Expanded support has 15,121 training pair examples (3,072 authentic source graphs, hard mismatch pairs, 6,144 generated edits of which only non-identical descriptors retained). Wide support has 10,868 pair examples. On the expanded heldout/fresh authentic-vs-mismatch/corruption provenance task, combined AUROC .861/.850; restricting to correct authentic q versus same-N/E mismatch AUROC .978/.972, within-source pair ordering 98.44%/97.92%. Wide heldout combined AUROC .756 and same-N/E AUROC .879. These measure source compatibility and not exact grammar validity.

## Off-manifold actual generated-graph diagnostic

Evaluate frozen expanded reverse and support predictors on 298 unique actual generated graphs from four earlier old-heldout reconstruction archives (matched-adapted, whole-adapted, on-policy, postselection). No generated candidates were used for reverse/support fitting. Only 84/298 have all four independently measurable structural parameters; 24 are exact grammar members. Missing/malformed components remain unmeasurable, never assigned the requested condition as a target.

| Actual parameter, among independently measurable graphs | Coverage | Reverse MAE to realized | Reverse Pearson to realized | Requested Pearson to realized |
|---|---:|---:|---:|---:|
| Cycle length | 43.0% | .525 | .829 | .976 |
| Path length | 75.2% | .389 | .868 | .933 |
| Number of arms | 55.0% | .654 | .916 | .560 |
| Arm length (actual mean) | 55.0% | .406 | .760 | .593 |

For already generated graphs that realize a correct basic cycle/path, the request is often more accurate than the noisy inverse estimate. For arm population/length, reverse predictions contain information about realized structure beyond the original request. No claimed correctness for missing motifs. Reverse score (= normalized squared difference to requested q) versus exact grammar discrepancy Spearman .777; within-condition pairs of candidates of different grammar error: 69.1% ordering accuracy (2,492 pairs). On candidate pairs with all parameters measurable and actual differing parameter error, 81.1% accuracy (127 pairs). Support negative log probability has grammar Spearman .779 and pair ordering 69.0% / 75.6% respectively. These are frozen diagnostic correlations, not evidence that an optimization arm will automatically improve generated graphs. The true exact checker is used only for independent evaluation here.

## Efficient execution and scalability

KRR scales with the number of training support descriptors. A strictly exact execution adapter caches float64 support transpose and squared norms while reproducing sklearn's distance accumulation and float32 kernel/dual prediction. All 3,584 wide and 7,424 expanded evaluated coordinate predictions match bitwise (max difference 0). Optional `model_cached.pkl` shares identical predictor API and condition scores. Expanded CPU1 predictor timing for 1/8/32/96 graphs: 22.97/31.62/66.95/173.87 ms original vs 1.38/9.93/44.15/145.72 ms cached. Wide 10.74/14.14/33.85/84.35 → .51/4.20/22.72/69.01 ms. Separate graph embedding itself uses exact optimized NSPPK; pre-encoded matching vectors can be shared.

For larger training sets, test the Nyström RBF landmark approximation with 256/512/1024/2048 train-selected landmarks. Predeclare smallest rank within 5% of exact classdisjoint validation error (no heldout selection). Rank 2,048 of 6,144 training descriptors meets criterion: selection score .10133 vs exact .09797; fresh normalized MAE .09837 vs .09567 and class-mean all-four exact 83.3% both, although graph-level all-four exact 49.0% vs 55.7%. Predictor-only CPU1 batch32 21.3 ms, batch96 66.8 ms compared with 90.7/223.2 ms unoptimized exact on the same timing run. Cached exact measured separately above. Approximation is an optional speed/quality tradeoff, not the primary selected exact predictor.

## Classdev-only score selection study

On 481 unique actual classdev final graphs from the factorial reverse reconstruction run, evaluate the **node-set** reverse estimator ensemble on actual graph node re-embeddings, graph NSPPK reverse predictor, and provenance support. No fresh or old-heldout generated candidate is read. For all score combinations, calibrate scale using median score across classdev candidate pool: node reverse .00584451 (q_std normalized MSE), graph reverse .01919947 (train range normalized MSE), support .66349185 (-log p). Candidate postselection chooses the minimum score within `(condition, draw)` groups; actual checker supplies classdev validation outcomes only. There are 48 requests (24 classdev q × 2 draws). Tested fixed weight combinations of individual scores and 25/50/75% convex pairs, plus equal-three. Best selected exact-class frequency is equal normalized node+graph reverse: 16/48 exact (33.3%), mean grammar error 1.875, within-request pair order 82.2% (2,020 comparisons). Node reverse alone 14/48 exact, mean error 2.646, pair rank 79.7%; support alone 14/48, mean 4.375, pair rank 72.2%; graph reverse alone 13/48, mean 4.167, pair rank 72.4%. Node25%+support75% has slightly lower mean grammar error 1.771 but fewer exact outputs (14/48). Independent oracle bound from these candidates is 24/48 exact, mean error .792; this is deliberately not used at inference. Any selected score or weights must now be frozen before fresh test application.

## API and reproduction

`GraphConditionPredictor` is a domain-independent artifact containing the graph embedding adapter, multioutput estimator and training condition scales. `predict_graphs(graphs)`, `predict_embeddings(X)`, continuous `predict(...)`, `score_candidates(graphs, condition)` and scalar/vector `feedback_term(...)` interfaces support optional shared already-computed raw descriptors in the exact fitted schema. Contrastive `ReverseCompatibilitySupport` exposes `predict_support`, `score_candidates` (negative log support) and the same feedback-term protocol. Three focused tests cover arbitrary condition dimensions, scalar/vector feedback equivalence and exact typed integer-label graph encoding. No method generates graph topology or knows the requested grammar.

```sh
python -m conditional_node_field_graph_generator.experiments.artificial_reverse_condition --workers 4
python -m conditional_node_field_graph_generator.experiments.artificial_reverse_condition --data .artifacts/artificial_joint_set/factorial_reverse --out .artifacts/artificial_joint_set/reverse_condition_factorial --workers 4 --quick
python -m conditional_node_field_graph_generator.experiments.artificial_reverse_support --data .artifacts/artificial_joint_set/factorial_reverse --reverse .artifacts/artificial_joint_set/reverse_condition_factorial --out .artifacts/artificial_joint_set/reverse_condition_factorial --workers 4 --per-class 16
python -m conditional_node_field_graph_generator.experiments.cached_reverse_rbf .artifacts/artificial_joint_set/reverse_condition_factorial
python -m conditional_node_field_graph_generator.experiments.landmark_reverse_condition --workers 4
python -m conditional_node_field_graph_generator.experiments.evaluate_reverse_classdev_selection --workers 2
```

Original wide and expanded artifacts in `.artifacts/artificial_joint_set/reverse_condition/` and `reverse_condition_factorial/` include `model.pkl`, `model_cached.pkl`, `support.pkl`, `metadata.json`, `inner_model_selection.csv`, `per_parameter.csv`, `reverse_summary.csv`, `predictions.csv`, `within_ne_parameter_correlations.csv`, `support-summary.json`, and separate `generated_diagnostics/`, `landmark/`, and `classdev_selection/` outputs. All primary, approximate and support artifacts are separate, and original trained model files remain unchanged.
