# Matched molecular search with modular direct/learned condition feedback

## Common search interface

A conditional node field proposes node vectors from a supplied condition. A typed decoder proposes an initial graph. The **condition feedback** used to rank candidate graph revisions is a separate modular interface, not an architectural constraint on the joint generator or its additive node-coordinate projection.

`src/conditional_node_field_graph_generator/condition_feedback.py` defines:

- `CandidateFeedbackBatch`: the supplied condition, candidate graphs, optional typed adjacency/labels, optional already-computed candidate descriptor, and reusable context (e.g. learned feasibility counts).
- `FeedbackTerm`: a target vector, absolute feature weights and a batch encoding. `DirectDescriptorFeedback` directly compares candidate and requested representations. `ScalarErrorFeedback` accepts any finite nonnegative per-candidate learned score or exact error function; it encodes its square root so the existing weighted squared objective contributes the scalar error itself, not its square.
- `ConditionFeedback`: ordered composition of any such terms. Normalized feature weights and their original total weight are supplied to the existing graph re-encoder without changing score normalization.

The molecular raw-search objective with node guidance is:

```text
node vector MSE
+ 2 × [ α × ||NSPPK(G) − q||² / ||q||²
       + (1−α) × s × C(G,q) ]
+ 0.25 × learned feasibility violations / N.
```

Direct fraction α=1 is the original raw NSPPK objective, α=0 uses the critic only, and intermediate α is a convex hybrid. The critic's scale s is fixed on training-only development examples. No latent proposal, inferred atom inventory, graph-size/edge-count constraint, candidate validity check, search move, node embedding error or feasibility coefficient is changed across the comparison. The existing typed graph head acts through the identical saved initialization. In this experiment it is not an additional refinement score term.

For the artificial parameter benchmark, the same scalar term can represent a learned condition critic of arbitrary graph and supplied parameter vector, or an explicitly separate known-checker upper bound. Its value is predicted log1p(error), not a fictitious graph NSPPK descriptor. The generic learned typed prior remains an independent score term. Four actual held-out artificial queries replayed with the previous HEAD's screened on-policy+typed-prior implementation and this modular interface produced identical final adjacency, node/edge labels, checker errors, node MSE and candidate evaluations.

## Prespecified controlled molecular benchmark

**100 identical saved starting packets** from the packed-100k model's real held-out molecular evaluation (`throughput_100k_model`). All initial graphs are chemically valid, connected, exact N/E; each request has one generated proposal and one supplied raw NSPPK condition. The same initial typed adjacency, atom order, node vectors z, q and seed are used for every arm. Actual reference molecules only enter the final independent evaluation. All 100 candidate searches in every arm use exactly 64 unique embedding evaluations; no early target termination.

The primary comparison is direct α=1, critic-only α=0 and equal hybrid α=.5. The separate prespecified sensitivity compares α=.25/.75, not selected on held-out outcomes. Each uses the same trained structural critic and train-dev calibration s=2.8946827975. The classifier/regressor predicts true structural-profile mismatch (typed inventory, local and global graph-topological statistics) from candidate information and raw conditioning profile; it does not have the target graph at inference. Fit/dev source scaffolds are disjoint from all evaluated target scaffolds. The critic sees candidate NSPPK coordinate profile information, so these modes change the feedback objective, **not** the requirement to compute that candidate descriptor. Node and graph descriptors reuse the same exact raw-root extraction.

### Primary results, structural-profile critic

| Feedback | Valid / novel / exact N/E (each /100) | Raw NSPPK cosine ↑ | Relative raw L2 ↓ | Actual structural-profile error ↓ | Actual Morgan similarity ↑ | Predicted critic error ↓ | Feasibility violations ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Initial | 100 / 100 / 100 | .8700 | .5095 | .1226 | .1442 | .0904 | 53.02 |
| Direct | 100 / 100 / 100 | **.8864** | **.4652** | .1158 | **.1631** | .0821 | **29.43** |
| Critic-only | 100 / 100 / 100 | .8829 | .4747 | .1142 | .1555 | **.0740** | 30.28 |
| Hybrid α=.50 | 100 / 100 / 100 | .8855 | .4683 | .1152 | .1581 | .0763 | 29.62 |

Each arm had 100 unique canonical output SMILES, one exact target identity and no duplicated output across the 100 different requests. This is cross-query uniqueness, not conditional diversity. Novelties are relative to the saved union of 109,555 training SMILES.

Paired query bootstrap (5,000 resamples, 95% percentile intervals), change versus direct, 100/100 paired valid:

| Metric (critic-only minus direct) | Δ | 95% interval |
|---|---:|---:|
| Actual raw L2 | +.00956 | [.00504, .01429] |
| Actual raw cosine | −.00350 | [−.00591, −.00140] |
| True independent structural-profile error | −.00153 | [−.00440, .00125] |
| True Morgan similarity | −.00755 | [−.01708, .00085] |
| Predicted structural critic score | −.00807 | [−.01057, −.00579] |

| Metric (equal hybrid minus direct) | Δ | 95% interval |
|---|---:|---:|
| Actual raw L2 | +.00309 | [approximately 0, .00674] |
| Actual raw cosine | −.00089 | [−.00266, .00062] |
| True independent structural-profile error | −.00058 | [−.00270, .00149] |
| True Morgan similarity | −.00500 | [−.01317, .00200] |
| Predicted structural critic score | −.00580 | [−.00831, −.00349] |

The critic lowers the score it was trained to predict, but does **not** establish a gain in actual structural-profile match, Morgan similarity, validity, novelty or exact identity. It measurably sacrifices the original descriptor error when replacing direct feedback. The equal hybrid maintains near-direct descriptor fidelity but does not demonstrate an independent structure/similarity advantage. A critic can be predictive on train/dev negative examples without being a more useful optimization objective on the generated candidate distribution.

### Prespecified hybrid sensitivity

Same 100 proposals/start graphs, seed, 64 evaluations and calibrated critic. The repeated direct comparison returned exactly the same output adjacency on all 100 requests.

| Direct fraction α | Raw cosine | Raw L2 | Actual profile error | Actual Morgan | Critic score | Valid/novel/exact N/E |
|---:|---:|---:|---:|---:|---:|---|
| .25 | .8854 | .4686 | .1143 | .1567 | .0739 | 100 / 100 / 100 |
| .75 | .8863 | .4661 | .1152 | .1595 | .0788 | 100 / 100 / 100 |

Paired raw L2 deltas: α=.25 +.00343 [.00011,.00719], α=.75 +.00095 [−.00146,.00348]. True structural profile deltas: α=.25 −.00150 [−.00377,.00054], α=.75 −.00052 [−.00263,.00138]. Neither improves actual structure error or Morgan convincingly over direct. The sensitivity is reported in full; do not select a "winning" fraction from the held-out cohort.

### Separate Morgan-trained critic diagnostic

A separate train-only learner predicts Morgan fingerprint discrepancy, calibrated on train-dev to s=.26909, rather than the structural profile critic above. Same initial packets, seed, exact N/E and node/feasibility terms; separate matched comparison (not a tuning arm of the structural critic).

| Feedback | Raw cosine | Raw L2 | Actual Morgan similarity | Actual structure error | Feasibility violations |
|---|---:|---:|---:|---:|---:|
| Direct | .8864 | .4652 | .1631 | .1158 | 29.43 |
| Morgan critic only | .8822 | .4778 | .1584 | .1167 | 26.81 |
| Equal hybrid | .8839 | .4719 | .1609 | .1170 | 28.67 |

Again no established independent Morgan gain: critic-only change −.00469 [−.01257,.00234]; hybrid −.00214 [−.00796,.00298]. Raw L2 worsens +.01257 [.00809,.01756] and +.00673 [.00338,.01054]. All100 valid, novel and exact N/E. Target-dependent structural/Morgan metrics are computed only after candidate generation. The learned conditioning error is evidently a useful predictor but its standalone or hybrid optimization does not currently beat actual direct NSPPK feedback at the same budget.

## Timing and exact regression

Primary six-worker matched run elapsed 37.1 s including final metric scoring, worker startup and independent DIRECT legacy trajectory checks. Median search latency (excluding initializer and independent final scoring) .391/.424/.418 s for direct/critic/equal hybrid. Paired mean overhead of critic-only +.01955 s [.01240,.02874] and hybrid +.02232 s [.01252,.03445] under this workload. Critic uses already encoded candidate NSPPK features and adds structural profiling/regressor inference; it does not save an expensive graph transform here.

The benchmark was then replayed with verified canonical worker-local critic/evaluation model caching. Every one of 400 initial/refined output adjacencies matches the primary run exactly. Six actual cold worker loads took median 4.014 s per worker (concurrent); all subsequent requests used the cached fitted objects. This timing replay occurred alongside other workloads: median search .469/.504/.490 s, overall42.1s. First tasks are smaller molecules so their per-search median is not a fair cold-vs-warm comparison; the separately measured cold initialization cost and repeated-request cache status are the relevant diagnostics. Production uses a module-level worker-local cache keyed by critic artifact path, not a copy of the critic in each packet.

Regression and independent validation:

- 8/8 directly replayed queries against commit `00e943d`: **complete search traces, final adjacency, loss and evaluation count identical**.
- 100/100 saved original direct output adjacencies bitwise identical after modular refactor. Independent validation recomputed all 400 primary and 400 sensitivity rows' original reference NSPPK raw relative L2, cosine, Morgan similarity, structural-profile error, critic value and original feasibility count. Maximum difference in cosine 1.4e-8; all other recomputed values exactly equal. All matched initial hashes, N/E, validity/novelty and budget constraints verified.
- 4/4 actual artificial learned-feedback output/score parity checks against previous HEAD, using the on-policy critic and screened learned prior.
- 3 shared condition-feedback numerical tests and 14 existing molecular decoder/artificial reconstruction regression tests pass.
- Public CLI hybrid smoke: 8/8 valid generated outputs, 16 candidate evaluations each, same eight valid initial graphs; default scale was automatically loaded from the trained critic summary.

## Public configuration

The established molecular size pipeline can use the modular scoring policy without changing the proposal generator, typed decoder, graph size or other inference options:

```shell
python -m conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline evaluate \
  --model-dir .artifacts/molecular_size_scaling/packed_100k_model \
  --checkpoint joint_set_realizable.pt \
  --cohort .artifacts/molecular_size_scaling/packed_100k_throughput_cohort.json.gz \
  --out .artifacts/new_feedback_run --decode-policy adaptive --method node_raw \
  --feedback-mode hybrid \
  --feedback-critic .artifacts/molecular_size_scaling/molecular_critic/critic.pkl \
  --feedback-direct-fraction .5
```

Select `--feedback-mode direct|critic|hybrid`. Direct mode needs no critic. For critic/hybrid the optional `--feedback-scale` overrides the automatically loaded train-dev calibration next to the specified critic artifact, and `--feedback-direct-fraction` defines the convex mixture. Only path and scalar configuration are serialized with proposals. The artificial script uses the same generic scalar-error feedback term for its learned critic; unlike molecular direct NSPPK inversion, no exact external semantic descriptor vector is available there.

## Reproduction and artifacts

```shell
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_condition_feedback --workers 6 --primary-only
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_condition_feedback --workers 6 --sensitivity-only \
  --output .artifacts/molecular_hybrid_feedback/sensitivity
python -m conditional_node_field_graph_generator.experiments.validate_molecular_condition_feedback .artifacts/molecular_hybrid_feedback
python -m conditional_node_field_graph_generator.experiments.validate_molecular_condition_feedback .artifacts/molecular_hybrid_feedback/sensitivity
```

Primary result directory `.artifacts/molecular_hybrid_feedback/`:

- `generation.json.gz`: actual output adjacency, atom types, canonical output and condition-target SMILES, all metrics and same-start hashes.
- `measurements.csv`, `summary.csv`, `paired.csv`, `metadata.json`, `validation.json`.
- `sensitivity/`: separate prespecified α=.25/.75 run, same complete result files.
- `cached_worker_timing/`: exact-replay timing with actual worker-local lifetime fields.
- `cli_smoke/`: real public-CLI hybrid output.
- `artificial_feedback_equivalence.json`: actual artificial output/score parity.

Separate Morgan critic comparison lives in `.artifacts/molecular_hybrid_feedback_morgan/`.

**Lesson:** the modular condition interface should expose the best feedback for the domain. When we possess an exact fast graph descriptor and can directly re-embed the candidate graph, direct compatibility remains the strongest tested objective on these molecular requests. In artificial semantic conditioning we instead need a learned or exact condition-error estimator, and its usefulness depends on candidate-distribution training and independent output validation. These are not competing latent architectures: feedback choice is a switch in the same reconstruction framework.
