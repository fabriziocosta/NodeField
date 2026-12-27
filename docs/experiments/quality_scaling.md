# Learning from degraded graphs at scale

27 December 2026. [Executed notebook 18](../../notebooks/experiments/18_quality_scaling.ipynb).

**Main result:** retaining all 10,000 pristine examples and adding 30,000
graded local perturbations improves raw structural fidelity on unseen
parameter combinations. Replacing positive examples by perturbations at a
fixed total dataset size does not. The larger experiment also uses more
training updates; it does not establish an advantage at a fixed compute budget.

## Protocol

The graded condition consists of five structural parameters and five intrinsic
quality/support coordinates. Every corrupted graph is measured again, not
trained under the source graph's original target. Two connected, label-preserving
perturbations were used: endpoint exchange (both new bonds span at most four
hops in the original graph of that edit), and non-articulation node deletion.
One to three edits generate variants. Only pristine graphs fit positive
structural support. All 308 train parameter classes are disjoint from the
102 validation and 102 test classes; replaying the complete 40K corpus
confirmed zero reserved base-parameter overlaps, including in degraded examples.

Both models use identical initial train streams, AbstractGraph decomposition,
embedding width 32, field width 96, pair-distance loss weight 0.7, graph loss
weight 0.14, batch 128, seed 291, and 4-step anchored flow at temperature 0.25.
The clean model receives 10K pristine graphs; the mixed model receives the
same 10K plus 30K degraded instances. Representation fitting and configured
head, point-field, flow and decoder-adaptation update budgets are scaled by
four to approximately match exposure to pristine data. No inference-time
repair, feasibility rejection, or oracle steering is used. Each model decodes
eight proposals for each of the same 102 held-out parameter classes.
All 816 proposals per arm decoded. Minima are computed using independent
grammar error on the actual decoded graphs, not learned quality estimates.

| Configuration | Pristine | Degraded | Head | Point field | Flow | Head adaptation | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 10,000 | 0 | 1,600 | 3,200 | 3,200 | 800 | 14.44 min |
| Augmented | 10,000 | 30,000 | 6,400 | 12,800 | 12,800 | 3,200 | 66.72 min |

These times cover preparation through adaptation, excluding failed previous
attempts and final evaluation. The 4.62× ratio is wall-clock time on the Mac
during the study; concurrent workloads varied, so it is not an isolated speed
benchmark. Update counts above are configured budgets, not guaranteed actual
counts when patience stops a stage.

## Independent outcome evaluation

| Split | Arm | Raw grammar error ↓ | Best-of-8 ↓ | Exact queries | Supported draws | Violations ↓ |
|---|---|---:|---:|---:|---:|---:|
| Validation | Clean | 49.63 | 35.10 | 7/102 | 15.20% | 70.89 |
| Validation | Augmented | 40.48 | 23.46 | 9/102 | 16.18% | 49.06 |
| Test | Clean | 51.71 | 34.20 | 3/102 | 16.05% | 74.76 |
| Test | Augmented | 43.42 | 28.43 | 6/102 | 16.79% | 55.15 |

Test best-of-eight decreases 16.9%; paired mean difference −5.76,
95% query-bootstrap interval [−9.33, −2.07]. Validation difference −11.64,
interval [−14.61, −8.63]. Exact grammar recovery doubles but remains low.
Exact here means zero grammar error, not a claim of isomorphism for
arbitrary graphs. Mean violations decrease 26.2%, but fully supported raw
generation barely changes. The matched-exposure experiment supports the
combined larger-data/larger-training protocol; a compute-matched clean
control with additional updates is required to isolate augmentation itself.

## Fixed-total diagnostic

The earlier four-arm comparison held total training examples at 10K, with
mixed arms using only 2,500 pristine examples. Random variants use the older
perturbation schedule; local variants use the above local moves and strict
reserved-class exclusion. The original random perturbations crossed 61 of
102 test base classes; only 41 are strictly unseen for *all* four models.
The table below shows exactly this common subset, 41 × 8 decoded graphs per arm.

| Arm | Raw error | Best-of-8 error | Exact | Violations |
|---|---:|---:|---:|---:|
| Original metadata | 55.43 | 36.80 | 0 | 77.25 |
| Quality, clean | 56.41 | 36.12 | 0 | 73.04 |
| Quality, random mix | 66.39 | 46.68 | 0 | 105.53 |
| Quality, local mix | 64.37 | 46.02 | 2 | 100.13 |

Local mix minus clean best error +9.90, 95% CI [2.63, 17.20].
Replacing positive examples harms average generalization even though local
mix obtains two exact successes. This is separate from the primary additive
experiment, not a contradiction.

## Does the quality control work?

We intervened on the requested quality coordinates at fixed base parameters:
12 training-side and 12 strictly unseen requests, each at requested quality
0.25, 0.50, 0.75 and 1.00, three matched-seed draws per level, per model.
Quality is computed on the realized graph using the same frozen, positive-only
support and shape gate. Each query is the unit of bootstrap resampling.

| Region | Arm | Observed quality at request .25 | .50 | .75 | 1.00 | Grammar error at 1 |
|---|---|---:|---:|---:|---:|---:|
| Seen | Clean | .275 | .326 | .391 | .521 | 40.67 |
| Seen | Augmented | .323 | .354 | .392 | .562 | 37.53 |
| Unseen | Clean | .236 | .314 | .410 | .501 | 45.67 |
| Unseen | Augmented | .329 | .363 | .432 | .603 | 32.36 |

Both models respond monotonically *on average* to the requested quality,
including the clean model whose low-quality requests are out of distribution.
On unseen queries the augmented high-minus-low realized quality is +.274
(CI [.164,.394]); the clean change is +.266 (CI [.209,.334]).
The augmentation-specific change in slope is only +.009, with an interval
spanning zero. At quality 1 the augmented model has higher average realized
quality by .102 (CI [−.038,.238]) and lower independent grammar error by 13.31
(CI [−23.95,−3.28]). Thus we have evidence that the conditioning coordinates
can affect the realized graph, and that augmented training improves fidelity
at the ideal request; we have not demonstrated that augmentation strengthens
the quality response itself or permits independently adjusting each component
without changing the remaining parameters.

## Reproduction

Use `nodefield_notebooks.quality_observer_study.generator_study` with the
saved artificial disjoint anchor and manifest, `train_count=10000`,
`query_count=102`, `draws=8`, `degraded_to_pristine=3`,
`matched_total=False`, `match_pristine_exposure=True`,
`extend_train=True`, `representation_examples=4096`, `head_steps=1600`,
`node_steps=3200`, `flow_updates=3200`, `adapt_steps=800`,
`adapt_examples=2048`, `perturbations=("edge_swap","node_delete")`,
`max_swap_distance=4`, `exclude_heldout_base=True`,
`methods=("quality_clean","quality_mixed")` and `checkpoint_stages=True`.
The original experiment artifacts reside in
`.artifacts/experiments/graph_condition/quality_generator_additive_40k`;
the earlier comparisons are in `quality_generator_10k` and
`quality_generator_10k_local`. The saved notebook reads these artifacts to
calculate paired metrics, plot quality interventions and render actual graphs.
