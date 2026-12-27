# Conditioning fidelity and decoder synchronization

## Main conclusions

- **The decoder and the field must remain aligned.** Refreshing a stale
  decoder recovers substantial structural quality. Repeated refreshes are
  a useful optional training schedule, but their precise fidelity gain is
  sensitive to the training seed and does not transfer uniformly to the
  artificial domain.
- **A low learned context error is not a low actual graph error.** Small
  latent perturbations cross near-tied edge decisions; even calibrated
  observers have poor local direction prediction. Stronger differentiable
  feedback alone does not reliably improve conditioning.
- **Verified preference learning is a better feedback mechanism in the
  measured molecular experiment.** Rank the actually better alternative
  above the original at the same sampled node embeddings, rather than
  copying its complete graph as a pseudo-label. On 100 full-model
  held-out queries, preference training reduced actual NSPPK error and
  unsupported fragment counts versus matched imitation/trust controls.
  Combining this preference with repeated decoder refresh gives the
  best balanced point estimate in the examined molecular panel (actual
  NSPPK L2 .6246 → .6051, violations 27.55 → 22.78), but does not
  establish an incremental improvement over either alone. It is an
  experimental option, not a new default.

## Question and experimental design

Why do generated graphs often satisfy much of their learned structural support
while remaining far from the requested descriptor? We test two separate
mechanisms: feedback reaching the conditional field, and the decoder's ability
to interpret sampled node embeddings. The main comparison uses the same
permutation-equivariant field, typed decoder, learned feasibility estimator
and independently observed molecular NSPPK descriptor.

All primary comparisons report actual reconstructed graphs, not a latent
readout alone. Raw-draw comparisons do not repair, filter or choose by RDKit
validity. Held-out reference graphs are used for reporting and for a diagnostic
real-embedding intervention, not for generation, fitting or repair. Actual
conditioning errors are measured relative to the supplied condition vector.
Development selects correction radii and checkpoint recipes. The short
panel is 64 distinct held-out references (three draws each); the independent
large panel is the remaining 36 references (three draws each). In the
frozen-field matrix the development panel is 32 references. Intervals
are paired query bootstraps, not uncertainty across seeds.

The code is in `notebooks/src/nodefield_notebooks/`. The executed report
is [Notebook 16](../../notebooks/experiments/16_conditioning_fidelity.ipynb).
Model and per-draw artifacts remain in `.artifacts/experiments/`, separate
from the production checkpoint pointer.

## 1. The field-to-decoder gap

Previously fitted pair-anchor models already show the informative control:
give the fitted decoder exact **real** node embeddings instead of a sampled
set. On the larger 11,179-graph model, actual NSPPK error is 0.146 on real
node embeddings and 0.608 on generated ones; edge average precision is
0.984 versus 0.260 (reference-aligned). The learned set-to-context readout
on real embeddings is itself much less accurate, at 0.383 relative error.
The decoder can interpret structural information present in real embeddings
much better than the current observer can reconstruct the condition.
This control alone does not identify whether sampled geometry is deficient
or whether the decoder is mismatched to its distribution.

## 2. A stale decoder is a real bottleneck

An archived 8,192-training-graph early and late field use identical original
typed-head weights. The later field has undergone 2,400 additional updates.
Keep each field frozen and either keep that original head or adapt identical
warm-start or fresh-initialized heads to the respective field. Both recipes
use 2,048 real examples, two sampled snapshots, a 50/50 real/generated
mixture and 600 head updates. The following is the prespecified cross-head
test matrix (36 references, 108 raw draws; same random seeds per field):

| Frozen field | Typed head | Actual NSPPK L2 ↓ | RDKit valid ↑ | Learned support ↑ | Violations ↓ |
|---|---|---:|---:|---:|---:|
| Early | Original | .6098 | 44.4% | 8.3% | 31.03 |
| Early | Early warm | .6041 | 34.3% | 12.0% | 32.90 |
| Early | Early fresh | .6218 | 45.4% | 13.9% | 30.22 |
| Late | Original | .6322 | 16.7% | 2.8% | 48.46 |
| Late | Early warm | .6164 | 24.1% | 9.3% | 37.08 |
| Late | Early fresh | .6156 | 20.4% | 3.7% | 43.91 |
| Late | Late warm | **.6006** | 37.0% | 7.4% | 32.41 |
| Late | Late fresh | .6127 | **38.0%** | 4.6% | 31.17 |

Refreshing the late head improves L2 by .0316 (95% paired interval
.0089–.0565 reduction), validity by 20.4 percentage points (11.1–29.6),
and violations by 16.1 (9.7–22.8 fewer). The same warm refresh on the early
field does not improve validity; the late-minus-early validity recovery
is 30.6 points (18.5–42.6). Even an independently fresh head adapted to the
late field outperforms a fresh head adapted to the early field when tested
on late samples. The generated node RMSE is unchanged within each
frozen-field comparison, and is actually lower for the late field.

**Interpretation.** Additional field training can make the old decoder
obsolete, even if the generated embeddings are not intrinsically worse.
A decoder adapted to the current field recovers a substantial fraction
of the lost quality. This does not establish that continuing field training
is always advantageous: the early original field was still more valid than
the late field with either refreshed head.

## 3. The continuous feedback proxy is locally inaccurate

Take a sampled node set, preserve its request and inventory, and make a
small random or context-directed perturbation. Decode both sets. Compare
relative descriptor displacement using the original graph's descriptor norm.
The prediction uses the same norm. There are 1,536 training pairs, 288
development pairs and 192 held-out pairs at four perturbation radii.
No reference graph enters this procedure.

| Node embedding RMS displacement | Held-out pairs | Actual descriptor change | Predicted descriptor change | Actual descriptor changed |
|---:|---:|---:|---:|---:|
| .025 | 52 | .289 | .049 | 61.5% |
| .050 | 45 | .381 | .095 | 80.0% |
| .100 | 43 | .548 | .145 | 100% |
| .200 | 52 | .603 | .281 | 100% |

Re-decoding 96 unchanged proposals using cached soft probabilities or
recomputed probabilities produced identical descriptors (zero discrepancy)
in both controls. Thus these changes are not merely repeated-decoder
nondeterminism for the unchanged inputs. Small latent moves cross
discrete edge/label decision boundaries. The learned observer predicts
a much smoother response than the actual constrained reconstruction.

An offline edge-score audit explains this sensitivity. With the smallest
held-out RMS .025 perturbations, the median separation between the E-th
and (E+1)-th unconstrained typed edge log odds is only .0072, while the
mean RMS odds change is .0554. For 88.5% of pairs, the odds shift exceeds
this boundary margin. About 5.9% of top-E edge memberships change, while
only .57% of node-label argmax predictions change. The top-E diagnostic
does not reproduce the connected, degree-aware MILP, but it establishes
that the learned edge scores are often close to competing alternatives.
A single changed edge can alter many rooted-neighborhood-pair distances,
so this small topological move is amplified in an NSPPK vector.

This matters when interpreting gradients. A low reverse-map error does
not establish that one gradient step improves the realized graph. In fact,
increasing the correction radius from the original tiny displacement
(about .0019 RMS) to a development-selected .025 RMS lowered the proxy
error from .4270 to .4102 but changed realized held-out error from .6215
to .6268 and learned support from 12.0% to 6.5%.

## 4. Can a better observer repair that mismatch?

Freeze the large model, generate 2,048 training proposals, and label each
with its **actual** decoded descriptor. Fit two permutation-invariant
observers with the same data: set-only and graph-aware. The latter performs
typed soft-edge message passing through the differentiable decoder outputs.
A third variant softly balances the expected node/edge inventory by
iterative proportional fitting, approximating the decoder's actual count
constraints. No hard graph construction or reference conditioning computation
is differentiated.

| Observer | Actual-descriptor prediction L2 ↓ (held-out) | Correlation: predicted vs actual request error ↑ |
|---|---:|---:|
| Original real-embedding observer | .5037 | .334 |
| Calibrated set-only | .4568 | .347 |
| Soft typed graph | .4544 | .354 |
| Inventory-consistent soft typed graph | .4538 | .376 |

The calibration improves absolute prediction, but only modestly improves
request-error ranking on independent data. More importantly, fitting
actual local graph-descriptor differences fails to make directions
reliable: held-out direction accuracy is 50.9% for the absolute-only
observer, 48.5% with difference-loss weight 1 and 50.9% with weight 5.
The scalar critic (predict realized NSPPK error rather than all coordinates)
has 55.2% direction accuracy without an additional ranking loss, and
51.5% / 48.5% with added pair ranking weights 1 / 5. All test correlations
between predicted and actual local changes are close to zero.

The graph-aware observer's selected .05 RMS correction is a poor
quality trade: L2 .6215 → .6148 but raw validity 50.9% → 33.3% and
support 12.0% → 8.3%. The inventory variant and scalar critic selected the default
correction. The local absolute-only observer selected .05 RMS, but test
L2 .6249 and validity 42.6% were worse than default. Consequently a more powerful reverse network by itself is
not yet an effective replacement for proper decoder adaptation or
independently verified feedback. These are bounded inference experiments,
not new defaults.

## 5. Actual graph feedback as a practical control

For an observed condition, compare a single raw draw to nine proposals
ranked by actual NSPPK discrepancy and learned feasibility (no chemical
oracle). On the independent 36-query panel, this increases learned
support from 8.3% to 55.6%, improves actual L2 from .5982 to .5493,
and increases reported chemical validity from 52.8% to 80.6%. The
baseline and selected candidates are compared per query; this is a
**best-of-budget search result**, not improved generation or training.

Development comparison with equal nine-candidate budgets found that
three initial draws plus six local structural edits can reduce generation
work, but did not beat nine independent draws on fidelity at equal
support; the validation-selected recipe was independent sampling.
A second development-selected, cheaper Pareto recipe (three raw draws
and six learned-feasibility-guided graph edits) was tested independently
on the same 36 references: L2 .5761, 80.6% RDKit-valid, 38.9% supported,
and 6.33 violations versus 8.72 for independent sampling. Its measured
local-search time plus amortized raw-generation time is about .45 seconds
per query versus 1.40 seconds for the nine-draw control (concurrent
workload, not an isolated end-to-end benchmark). It is faster with lower
fidelity and support, not a uniform improvement. The raw sampling budget
here differs from the three-draw training experiments. No cross-budget
improvement claim is made.

## 6. Training with stronger feedback and synchronized decoding

Gradient balancing uses the ratio of auxiliary and primary field-gradient
norms, with a detached scaling coefficient. On the short starting model,
the original standardized context coefficient .005 had to increase to
roughly 1.34 to reach a target 30% auxiliary/base gradient norm. The raw
relative endpoint variant required roughly 1.09; a free-running rollout
variant required roughly .265. The gradients often oppose the primary
objective (median cosine about -.13 in the fresh endpoint experiment).

Late **field-only continuation** is unsafe as a direct comparison of
feedback strategies. For the short 2,048-example strong model and its
64-query held-out panel, continuing for 400 ordinary updates reduces raw
validity from 76.0% to 26.6%; the 200-update matched decoder refresh
recovers 78.1%. The stronger standardized endpoint feedback arm after
the same refresh has actual L2 .6257 versus .6316 for ordinary
continuation (difference -.0059, paired 95% interval -.0112 to -.0008).
It remains statistically indistinguishable from the original .6236
model on actual fidelity. Relative endpoint feedback after refresh
gives .6276 and 77.6% validity.

| Same short conditional model, 64 × 3 draws | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Original field and head | .6236 | 76.0% | 16.1% | 22.00 |
| Ordinary continuation, stale head | .6479 | 26.6% | 7.3% | 41.45 |
| Ordinary continuation, refreshed head | .6316 | 78.1% | 16.7% | 20.21 |
| Normalized endpoint, stale head | .6449 | 26.6% | 5.2% | 44.05 |
| Normalized endpoint, refreshed head | .6257 | 75.5% | 16.7% | 19.76 |
| Relative endpoint, stale head | .6423 | 26.0% | 4.2% | 42.60 |
| Relative endpoint, refreshed head | .6276 | 77.6% | 16.7% | 18.83 |

The fresh (not late-continuation) short-run comparison is particularly
important: start from the same fitted anchor and clean trained head,
use 800 flow updates and 400 matched head-adaptation updates. A
gradient-balanced relative **free-running** rollout improved development
L2 from .6241 to .6063 and validity from 61.5% to 69.8%. It did **not**
confirm on the separate short test panel: ordinary .6186 L2, 78.1% valid,
9.4% supported, 23.64 violations; rollout .6205, 69.8% valid, 12.0%
supported, 26.45 violations. The learned context error fell from .4312
to .4080 nonetheless. The paired difference in proxy error is -.0233 (95% interval -.0289 to
-.0180), while actual L2 difference is +.0019 (-.0084 to +.0138) and
validity falls 8.3 percentage points (-14.1 to -2.6). The improvement
in the proxy is not evidence of improved actual conditional generation.

A forward regression from condition to node-set mean followed by
a bounded common translation of the generated nodes preserves all
pairwise embedding distances. Although a short development result
was encouraging, held-out L2 .6320 → .6329 and the independent large
panel .6215 → .6196 provide no convincing fidelity gain; support also
trades off (12.0% → 8.3% in the large panel).

Further studies test a larger fresh repeat, gradient conflict removal,
synchronized field/head training, and learning from actual verified
conditioning improvements. Their held-out results are reported below.

## 7. How much decoder adaptation helps a strong full model?

Freeze the larger strong pair-anchor flow and compare equal head updates
with different generated fractions, real-only continuation, structure-aware
target alignment and a small residual coordinate adapter. Choose using
actual development reconstruction with a five-point validity/support
guard; no test setting is selected after seeing its results. The
development-selected head uses 75% sampled and 25% real node embeddings,
two independent sampled snapshots and 600 head updates.

| Full model, 36 × 3 raw draws | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Original fitted model | .6164 | 54.6% | 11.1% | 25.69 |
| 50% generated, warm adaptation | .6195 | 55.6% | 11.1% | 27.19 |
| 75% generated, selected warm adaptation | .6142 | 59.3% | 14.8% | 25.84 |
| Real-only head continuation | .6490 | 22.2% | 5.6% | 56.30 |

The selected head's mean fidelity and structural rates improve slightly,
but the intervals include no change: L2 -.0022 (-.0174 to +.0146),
validity +4.6 points (-5.6 to +15.7), support +3.7 points (-4.6 to +12.0).
Only reference-aligned edge AP improves reliably (+.0154, .0092–.0219).
Real-only continuation is clearly harmful (validity -32.4 points,
-44.4 to -20.4; L2 +.0326, .0101–.0557). The robust conclusion is to
keep decoder training aligned to its inference distribution, not to
promote 75% as a universal optimal fraction.

With the recipe fixed before evaluation, the second disjoint 64-query
panel (a distinct sampling seed) confirms a small improvement in actual
fidelity: .6292 → .6147, paired difference -.0146 (-.0274 to -.0019).
Pooling both disjoint panels (100 queries, 300 raw draws) gives L2
.6246 → .6145, stratified paired difference -.0101 (-.0204 to -.0002),
or 1.6% relative improvement. Mean validity 54.7% → 60.0%, support
10.7% → 11.7%, and violations 27.55 → 25.46 are favorable but their
paired intervals include zero. This is evidence for a modest improved
fidelity recipe, not a large gain or a demonstrated all-metric Pareto
improvement.

A loadable exploratory checkpoint is available at
`.artifacts/experiments/decoder_fidelity/registered/full_strong_warm75_head600`.
It is a research choice, not the production pointer. The Mac generation
notebook can set its run directory explicitly.

## 8. Counterfactual experimental learning

On a fixed panel of 1,024 **training** conditions, generate nine
counterfactual node-set alternatives and decode all of them. Select with
the original learned context proxy, or select by the actual observed
descriptor error, optionally requiring no increase in learned violations.
This is a teacher quality diagnostic, not a held-out training result.

| Training-only selection (same nine candidates) | Actual NSPPK L2 ↓ | Violations ↓ | Fraction strictly improving actual L2 |
|---|---:|---:|---:|
| Initial sample | .6273 | 26.51 | — |
| Learned proxy | .6191 | 30.94 | 52.3% |
| Actual descriptor, no increase in violations | .5782 | 16.04 | 77.3% |
| Actual descriptor, no violation guard | .5618 | 26.84 | 92.8% |

The guarded actual-selected graphs improve fidelity and structural support
while their *surrogate* error is slightly worse (.4952 versus .4890).
Proxy selection does the opposite: it improves the surrogate to .4196
but produces much less actual improvement and increases violations.
This establishes a large opportunity for verified learning from
experimentation, but does not establish that the improvement is
transferred to new queries. Distillation therefore retains real imitation
and compares actual-selected, proxy-selected and unchanged-output controls.

## 9. Can a more noise-robust head avoid the cliff?

Train the fixed-field decoder on the same real/generated mixture and
matched updates, with generated-node RMS jitter .025, .05 or .10;
also try a pair-ranking margin and local consistency. Measure descriptor
drift from identical paired latent states, not merely smoother logits.
The original head's validation drift at RMS .025 was .309; ordinary
generated-node adaptation reduced it to .213, while explicit .05
training jitter reduced it slightly further to .202. However the
independent test did not confirm this:
original .209, ordinary refresh .253, explicit .05 jitter .232, jitter
plus margin .246 at RMS .025. At RMS .05, these were .374, .346, .367
and .349 respectively. All matched drift intervals include no change.
Explicit jitter versus ordinary mixed adaptation is -.0202
(-.0563 to +.0166) at RMS .025, and +.0202 (-.0049 to +.0459) at RMS .05.
Actual test NSPPK errors .6164, .6297, .6310, .6171 respectively do not
establish an improvement.

Unbounded logit consistency underwent numerical divergence (loss of
order 10^7), and produced essentially invariant but uninformative
output: validation label accuracy .843 → .111, support 8.3% → 0%.
Bounded, gradient-balanced probability consistency was stable but
did not pass the development robustness guard relative to ordinary
jitter; it was not promoted to held-out testing. Invariance to
perturbations is not useful if the decoder stops reading its inputs.
No jitter, ranking or consistency objective becomes a default.

## 10. Synchronized field and decoder learning

On the full-strong starting field, use the same 2,048 replay examples and
four fresh snapshots for every joint arm. Compare 400 field updates
followed by four 100-step head-refresh chunks versus interleaving four
100-step field/head chunks. Both perform 400 field updates and 400
head updates, with a 50/50 real/sample mixture. The conditioning
feedback factor is ordinary loss versus gradient-balanced raw-relative
endpoint feedback (auxiliary/base norm target .3). Include a head-only
control with four independent 100-step snapshots, no field updates.
All joint terminal arms are prespecified, not selected on test.

| Full model, same 36 × 3 raw draws | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Original | .61641 | 54.6% | 11.1% | 25.69 |
| Head-only four refreshes | .60834 | 64.8% | 15.7% | 23.77 |
| Phased ordinary | .61223 | 60.2% | 13.0% | 25.99 |
| Alternating ordinary | .61395 | 63.0% | 15.7% | 22.19 |
| Phased relative feedback | .61096 | 60.2% | 14.8% | 25.39 |
| Alternating relative feedback | .60921 | 64.8% | 13.9% | 23.24 |

Paired factorial estimates: the alternating schedule has essentially
zero main effect on actual L2 (difference -.000013, interval -.0164 to
+.0164), +3.7 points validity (-2.3 to +9.7) and -2.98 violations
(-6.06 to -.04). Raw-relative endpoint feedback's main actual L2
effect is -.0030 (-.0140 to +.0069), with no established validity or
support improvement. The interaction is not established. The simpler
head-only control is competitive with alternating context learning,
with no significant L2 difference and fewer field updates.


The fixed four-refresh head-only recipe was confirmed on the remaining
64 held-out queries using a separate seed, with no new fitting or
hyperparameter selection. Pooling both disjoint panels (100 queries,
300 raw draws), the preferred optional recipe is:

| Metric | Original | Four fresh head snapshots |
|---|---:|---:|
| Actual NSPPK relative L2 ↓ | .6246 | **.6109** |
| Chemical validity ↑ | 54.7% | **61.0%** |
| Learned Boolean support ↑ | 10.7% | **11.7%** |
| Violations ↓ | 27.55 | **23.44** |

Stratified paired bootstrap: L2 -.01374 (-.02366 to -.00465), validity
+6.33 points (+.67 to +12.0), violations -4.10 (-6.94 to -1.30),
support +1.0 points (-3.33 to +5.67). Thus all pooled means favor the
refreshed head, and fidelity, validity and violation reduction are
supported by the query intervals. No categorical support improvement
is established. Compared to the 75%-generated static snapshot recipe,
there is no statistically established advantage, but the repeated
recipe uses 400 rather than 600 head updates.

Four snapshots sampled 8,192 real-condition-aligned node sets in the
research experiment (2,048 per refresh); sampling took 7.04 seconds
and head updates 12.40 seconds (excluding validation/evaluation).
The verified model directory is
`.artifacts/experiments/decoder_fidelity/registered/full_strong_head_only_fresh4x100`.
The generic core API independently reproduced the four-refresh recipe
on the identical split and seeds. Training losses agree within 8 × 10^-6;
minor floating-point differences mean that the MPS weights are not
bitwise identical. Its pooled actual L2 is .61095, validity 60.67%,
support 11.67%, and violations 23.46. The paired L2 reduction is -.01368
(-.02312 to -.00453), validity +6.0 points (+.33 to +11.67), violations
-4.09 (-6.91 to -1.33). The API model was saved, loaded through the normal
manifest and generated a real candidate. It is available at
`.artifacts/experiments/conditioning_projection/molecular/public_refresh`.
The generic core API now exposes the schedule via
`model.fit_head_on_samples(..., steps=400, generated_fraction=.5,
max_examples=2048, sample_refresh_interval=100)` without changing
default training settings.

**Is it just the number of synthetic draws?** An additional matched
public-API control samples the same four 2,048-example snapshots, with
the same seeds, 50/50 mixtures and 400 optimizer updates, but puts all
four snapshots into one upfront pool (one 400-update refresh window).
The repeated recipe instead trains on one snapshot at a time, refreshing
every 100 updates. Neither changes the field or optimizer. On the same
100 held-out queries:

| Schedule (identical four draws / 400 updates) | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Original | .62463 | 54.67% | 10.67% | 27.55 |
| Four upfront snapshots | .62329 | 64.00% | 10.67% | 22.63 |
| Four sequential refreshes (public API) | .61095 | 60.67% | 11.67% | 23.46 |

Repeated minus upfront L2 difference -.01234 (-.02222 to -.00326);
the validity difference -3.33 points (-7.67 to +.67), support +1.0
point (-2.0 to +4.0), and violations +.82 (-1.28 to +2.81) do not
establish differences. Upfront snapshots improve structure versus
the original but not conditioning fidelity; the sequential exposure
schedule therefore matters for the measured conditioning improvement
at this fixed draw/update budget. This was first a single-seed controlled comparison, not a universal
curriculum law. We then repeated the matched training with two more
prespecified seeds, retaining the same query panels, sampled-draw
budget, optimizer updates and test seeds:

| Training seed | Four upfront L2 ↓ | Sequential L2 ↓ |
|---|---:|---:|
| 3951 | .6233 | .6109 |
| 5279 | .6224 | .6278 |
| 8471 | .6285 | .6175 |

Sequential refresh improves mean conditioning fidelity in two of
three seeds. A hierarchical bootstrap resampling both training
seeds and distinct queries (stratified across the two query panels)
gives repeated minus upfront L2 -.0060 (-.0172 to +.0052), and
repeated minus original -.0059 (-.0171 to +.0059). With only three
training seeds this is descriptive uncertainty, not a general
training law. Relative to the original, repeated adaptation's
mean violations are reduced by 2.60 (-5.34 to -.06) and static
adaptation's mean validity improves by 7.56 percentage points
(+1.00 to +14.33); other structural intervals include no change.
Thus the direction is promising but the precise fidelity advantage
is seed-sensitive. Keep the explicit optional refresh schedule
rather than promoting a new default from one favorable seed.

Increasing the number of distinct examples in the alternative warm75
recipe from 2,048 to 11,179 at a fixed 600-update budget worsened dev
L2 .5910 → .6091, validity 59.9% → 55.2%, while support rose 6.8% →
9.4%. This fails the declared development guard and was not tested
on held-out graphs. A fixed-update increase in data reduces effective
passes and should not be interpreted as an equal-epoch scaling law.

## 11. Artificial graph cross-check

The learned context correction operates on the original four-parameter
condition, not an NSPPK sum. On the 38-condition independent test
panel (114 draws), the original correction drives latent context error
from .0943 to about 7 × 10^-8, yet the true structural error remains
39.39 versus 39.47 and exact recovery remains 1.75%. Support improves
11.4% → 13.2% and violations decline 51.04 → 46.55. Development-selected
correction is therefore the uncorrected control when prioritizing
structural fidelity under the support guard. Even almost exactly
matching the learned condition readout is not proof that the
parameters describe the realized graph.

## 12. Independent large-data feedback confirmation

The fresh matched run with all 11,179 training graphs uses the same
clean real-node head (800 updates), fixed point anchor, 1,200 flow updates,
600 sampled-head updates, 64 development and 36 independent test
references (three draws each). The raw-relative free-running feedback
target gradient ratio is .3; the ordinary control receives the same
optimization and decoder adaptation budget.

| Full fresh model | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ | Learned context error ↓ |
|---|---:|---:|---:|---:|---:|
| Ordinary | .6224 | 56.5% | 8.3% | 29.33 | .4322 |
| Relative free-running | .6094 | 55.6% | 10.2% | 25.45 | .3944 |

Actual L2 difference -.0130 (-.0400 to +.0111), learned context difference
-.0379 (-.0444 to -.0317), and violations difference -3.88 (-8.48 to +.69).
The full-data trend is favorable but the actual fidelity interval
includes zero and the shorter independent test in Section 6 contradicted
it. It is not a reliable new default. Field training time increased
from 48.9 to 78.1 seconds under concurrent load.

Direct mean/standard-deviation supervision of free-running node sets
was another experiment: short matched test L2 .6186 → .6098
(difference -.0088, -.0173 to +.0001), but chemical validity declines
78.1% → 61.5% (difference -16.7 points, -24.0 to -9.4). Thus
stronger aggregate anchoring also has a fidelity/validity trade-off.

## 13. Can verified experimental discoveries become a better generator?

Repeat the actual-versus-proxy counterfactual selection on an independent
large model: 1,024 training conditions, nine decodes per condition.
Actual guarded selection improves mean L2 .6073 → .5635 and violations
28.35 → 17.79 (73.1% strictly better conditioning). Proxy selection gives
.6095 and 32.45 violations, even while reducing proxy error .459 → .404.
On a separate 64-query development panel, actual guarded selection
improves .6130 → .5567 and violations 32.72 → 21.69; the proxy-selected
alternative is .5998 and 36.80 violations. The actual-selected outputs
have a worse learned context error than their originals (.479 versus .451).
This confirms that useful real moves exist, but the proxy is not a
reliable selector.

Counterfactual latent-shift distillation and decoder imitation are
separate processes. In the short field experiment, after 600 actual
guarded distillation updates, held-out L2 .6236 → .6269 (paired
difference +.0032, -.0026 to +.0090), validity 76.0% → 73.4%, support
16.1% → 14.1%. There is no established gain. The unconstrained shift
variant also has no clear gain.

The verified decoder experiment freezes the original field, teaches
the decoder from the *original* sampled node embeddings using
conventionally aligned real graph targets, original-decoded pseudo
targets, proxy-selected pseudo targets or actual-selected verified
graph targets. All receive 400 head updates and 50% real imitation.
The actual-selected training graphs are demonstrably better, but
copying them as hard targets does not generalize:

| Short model, 64 × 3 raw draws | Actual L2 ↓ | Valid ↑ | Support ↑ |
|---|---:|---:|---:|
| Conventional aligned imitation | .6221 | 74.0% | 14.6% |
| Original-decoded pseudo targets | .6449 | 67.2% | 11.5% |
| Proxy-selected targets | .6498 | 58.9% | 14.6% |
| Actual-selected verified targets | .6449 | 58.9% | 13.0% |

Actual-selected hard copying is worse than conventional aligned
imitation: +.0228 L2 (+.0113 to +.0350), and -15.1 points validity
(-22.4 to -7.3). Verified-quality targets need not be compatible with
the original generated node coordinates. Actual preference learning,
which ranks a better graph above its original alternative rather than
requiring every label and edge to be copied, is tested separately.

### Preference instead of hard copying

The failed hard-copy teacher motivates a weaker and more meaningful
objective: keep the same original generated node embeddings and request,
and compare the original decoded graph G0 to a verified better
counterfactual G+. Use the typed decoder's log score (node types,
degree, edge existence and edge types) for both graphs. Increase the
new decoder's preference for G+ relative to G0, relative to its frozen
original score difference. The loss uses a softplus pair comparison
with temperature .1, weighted by the actual descriptor improvement
(clipped after normalization). Proxy-selected targets use predicted
improvement with the same learned-violation guard. All arms retain
50% real and 50% reference-aligned sampled imitation, and KL trust to
the original generated logits; the preference gradient norm is balanced
to .3 of the imitation-plus-trust gradient. The field is frozen.

On short 400-update held-out runs, actual preference improves L2
versus trust-only and proxy-preference controls (both about .0094),
but loses almost ten points of reported chemical validity versus
trust-only. The development-selected 200-update checkpoint is a more
balanced comparison. Matching *all* controls to 200 updates gives:

| Short, 64 × 3 raw draws, matched 200 head updates | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Reference-aligned imitation | .62956 | 81.25% | 10.42% | 20.79 |
| Imitation plus original-head trust | .62496 | 81.25% | 13.02% | 20.14 |
| Proxy-preference | .62315 | 73.96% | 16.67% | — |
| Actual verified preference | **.61683** | 79.17% | 11.98% | 20.94 |

Actual preference versus aligned imitation: L2 -.01273 (-.02581 to
-.00165); versus trust-only: -.00813 (-.01597 to -.00012).
Validity differences of -2.08 points are not established, nor are
support or violation differences. Versus proxy preference the L2
difference -.00632 (-.01422 to +.00146) is uncertain. This is encouraging
evidence for learning from actual discrepancies instead of simply
forcing the node field to match an inaccurate context observer.
Independent full-data confirmation is required before recommending a
new training default.

## 14. Cross-domain transfer of repeated decoder snapshots

The core API also works for condition-disjoint artificial graphs with
an opaque four-parameter condition. Freeze the balanced shortest-path
union/pair-anchor model, replay 2,048 training graphs and use 400
head updates. Compare the original, one fixed snapshot, and four
fresh snapshots of 100 updates each. All three are prespecified and
evaluated on the same 38 unseen conditions (114 raw draws):

| Decoder schedule | True structural error ↓ | Exact ↑ | Learned support ↑ | Violations ↓ | Aligned edge AP ↑ |
|---|---:|---:|---:|---:|---:|
| Original | 40.10 | 2.63% | 11.40% | 48.75 | .542 |
| One static snapshot | 39.44 | 1.75% | 12.28% | 50.63 | .556 |
| Four sequential snapshots | 40.89 | 1.75% | 11.40% | 51.42 | .558 |

Repeated minus original true structural error +.79 (-2.18 to +3.90),
support +0 points (-6.14 to +5.26), and violations +2.68 (-5.82 to
+12.49) are inconclusive. Both adaptation variants improve the
reference-aligned edge readout, but not actual condition compliance.
The transfer test does not warrant making repeated adaptation the
default in both domains.


### Full-model independent preference confirmation

The 200-update actual-preference recipe was fixed by the short
development experiment, then repeated on the full-strong frozen
field/head with a separate 1,024-training-condition counterfactual
cache. Use the actual descriptor improvement and learned support guard;
compare matched aligned imitation and imitation-plus-trust training,
both at 200 updates. On the 36-query independent panel:

| Full frozen field, 36 × 3 raw draws | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Original | .61641 | 54.63% | 11.11% | 25.69 |
| Aligned imitation | .62007 | 61.11% | 12.96% | 27.14 |
| Imitation + trust | .62567 | 56.48% | 12.96% | 26.98 |
| Actual verified preference | **.60256** | **62.04%** | 12.04% | **22.56** |

Actual preference versus trust: actual relative L2 -.02311
(-.04284 to -.00783), violations -4.43 (-8.67 to -.53).
Versus aligned: actual relative L2 -.01750 (-.04148 to +.00081),
violations -4.58 (-7.90 to -1.40). Validity/support differences are
uncertain. Against the original model the L2 improvement estimate
is -.01385 (-.03040 to +.00251), so superiority to the unadapted
checkpoint alone is not yet established. This is much stronger
evidence for a useful *actual* feedback signal than hard-copy
distillation or repeatedly optimizing the learned reverse map.
The complementary held-out panel and combined adaptation control
are reported in the executed notebook.

The fixed full preference recipe was evaluated on the complementary
64 held-out references with seed 4972 as well, for 100 distinct queries
and 300 raw draws. No further model or hyperparameter selection used
these queries:

| Full model, pooled 100 queries | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Original unadapted | .62463 | 54.67% | 10.67% | 27.55 |
| Matched aligned imitation | .61878 | 62.00% | 11.67% | 27.06 |
| Matched imitation + trust | .62108 | 58.33% | 12.33% | 26.45 |
| Actual verified preference | **.60670** | 58.33% | **12.33%** | **24.27** |
| Repeated snapshot API, seed 3951 (Section 10) | .61095 | 60.67% | 11.67% | 23.46 |

Actual preference versus aligned imitation: L2 -.01208 (-.02324 to
-.00252), violations -2.79 (-4.79 to -.83). Versus the trust control:
L2 -.01438 (-.02427 to -.00573), violations -2.18 (-4.51 to -.05),
with the same mean validity/support. Versus the unadapted checkpoint:
L2 -.01793 (-.0282 to -.0083) and violations -3.28 (-5.69 to -1.00),
with uncertain validity/support gains. Versus the four-refresh
checkpoint: L2 -.00425 (-.0140 to +.0052), validity -2.33 points
(-8.33 to +3.33), violations +.81 (-1.45 to +3.04); neither is shown
to uniformly dominate the other.

This is the clearest replicated *conditioning-feedback* result:
actual verified graph preferences beat matched imitation or
trust-only adaptation on both the short and larger training
representations without an established structural-validity cost.
The final 200 head updates took 6.75 seconds on the full model,
but obtaining the teacher's verified alternatives was much more
expensive: 9,216 decoded training proposals took about 1,071 seconds
in the concurrent experiment, plus target preparation. It should
be treated as a budgeted learning-from-experimentation phase, not
a cheap loss added to every ordinary training step. When the
condition is opaque, an independent scalar verifier is necessary
to supply the preference; the learned proxy is not a sufficient
substitute for verified local feedback.

Loadable research checkpoint:
`.artifacts/experiments/conditioning_fidelity/registered/full_actual_preference200`.
The research path is separate from the maintained model pointers.

## 15. Combined repeated refresh and actual preference

As a final exploratory combination, start from the registered four-refresh
full head, keep the field bitwise unchanged, and reuse the original
full model's verified training-side G+/G0 pairs (off-policy for the
refreshed head). Compare 200 actual preference updates with 200
additional trust-only updates, exactly the same replay pairs/weights,
learning rate, gradient-ratio settings and test seeds.

| Pooled full model, 100 held-out queries × 3 | Actual L2 ↓ | Valid ↑ | Support ↑ | Violations ↓ |
|---|---:|---:|---:|---:|
| Unchanged original model | .62463 | 54.67% | 10.67% | 27.55 |
| Starting repeated-refresh head | .61089 | 61.00% | 11.67% | 23.44 |
| Actual preference alone | .60670 | 58.33% | 12.33% | 24.27 |
| Refresh + 200 trust-only steps | .61801 | 57.33% | 11.67% | 23.88 |
| **Refresh + 200 actual-preference steps** | **.60507** | **60.33%** | **14.00%** | **22.78** |

Versus matched added trust: L2 -.01294 (-.02203 to -.00521),
validity +3.0 points (-1.0 to +7.33), support +2.33 points
(-1.01 to +5.67), violations -1.10 (-3.31 to +1.01).
Versus the unchanged original: L2 -.01956 (-.02853 to -.01068),
violations -4.77 (-7.97 to -1.81), with favorable but uncertain
validity/support gains. Relative to starting repeated refresh,
L2 -.00582 (-.01468 to +.00298); relative to preference alone,
L2 -.00163 (-.0107 to +.0075). Neither incremental superiority is
established. This is the best balanced **point estimate** in this
matched molecular panel, not proof that the combination universally
dominates the individual methods.

The combined 200 preference updates took 6.09 seconds and the
trust-only control 5.13 seconds in the concurrent experiment.
The already-collected 9,216 training-side proposals (1,071 seconds)
and verified target preparation (about four minutes) are reused,
not counted as free data. The combination is exploratory and
was motivated by the preceding results; a fresh training-seed/data
replication is needed before promoting it into ordinary training.

**Best point-estimate research checkpoint**, loadable by
the ordinary molecular generation notebook:

`.artifacts/experiments/conditioning_fidelity/registered/full_refresh_actual_preference200`

The manifest and model hash were verified, the underlying field was
unchanged, and an ordinary generation sample decoded successfully.
The production checkpoint and the five maintained notebook settings
were not changed by these experiments.

## Recommendation

Keep the current joint field and auxiliary pair-distance prediction.
For ordinary decoder adaptation, the explicit repeated sampling
API is available and is better aligned to its sampled latent
distribution, though its fidelity improvement is seed-sensitive.
For a stronger conditioning signal, retain the ordinary imitation
objective and train a conservative pairwise preference from
independently measured realized graph improvements. Do not replace
the exact observed molecular condition with a stronger learned
proxy alone; absolute observer calibration does not solve local
decoder discontinuities. The general preference method needs a
reliable external observer/scalar verifier wherever the condition
itself cannot be evaluated on actual graphs. It is research code
at present, not an automatic default.
