# Learning curves: data, capacity, and free-running geometry

The distance-anchor study established that real node embeddings encode
strong relational information: the typed head reads 87% of molecular
shortest-path classes correctly, but only 23% from generated embeddings
aligned to a specific reference. A conditioning vector need not identify
one unique graph, so reference alignment is diagnostic, not a feasibility
oracle. The question is whether a larger dataset, model or training
budget helps the conditional field to realize coherent configurations.

## Experimental controls

- All data-size arms use the same labeled distance 1–6 operator features,
  64-dimensional node representation, NSPPK condition, width 128,
  three layers, pair-distance loss weight .7, and the same 64 unseen
  molecular references with three raw draws each.
- The data sweep uses 512, 1,024, 2,048, 4,096 and 8,192 training graphs,
  identical update budgets (600 head, 1,000 point field, 800 flow,
  400 sampled-head adaptation), and the same 32 validation references.
  This is a fixed-compute learning curve, not an equal-epoch experiment.
- Compare width 128 and 256, longer training, and stronger structural
  loss separately on the 2,048-example corpus. Width affects both the
  field and typed head.
- A separate full-data study uses 11,179 graphs, 64 validation instances,
  36 different held-out queries and a common longer training schedule.
- Record independent NSPPK fidelity, raw chemical validity, learned
  Boolean feasibility, unsupported-fragment count, training time
  and actual node-role geometry. Fit only a descriptive log-log slope
  where enough matched data sizes are complete; report query-cluster
  uncertainty and avoid extrapolating beyond the observed range.

## Free-running trajectory supervision

Ordinary flow matching constructs a state along a path between a sampled
prior and a real target. The graph head supervises the predicted terminal
state, but that state is partly derived from the real graph. At inference
there is no such real target in the state trajectory.

The optional `TrainingSettings(rollout_weight=..., rollout_steps=2)`
adds a differentiable, free-running endpoint objective on the same
conditional prior used in inference. A small number of Euler steps
generates a node set, which is then aligned by Hungarian matching to the
real training set. Its node reconstruction, typed graph loss and context
loss are scored; the ordinary flow-matching objective remains in place.
The graph head and conditional anchor stay frozen during field learning.
Zero weight preserves the original computational path. This is
an additional imitation signal on the model's own free-running states,
not an external oracle or a new graph-family constraint.

Compare equal optimizer updates from the same checkpoint, retaining all
real data and measuring elapsed time independently. The additional
rollout can increase computation and may reduce diversity if weighted
too strongly. It is not enabled by default.

See [the executed learning-curve notebook](../../notebooks/experiments/14_learning_curve.ipynb).

## Fixed-compute learning curve: measured results

| Training graphs | Flow batch-equivalent passes | Raw RDKit valid | Raw learned support | Mean unsupported count | Independent NSPPK L2 | Generated edge AP | Actual-node edge AP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 200 | 24.0% | 6.8% | 41.39 | .626 | .260 | .948 |
| 1,024 | 100 | 42.7% | 8.3% | 38.31 | .640 | .261 | .966 |
| 2,048 | 50 | 59.9% | 9.4% | 25.58 | .625 | .268 | .971 |
| 4,096 | 25 | 45.8% | 6.2% | 30.29 | .616 | .279 | .968 |
| 8,192 | 12.5 | 55.2% | 9.4% | 27.18 | .620 | .307 | .970 |

The edge AP values for generated node embeddings use an optimal reference
assignment only for measurement. Node and edge counts are exact on all
these requests because the observed descriptor exposes them. The genuine
positive trend is the increasing generated-edge AP, generated node-label
accuracy (.799 to .835) and decreasing reverse-context error (.472 to
.408), while the actual-node decoder is already near-perfect. More data
is helping the field, although raw validity amplifies many local errors.

A descriptive no-floor log-log fit over the five matched sizes gives:

- Unsupported fragment count approximately proportional to data size
  raised to −0.155 (paired query-bootstrap 95% interval for the positive
  exponent .101 to .213).
- Invalid fraction exponent .161 (.098 to .234).
- Conditioning L2 exponent .009 (.001 to .017), essentially flat over
  this range.

These are slopes of a fixed-update sweep, **not universal scaling laws**.
The estimates do not include variation from different initializations,
and the validity curve is non-monotonic. Do not extrapolate outside this
small range. The training budget needs to scale with data if the intention
is to keep the same number of passes.

Preparation took 40, 58, 82, 149 and 245 seconds respectively, while
neural times ranged from 106 to 227 seconds for the common update budget.
The measurements occurred under different concurrent workloads (and the
2,048-example baseline predates the fused worker optimization); preparation
and neural throughput should not be interpreted as isolated timing laws.

## Capacity versus what the model is learning

| Variant, 2,048 graphs | Field parameters (including frozen anchor) | Flow validation loss | Raw RDKit valid | Learned support | NSPPK L2 |
|---|---:|---:|---:|---:|---:|
| Width 128, graph weight .035 | 2.05M | .760 | 59.9% | 9.4% | .625 |
| Width 256, graph weight .035 | 5.96M | .684 | 31.8% | 6.2% | .599 |
| Width 128, more updates | 2.05M | see notebook | 29.7% | 4.2% | .605 |
| Width 128, graph weight .14 | 2.05M | different objective | 73.4% | 13.0% | .627 |
| Width 128, graph .14, restore validation-best weights | 2.05M | different objective | 74.5% | 13.5% | .634 |
| Width 256, graph .14, restore validation-best weights | 5.96M | different objective | 33.3% | 5.2% | .597 |

Increasing hidden width or training the original weakly structurally
supervised model for longer did improve independent conditioning fidelity,
but reduced raw plausibility. Width 256 also improves true-node
shortest-path prediction (86.8% to 90.7%). This is a mismatch between
training objective and actual graph quality, not evidence that the richer
features lack information. The width experiment changes both the field
and typed head, so the subsequent field-only capacity override isolates
that distinction more cleanly.

### Gradient measurements

On four common training batches of 32 graphs, with the trained field and
head frozen for gradient measurement:

| Variant | Weighted graph gradient / node gradient norm | Weighted reverse-context gradient / node gradient norm | Graph-node gradient cosine |
|---|---:|---:|---:|
| Initial graph weight .035 | .436 | .00163 | .333 |
| Strong graph weight .14 | .897 | .00189 | .344 |
| Multiscale strong graph weight .14 | .711 | .00258 | .370 |
| Width 256, graph weight .035 | .469 | .00616 | .407 |

The weights in the loss imply neither equal gradients nor equal learning
pressure. The stronger graph supervision brings its gradient close to
the node-loss gradient, while the context gradient is nearly negligible.
The latter motivates explicitly testing stronger reverse feedback. The
gradient alignment is positive on average rather than systematically
opposed.

### Independent full-training confirmation

On 11,179 actual training graphs, a different training seed and a
disjoint set of 36 held-out requests (108 raw proposals):

| Field / supervision | Raw valid | Raw support | Unsupported count | NSPPK L2 |
|---|---:|---:|---:|---:|
| Local AbstractGraph only | 33.3% | 3.7% | 37.56 | .615 |
| Manual label-pair anchors | 21.3% | 4.6% | 38.29 | .604 |
| Literal operator + distance, graph weight .035 | 29.6% | 6.5% | 37.89 | .597 |
| Literal operator + distance, graph weight .14 | 58.3% | 12.0% | 23.25 | .608 |

The stronger objective improves validity relative to the same literal
operator and weak graph loss by +28.7 percentage points (paired query
bootstrap +14.8 to +41.7), and reduces unsupported counts by 14.64
(−21.60 to −7.33). Conditioning L2 changes by +.0115 (−.0091 to +.0307);
the support rate changes by +5.6 points (−1.9 to +13.9). Compared with
local features alone, both validity and support improve, with no
established difference in condition fidelity. This replicates the
benefit of stronger structural supervision across a second seed, larger
data set and independent test queries.

The fitted full-data stronger model can be opened in the standard
molecular generation notebook by setting `RUN_DIRECTORY` to
`.artifacts/experiments/abstract_anchor_confirmation_strong/molecular/operator_aux_graph014`
(relative to the repository root, or give the absolute path). Its
research manifest is saved alongside the model, and the production
latest-run pointer is intentionally unchanged.

## Separate experiment: unlabeled unions of shortest paths

A path-distance pair feature describes the endpoints. The distinct
geodesic-union feature describes every node participating in the union of
all equally shortest paths joining those endpoints, including internal
nodes. It can distinguish a branch junction that lies on many paths from
a peripheral node with similar local properties. Even cycles are handled
by the union rather than choosing one arbitrary shortest route.

We append disjoint operator blocks obtained directly from
`compose(union_of_shortest_paths(length=interval), unlabel())`.
The actual upstream operator deduplicates identical mapped fragments,
for example when two endpoint pairs of a four-cycle produce the same
entire cycle. Node identities are preserved, and node/edge labels are
ignored only within these blocks. The original labeled features and
feasibility estimator are unchanged. Molecular arms compare short
unlabeled unions, multiscale unions, and replacement of pair anchors;
artificial arms test the extra long-range unions because the existing
unlabeled base already contains a length 1–4 union operator.

The generic implementation is `OperatorBlockNodeTransformer`. It accepts
any callable AbstractGraph decomposition and uses a distinct feature
namespace for each. This permits new domain priors without adding a
special case to the field or decoder. The experiment uses a block weight
of .5 before the same final SVD dimension.

### Compact opaque conditioning inside the field

The external condition stays in its original coordinates. An optional
train-only truncated SVD of normalized conditioning vectors acts **inside
the field** (ranks 128 or 256 in the experiment), rather than replacing
the input supplied by the caller or the measured descriptor. The point
anchor and the conditional flow share the same frozen projection. The
inventory estimator, typed head and reverse observer still receive the
original condition. This separates the statistical learning problem of
a compact field input from the ambition of matching a rich external
descriptor. Unless validation establishes a benefit, the default remains
the original input.

### Repeated training and free-running supervision

The stronger structural objective also improves chemical validity on a
second short-data initialization: 48.4% to 66.1% raw RDKit validity at
seed 914, with unsupported counts 28.45 to 23.91. The learned support
rate changes from 12.5% to 10.4%. Inference temperature/solver sweeps
did not rescue the width-256 model or consistently improve support
after validation-only selection.

A matched 800-update continuation with differentiable reference-matched
two-step rollouts does not outperform ordinary continuation: raw validity
60.4% for ordinary continuation versus 51.0% (weight .3) and 52.6%
(weight .8). Independent NSPPK L2 is .613, .619 and .620 respectively.
This is evidence against adding the extra endpoint imitation term by
default. We retain it as an optional research control.

The longer free-running checkpoint curve gives an even sharper lesson:
after 2,400 extra updates starting from the strong 2,048-example model
with its adapted head frozen, the independent validation-selected
checkpoint remains the initial one, both with and without the additional
rollout objective. Raw test validity changes from 71.4% initially to
17.2% with ordinary continuation and 21.4% with rollout continuation;
independent fidelity also worsens. Thus a low training loss is not enough
to select checkpoints in this regime. We test low-learning-rate
continuation and a larger-data checkpoint curve separately.

See the observer audit in Notebook 14: calibrating the set-to-context
network on real plus generated embeddings paired with the actual
re-embedded graph reduces the held-out generated-state readout L2 from
.504 to .463, but does not reliably improve the final generator with
the current feedback rule. It is evidence of a correctable distribution
shift in the observer, not yet a generative advantage.

## Additional checks on the source of the error

Keeping the typed head and context readout at width 128 while changing
only the field makes the comparison cleaner. On the short matched
strong-supervision study, a width-256 field improves NSPPK L2 from .634
to .612 but reduces raw validity from 74.5% to 57.8%. A six-layer field
gives 77.1% raw validity and 11.5% learned support versus 74.5% and 13.5%
for three layers; these differences are inconclusive. Larger field capacity
is therefore not an automatic solution to structural plausibility.

An optional 128-dimensional fixed projection of the external condition
inside the field yields .620 independent NSPPK L2 versus .634 for the
unprojected strong baseline (paired difference −.014, interval −.025 to
−.003). Learned support is unchanged at 13.5% and raw validity changes
from 74.5% to 71.4% (inconclusive). Rank 256 gives 77.6% raw validity,
13.5% support and .626 fidelity. The raw conditioning API and the
typed head's raw condition are unchanged; this is a promising
data-efficiency alternative, not a mandatory projection.

Increasing the full-data strong-supervision run's stage budgets from
800/1,600/1,200/600 to 1,600/4,000/3,200/1,200 and restoring the
best surrogate-validation weights made raw generation worse:
49.1% validity, 4.6% support, 29.20 violations and .622 NSPPK L2 versus
58.3%, 12.0%, 23.25 and .608. Even a lower-learning-rate continuation
of the already adapted full-data model degraded the validation generation
curve. The training objective is not an adequate standalone checkpoint
criterion; a measured actual-graph validation curve is essential.

Endpoint re-matching (align typed graph targets to the predicted terminal
state instead of reusing the source transport assignment) keeps the
velocity objective unchanged but did not improve the short strong arm:
71.4% validity, 8.9% learned support, .634 L2. This option remains
experimental and disabled.

## Practical generation on full-data independent queries

One initial draw for each of 36 common unseen molecule references,
up to 24 scored learned-feasibility repairs per unsupported graph.
No RDKit oracle is consulted by the repair. Reports retain failed raw
candidates for the all-request fidelity measure.

| Model | Raw valid | Raw supported | Accepted support after repair | Valid after repair or raw | Mean repair evaluations | All-request NSPPK L2 |
|---|---:|---:|---:|---:|---:|---:|
| Existing full NSPPK anchored flow | 14/36 | 3/36 | 15/36 | 19/36 | 18.44 | .561 |
| Local AbstractGraph | 14/36 | 1/36 | 14/36 | 18/36 | 20.44 | .601 |
| Literal pairs, graph .035 | 11/36 | 1/36 | 12/36 | 16/36 | 21.11 | .591 |
| Literal pairs, graph .14 | 21/36 | 6/36 | 20/36 | 26/36 | 16.00 | .610 |

Every support-accepted candidate in this small sample was RDKit-valid.
The stronger abstract model produces more accepted molecules with fewer
repair evaluations, but the existing NSPPK model better preserves the
requested descriptor. Do not confuse this practical one-draw comparison
with the primary three-draw raw ablation.

### Reference against the current NSPPK production workflow

The saved full-data NSPPK anchored-flow checkpoint, measured with the same
36 held-out requests and three raw draws (not an equal-update architecture
ablation), gives 42.6% RDKit validity, 15.7% learned support, 23.90 unsupported
fragments per graph and .578 independent NSPPK L2. The stronger
AbstractGraph model improves RDKit validity (58.3%) but does not dominate
both learned support and independent fidelity (12.0%, .608). This
distinction matters: better validity is not sufficient evidence that the
abstract representation should replace NSPPK for molecular conditioning.
The generic learned repair is practically helpful, as measured separately.

Longer field-only training also failed to improve the 8,192-example
checkpoint. The validation curve deteriorated from 50% raw valid initially
to 15.6% after 2,400 updates; a support-first selection on a very small
number of validation passes incorrectly selected the last checkpoint.
On test, validity fell from 55.7% to 17.7%, support from 8.9% to 3.1% and
violations increased from 27.39 to 51.36. Even low-learning-rate cosine
continuation of the full-data strong model left its initial checkpoint
best under validation selection (test validity 58.3% initially versus
14.8% at the final 1,600-update checkpoint). The result suggests that
repeated field optimization against a previously adapted decoder head can
move the field away from the distribution on which that head is useful.
This is a hypothesis, not a proved cause. Actual validation measures
should include aggregate violations and fidelity, rather than relying
on sparse Boolean support passes or velocity loss alone.

## Further capacity and training controls

| Short 2,048-example strong-supervision variant | Raw valid | Raw support | Unsupported count | NSPPK L2 |
|---|---:|---:|---:|---:|
| Field width 128, restore-best | 74.5% | 13.5% | 22.03 | .634 |
| Field-only width 256 | 57.8% | 12.5% | 25.54 | .612 |
| Field-only depth 6 | 77.1% | 11.5% | 24.03 | .631 |
| Condition projection inside field, rank 128 | 71.4% | 13.5% | 21.73 | .620 |
| Condition projection inside field, rank 256 | 77.6% | 13.5% | 23.02 | .626 |
| Reverse weight .02 with graph .14 | 69.3% | 14.6% | 22.78 | .629 |
| Reverse weight .05 with graph .14 | 69.3% | 15.6% | 23.40 | .623 |
| Reverse weight .5 with graph .14 | 69.3% | 15.1% | 22.52 | .627 |
| Reverse weight 1.0 with graph .14 | 67.7% | 7.8% | 24.15 | .619 |

The stronger reverse weights move along a validity/fidelity trade-off and
are not a universal gain. On the independent full-data split, increasing
the field alone to width 256 gives 44.4% validity, 10.2% learned support
and .602 L2 compared with 58.3%, 12.0% and .608 for width 128. Likewise,
raising reverse weight to .05 gives 50.9%, 10.2% and .625. These
confirmations argue against simply increasing capacity or context
weight without validating the resulting graph.

A clean real-node-trained structural teacher for additional field learning
reduces the collapse seen when continuing against the previously adapted
head. However, its validation-selected 800-update checkpoint still gives
only 44.3% test validity versus 71.4% at the initial checkpoint; the
final 1,200-update checkpoint gives 32.8%. It is not a reliable improvement.
The additional frozen-head-only adaptation experiment produces 79.7%
raw validity and 14.6% support with one new draw per request, versus
77.1% and 12.5% with four. The single-draw improvement is exploratory
(on the same short query set), and fidelity is slightly worse (.634);
larger sampled snapshots do not help in this comparison.

**Interim recommendation:** For the molecular AbstractGraph node
representation, the most reproducible change is explicit shortest-path
supervision (weight .7) and stronger typed-graph feedback (weight .14).
Keep the 128-wide field initially, preserve independent exact descriptor
evaluation, and select checkpoints using actual validation-generation
quality. Do not enable trajectory replay, endpoint rematching, longer
training, or extra capacity merely because their surrogate loss falls.

## Final independent full-data comparison and recommendation

| Full-data model, 36 independent references × 3 raw draws | Raw RDKit valid | Learned support | Unsupported count | NSPPK L2 |
|---|---:|---:|---:|---:|
| Existing NSPPK checkpoint (different training history) | 42.6% | 15.7% | 23.90 | .578 |
| Original local AbstractGraph | 33.3% | 3.7% | 37.56 | .615 |
| Literal pair operators, graph .035 | 29.6% | 6.5% | 37.89 | .597 |
| Literal pair operators, graph .14 | 58.3% | 12.0% | 23.25 | .608 |
| Strong graph objective, longer schedule | 49.1% | 4.6% | 29.20 | .622 |
| Strong graph objective, reverse weight .05 | 50.9% | 10.2% | 28.53 | .625 |
| Strong graph objective, field-only width 256 | 44.4% | 10.2% | 26.49 | .602 |
| Strong graph objective, internal condition SVD 128 | 50.0% | 12.0% | 26.91 | .626 |

The compact-condition full-data model reduces the number of field parameters
from 2.05M to 1.06M, with the same typed head and external conditioning
dimension. Its neural training time was 134 seconds versus 218 seconds
for the unprojected strong variant (approximately 39% shorter on these
concurrently running experiments). Preparation took longer (344 versus
276 seconds), so this is not an isolated end-to-end speed benchmark.
The paired differences in validity, support, fidelity and violation counts
are inconclusive; there is no confirmed quality improvement on the full
data. The compact projection is a reasonable optional efficiency tradeoff
rather than a required feature.

### Recommended settings

For the present small molecular graphs and the AbstractGraph family, use
64-dimensional projected node representations with separate labeled
endpoint-pair features at distances 1–6, a 128-wide joint regression anchor
and conditional flow, pair-distance weight .7, and graph-supervision
weight .14. Four Euler inference steps remain a reasonable default; the
validation-selected alternative settings did not replicate a consistent
benefit in learned support. Use the generic connected typed decoder,
Boolean learned support, and the existing bounded node-local repair.

The full-data configuration is confirmed relative to both the same
weakly supervised abstract model and the original local-only abstract
representation. It does not dominate the separate NSPPK generator on
conditioning fidelity or raw learned support. Treat those objectives as
explicit trade-offs; keep the NSPPK generator available when fidelity
is more important. Do not claim a single universally best model.

The research evidence does not justify enabling differentiable rollout
imitation, endpoint rematching, additional decoder draws, or the
unlabeled shortest-path union extension by default. The useful lesson is
to balance actual graph supervision against the ordinary set/flow loss,
then choose training duration using independently measured generated
structures instead of relying solely on the velocity objective. Future
work should use several independent initialization seeds and larger
equal-exposure learning curves before asserting a general scaling law.

### Inspect the models

The standard molecular generation notebook can select a research directory
explicitly via `RUN_DIRECTORY` (using the repository-root absolute path):

- Full, structurally supervised model:
  `.artifacts/experiments/abstract_anchor_confirmation_strong/molecular/operator_aux_graph014`
- Full, compact-conditioning model:
  `.artifacts/experiments/abstract_anchor_full_projection/molecular/operator_full_context128`
- Entirely AbstractGraph sum conditioning, 128 total node coordinates:
  `.artifacts/experiments/abstract_anchor_sum_capacity/molecular/operator_sum_dim64_strong`

Each has a verified manifest and a reloadable fitted model. The default
production model pointer and the user's maintained notebooks are not
changed by these research trials.
