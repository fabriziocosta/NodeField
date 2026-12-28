# Experimental learning: larger matched factorial study

**Completed, 28 December 2026.** All 24 planned stage/arm evaluations across three complete factorial runs finished within the two-hour window: 4,096 and 8,192 molecular training graphs and 2,048 pristine + 6,144 degraded artificial graphs. The next larger rungs were not started because insufficient time remained. See the [sequential scaling protocol](experimental_learning_scaling_protocol.md).

## Design

A matched factorial study isolates interleaved field feasibility learning (off or on) and independently verified decoder preferences (off or on). Every branch uses identical data and initialization within its domain and seed. The field uses the anchor and four-step conditional flow, followed by decoder adaptation. After adaptation, the three decoder controls are:

- **No preference:** the unchanged adapted decoder.
- **Preference:** 200 updates using independently evaluated alternatives collected on 384 training examples.
- **Matched imitation:** 200 extra imitation updates, with the same example count and learning rate as preference training.

The original anchor has 600 decoder-head updates and 1,600 field updates; the flow has 1,200 updates; adaptation has 300 updates. Interleaved feasibility training is applied to the anchor, not the later flow or decoder stages. Minimum fragment support is 3 in every arm. All evaluations measure actual raw discrete graphs without generation-time feasibility rejection or structural repair. This isolates training effects rather than the effectiveness of post-processing.

The molecular cohort comprises 4,096 training graphs, 64 validation and 64 scaffold-held-out test graphs; four raw draws for each final query, with paired seeds. Anchor diagnostics use 32 held-out queries and two draws. Artificial training uses 2,048 pristine plus 6,144 degraded graphs, with unseen parameter combinations as test conditions. Seed 28701 is fixed within the first rung. Resampling intervals are paired by test query, not by individual draw, and are exploratory.

## Molecular rung 0: 4,096 examples

| Feasibility learning | Decoder | Mean relative L2 | Best-of-4 L2 | Raw support | RDKit valid | Mean violations | Training time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | No preference | .5254 | .4896 | 0.8% | 24.2% | 63.85 | 261 |
| Off | Preference | .5202 | .4898 | 1.2% | 26.2% | 62.43 | 724 |
| Off | Matched imitation | .5225 | .4878 | 1.2% | 19.1% | 68.65 | 275 |
| On | No preference | .5375 | .4931 | 2.3% | 28.1% | 64.41 | 325 |
| On | Preference | .5290 | .4930 | 3.1% | 24.6% | 64.20 | 839 |
| On | Matched imitation | .5274 | .4904 | 2.0% | 21.5% | 68.74 | 339 |

All 256 raw draws per arm decoded; each arm generated four distinct typed graphs per query on average. No exact typed isomorphic matches were observed. The time column excludes shared representation fitting and evaluation; concurrent workloads mean that elapsed time is indicative.

### Preference versus the matched extra-imitation control

| Field feasibility | Best-of-4 L2 delta [95% interval] | Violation delta [95% interval] | RDKit validity delta, pp [95% interval] |
|---|---:|---:|---:|
| Off | +.0020 [-.0038, +.0082] | -6.22 [-11.00, -1.62] | +7.0 [+2.0, +12.1] |
| On | +.0026 [-.0024, +.0073] | -4.54 [-9.60, +0.78] | +3.1 [-2.7, +9.0] |

Preference training produced 281/384 and 296/384 verified pairs respectively, with mean measured gain about .043 for each. Both schedules executed 200 updates; validation selected step zero as the best checkpoint. Fixed-update training deliberately did not restore the best checkpoint for this comparison. These data therefore show that better verified alternatives exist, but not that training on them improves held-out condition fidelity. Against the unchanged decoder, preference training had near-zero best-of-four L2 effect and inconsistent validity effects (+2.0 and -3.5 percentage points). Relative to matched imitation, its structural benefit is promising but its additional computational cost is considerable.

### Feasibility learning

For the adapted decoder without preference, interleaved feasibility learning changed mean best-of-four L2 by +.0035 (paired interval [-.0042, +.0115]), mean violations by +.56 ([-5.34, +6.47]), support by +1.6 percentage points ([-.4, +4.7]) and RDKit validity by +3.9 points ([-3.1, +10.9]). Anchor-only comparisons likewise lack a consistent benefit. There is no demonstrated interaction with decoder preference in the conditioning metric.

**First-rung decision:** the additional conditioning benefit is not established, and there is mixed evidence on structural validity and support. The completed next molecular rung used 8,192 training graphs, 128 test queries, 3,200 anchor updates, 2,400 flow updates, 600 adaptation updates and 400 preference updates on 768 examples. The original first-rung seed has been preserved; its automatically initiated second seed was interrupted at preparation to prioritize doubling.

## Artificial rung 0: 2,048 pristine + 6,144 degraded graphs

| Field feasibility | Decoder | Mean grammar error | Best-of-4 error | Raw support | Exact grammar | Mean violations | Training time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | No preference | 45.05 | 33.58 | 17.6% | 2.0% | 41.69 | 270 |
| Off | Preference | 47.07 | 35.71 | 16.2% | 1.7% | 48.39 | 1609 |
| Off | Matched imitation | 46.32 | 34.70 | 16.7% | 1.5% | 42.89 | 287 |
| On | No preference | 58.73 | 45.30 | 12.3% | 0.2% | 73.77 | 387 |
| On | Preference | 59.02 | 44.19 | 14.0% | 0.7% | 76.02 | 1755 |
| On | Matched imitation | 62.76 | 48.66 | 10.5% | 0.0% | 108.89 | 408 |

102 unseen parameter combinations, 408 raw draws per final arm. All decoded. Mean typed diversity per query ranged from 3.94 to 3.99; exact grammar success is not exact typed isomorphism (none). Quality error, as measured on the actual graph, ranged from 1.467 (off, matched imitation) to 1.851 (on, no preference).

### Field feasibility learning

The no-preference comparison worsened best-of-four grammar error by 11.73 [8.04, 15.49] (35%), increased violations by 32.08 [19.64, 45.04] (77%), and reduced raw support by 5.39 pp [−10.54, −0.25]. The harm remains present with preferences (best error +8.48 [4.86, 12.03], violations +27.64 [16.28, 40.42]) and matched imitation (+13.96 [10.16, 17.80], +66.00 [47.01, 86.91]). Even before flow or adaptation, feasibility learning worsened best-of-two error by 10.59 [4.31, 16.56], while its violation change was −1.86 [−8.86, 4.75]. The negative effect is large and consistent across decoder controls in this cohort.

### Verified preferences

| Field feasibility | Best-of-4 delta vs unchanged [95% interval] | Violations vs unchanged | Best-of-4 delta vs matched imitation | Violations vs matched imitation |
|---|---:|---:|---:|---:|
| Off | +2.13 [−0.21, 4.31] | +6.70 [2.55, 10.54] | +1.01 [−1.09, 3.08] | +5.49 [2.44, 8.62] |
| On | −1.12 [−2.77, 0.76] | +2.25 [−3.76, 8.92] | −4.47 [−7.42, −1.72] | −32.87 [−45.68, −21.55] |

With feasibility off, 269/384 verified pairs had mean measured gain 1.325; best validation step was zero. With feasibility on, 297/384 pairs had gain 2.299; best validation step was 200. Preference learning improves the already-damaged feasibility-on model relative to additional imitation, not the stronger no-feasibility baseline. The interaction relative to matched imitation is −5.48 [−9.08, −2.04] best error and −38.36 [−51.59, −26.23] violations. This is a context-dependent rescue effect, not evidence for universally enabling both losses. The unchanged decoder with feasibility off has the lowest best-of-four error and fewest violations.

## Molecular rung 1: 8,192 graphs

| Field feasibility | Decoder | Mean relative L2 | Best-of-4 L2 | Raw support | RDKit valid | Mean violations | Training time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | No preference | .5301 | .4884 | 3.3% | 20.1% | 60.10 | 466 |
| Off | Preference | .5160 | .4833 | 3.1% | 21.3% | 58.97 | 1412 |
| Off | Matched imitation | .5236 | .4840 | 2.1% | 16.4% | 65.46 | 489 |
| On | No preference | .5259 | .4894 | 3.1% | 20.5% | 62.24 | 635 |
| On | Preference | .5168 | .4827 | 2.1% | 18.2% | 61.63 | 1532 |
| On | Matched imitation | .5296 | .4863 | 3.3% | 16.0% | 66.84 | 652 |

128 scaffold-held-out queries, 512 raw draws per arm, all decoded with four distinct typed graphs per query; no exact typed isomorphic matches. Doubled budgets: head 1,200, anchor 3,200, flow 2,400, adaptation 600, preferences 768 examples and 400 updates, matched imitation 400 updates. 

### Preference versus the matched extra-imitation control

| Field feasibility | Best-of-4 L2 delta [95% interval] | Violation delta [95% interval] | RDKit validity delta, pp [95% interval] |
|---|---:|---:|---:|
| Off | −.0008 [−.0055, .0039] | −6.49 [−10.45, −2.87] | +4.9 [+1.4, +8.6] |
| On | −.0036 [−.0077, .0006] | −5.20 [−8.64, −1.96] | +2.1 [−1.6, +5.9] |

Preference learning reduced violations by 9.9% and 7.8% respectively compared with extra imitation; consistent direction with rung 0. But compared with the unchanged decoder, the violation deltas are −1.13 [−4.58, 2.19] and −0.60 [−3.86, 2.55], and validity deltas are +1.2 pp [−2.9, 5.3] and −2.3 pp [−5.7, 1.2]. Best-of-four L2 improved versus unchanged by .0051 [−.0095, −.0006] and .0067 [−.0112, −.0024], around 1–1.4%. This is small relative to the predefined 5% practical margin. The paired intervals for conditioning versus matched imitation fall well inside that margin, so there is no practically meaningful added conditioning benefit at this scale. With feasibility on, raw support also declined relative to matched imitation by 1.17 pp [−2.34, −0.20].

Of 768 experimental examples, 547 (off) and 573 (on) yielded verified pairs, with mean measured gains .04349 and .04284. Validation selected best step 400 for off but zero for on. Additional experimental decoding/scoring and learning cost about 15–16 minutes per branch, versus 17–23 seconds for matched-update imitation; these controls match updates, not wall-clock compute.

### Feasibility learning

Against the unchanged decoder without field feasibility, setting feasibility on changed best-of-four L2 by +.0010 [−.0044, .0065], violations +2.14 [−2.14, 6.43], support −0.2 pp [−1.95, 1.56], and validity +0.4 pp [−3.91, 4.49]. The anchor diagnostic likewise found best-of-two L2 +.0159 [−.0057, .0394] without a raw support improvement. No consistent advantage is apparent. The interaction relative to the matched imitation control is −.0028 [−.0097, .0037] for best error and +1.29 [−3.63, 6.25] for violations.

## Conclusions and next steps

- **Interleaved field feasibility learning:** clear degradation in the tested artificial configuration, and no practically established benefit in molecules at either size. The training loss is not reliably producing graphs with fewer violations. This conclusion concerns the field learning loss only, not the independently useful feasibility estimator or decoder repair at inference.
- **Verified decoder preferences:** modest and consistent reductions in molecular violations relative to extra imitation, but limited improvement against the unchanged decoder and no material benefit to conditioning. In artificial graphs, preferences can partially rescue a poor feasibility-trained field, at much higher compute cost; they do not beat the strongest no-feasibility, unchanged decoder. Finding verified winning pairs is an insufficient criterion for learning to generalize.
- **Recommendation:** retain both experimental learning techniques as optional switches, do not enable them indiscriminately or change the current defaults solely from this exploratory study. Prefer validation-based checkpoint selection, compare against the unchanged model, and favor independent graph-level evaluation. A follow-up should investigate conditioning-preserving, node-local feasibility training, and preference learning against a matched wall-clock control. The current comparison controls optimizer updates, not decoding/scoring computation.
- **Scaling:** the 4,096 and 8,192 molecular cohorts give consistent directional evidence about violations against the extra-imitation control, but share a split and initial seed; they are not independent confirmation. Scientific uncertainty remains around structural benefits versus the unchanged model and around artificial preferences. The next pending rungs are 16,384 molecular graphs and 4,096 pristine + 12,288 degraded artificial graphs. Neither could be completed in the remaining minutes of the two-hour window; independent-seed confirmation remains needed. Do not infer a scaling-law exponent from the two molecular sizes because data, budgets, and evaluation cohort change together.

All three runs finished with exit code zero (first molecular run 35.4 min, artificial 98.8 min, doubled molecular 64.7 min, concurrent). The extra molecular seed begun after the initial rung was intentionally stopped at preparation in order to prioritize doubling. No partial seed is included. All primary graph metrics were finite; artificial node-alignment diagnostics have missing values for some mismatched-size cases and are not used for these comparisons. The logs contain numerical matmul warnings, so finite primary metric coverage was explicitly audited.

## Reproduction and complete aggregate data

Use the `experimental_learning_factorial` and `experimental_learning_summary` modules under `notebooks/src/nodefield_notebooks`, with a distinct output location per rung. The [scaling protocol](experimental_learning_scaling_protocol.md) specifies larger runtimes, held-out cohorts, and practical decision margins. These aggregate files contain the completed arms and every paired query-level contrast, including mean error, anchor effects, diversity, raw support, exact grammar/typed matches, quality error, and timing:

- [All completed arms](experimental_learning_factorial_arms.csv)
- [All paired bootstrap contrasts](experimental_learning_factorial_contrasts.csv)

## Four-hour follow-up (14:50–18:50 UTC, 28 December)

This extension, requested after the initial conclusions, continues doubling.
It does not alter the first-window observations above. At 17:30 the full
16K molecular rung and field-width pilot were complete; the artificial
rung and decoder-width pilot were still running.

### Molecular rung 2: 16,384 graphs

| Field feasibility | Decoder | Mean relative L2 | Best-of-4 L2 | Raw support | RDKit valid | Mean violations | Training time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | No preference | .5261 | .4876 | 4.0% | 21.4% | 54.76 | 819 |
| Off | Preference | .5175 | .4779 | 3.5% | 24.2% | 51.95 | 2738 |
| Off | Matched imitation | .5216 | .4830 | 2.6% | 19.2% | 53.86 | 864 |
| On | No preference | .5287 | .4907 | 2.9% | 24.8% | 52.44 | 1187 |
| On | Preference | .5230 | .4863 | 2.3% | 25.3% | 52.51 | 3882 |
| On | Matched imitation | .5277 | .4886 | 3.5% | 22.9% | 55.68 | 1245 |

256 held-out queries × four draws, all decoded; four distinct typed graphs
per query and no exact typed recovery. Representation 4,096, head 2,400,
anchor 6,400, flow 4,800, adaptation 1,200; preferences collected from 1,536
examples, 800 fixed updates for both preference and matched imitation.
Preference branch f=0 collected 1,149 verified pairs (mean gain .04290);
f=1 collected 1,183 (mean gain .04708). Both chose a validation-best step
of 400 but fixed-update comparison evaluated step 800. Total concurrent
elapsed 139.4 minutes.

Preference versus the unchanged decoder: f=0 best error −.0097
[−.0132,−.0062], violations −2.81 [−5.20,−.35], RDKit +2.83 pp
[+.10,+5.66]. For f=1 best error −.0044 [−.0074,−.0015],
violations +.06 [−2.56,2.63] and RDKit +.49 pp [−2.15,3.22].
The best-error gains are still below the 5% practical margin.
Relative to matched imitation, best error −.0051 [−.0084,−.0017]
and −.0022 [−.0055,.0011]; violations −1.91 [−4.35,.59] and
−3.17 [−5.62,−.84]; RDKit +4.98 pp [2.15,7.81] and
+2.44 pp [−.10,5.27]. The consistent structural gains compared with
extra imitation do not translate to a comparably strong gain relative
to unchanged, and come with higher experimental cost.

Interleaved feasibility vs off for unchanged decoder: best error
+.0031 [−.0004,.0066], violations −2.31 [−4.88,.32], raw support
−1.07 pp [−2.64,.39], RDKit +3.42 pp [.10,6.74].
Mixed evidence, no material conditioning or support improvement.

### Isolated field-capacity pilot

Use the original 4,096-molecule cohort, 64 held-out queries, original
width-96 decoder initialization, identical update budgets, and f=0
only. Widen anchor and flow field from 96 to 192 while keeping the
decoder width 96. This is separate from the doubling ladder.

| Field width | Decoder branch | Best-of-4 L2 | Raw support | RDKit valid | Violations | Training (s) |
|---|---|---:|---:|---:|---:|---:|
| 96 | Unchanged | .4896 | .78% | 24.22% | 63.85 | 261 |
| 192 | Unchanged | .4897 | 1.17% | 25.00% | 67.39 | 1025 |
| 96 | Preference | .4898 | 1.17% | 26.17% | 62.43 | 724 |
| 192 | Preference | .4869 | .39% | 25.39% | 67.00 | 1667 |
| 96 | Matched imitation | .4878 | 1.17% | 19.14% | 68.65 | 275 |
| 192 | Matched imitation | .4909 | 0% | 19.14% | 70.38 | 1039 |

Against the original unchanged decoder, widening changes best error
+.00010 [−.00676,.00666], violations +3.54 [−3.71,10.93],
and RDKit +.78 pp [−6.64,7.81]. With preference the paired best
error delta −.00291 [−.01024,.00395]; no practical gain. It costs
approximately four times as much to train the unchanged variant,
although wall-clock timings reflect concurrent loads. Field width alone
is not demonstrated to address the bottleneck.

### Artificial rung 1: 4,096 pristine + 12,288 degraded graphs

| Field feasibility | Decoder | Mean grammar error | Best-of-4 error | Raw support | Exact grammar | Mean violations | Training (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | No preference | 38.72 | 29.80 | 18.75% | .98% | 43.14 | 505 |
| Off | Preference | 38.17 | 28.22 | 20.96% | .98% | 42.93 | 3035 |
| Off | Matched imitation | 39.69 | 29.95 | 18.14% | .98% | 45.20 | 532 |
| On | No preference | 45.23 | 33.35 | 13.48% | 1.10% | 57.14 | 1667 |
| On | Preference | 45.12 | 33.67 | 15.93% | 1.84% | 56.03 | 4649 |
| On | Matched imitation | 46.73 | 35.52 | 14.71% | 1.10% | 61.23 | 1698 |

This doubled rung uses 204 held-out instances of 102 unseen conditioning
parameter combinations; paired bootstraps group the repeated conditions.
Four raw draws per instance, all decoded, diversity 3.84–3.97 distinct
typed graphs per query, no exact typed isomorphic matches. The doubled
representation/head/anchor/flow/adaptation budgets are 2048/1200/3200/2400/600,
respectively; preferences use 768 experimental examples and 400 updates.
Field learning off/on yields 452 and 498 verified pairs (mean measured gains
1.2474 and 1.4269); both validation-best checkpoints remain at step zero,
although the fixed-update comparison evaluates step 400. Total elapsed
205.65 minutes, including feature preparation and evaluation under concurrent load.

With feasibility learning **off**, verified preferences now reduce
best-of-four structural error by 1.58 [−3.09,−.14] relative to unchanged
(5.31%), and by 1.73 [−3.28,−.27] relative to matched imitation
(5.76%). Raw support changes +2.21 pp [−.74,+5.15] and +2.82 pp
[−.37,+6.00], respectively. Violations change −.21 [−3.01,+2.59]
relative to unchanged, and −2.27 [−5.95,+1.08] relative to matched
imitation. This is the first doubled artificial cohort showing a positive
conditioning result rather than simply rescuing the weaker field arm;
the point estimate meets the 5% margin but the interval includes smaller
gains. It is not a replicated finding, and the preference stage costs
roughly 42 minutes more than extra imitation.

With feasibility learning **on**, preference vs unchanged gives +.31
[−1.40,+2.05] best error, +2.45 pp [.37,4.66] support and −1.11
[−3.76,+1.58] violations. Against extra imitation it gives −1.85
[−3.45,−.23] best error and −5.20 [−8.22,−2.33] violations.
However, enabling field feasibility learning itself remains harmful:
for unchanged decoder best error rises 3.55 [.46,6.58] (11.9%),
violations 14.00 [8.01,20.05] (32.5%), support falls 5.27 pp
[−10.17,−.49]. The damage is smaller than at the first rung but persists
at equal scale and across decoder controls. The best condition error
is still obtained with field feasibility learning off and preferences on.

### Isolated decoder-capacity pilot

Keep field width 96 and increase the decoder width from 96 to 192.
Reuse the original 4,096 molecular graphs, matched field initialization,
64 held-out queries, f=0, and identical optimizer update counts.

| Decoder width | Decoder branch | Best-of-4 L2 | Raw support | RDKit valid | Violations | Training (s) |
|---|---|---:|---:|---:|---:|---:|
| 96 | Unchanged | .4896 | .78% | 24.22% | 63.85 | 261 |
| 192 | Unchanged | .4924 | .78% | 19.53% | 66.07 | 681 |
| 96 | Preference | .4898 | 1.17% | 26.17% | 62.43 | 724 |
| 192 | Preference | .4890 | 1.56% | 20.31% | 65.25 | 1410 |
| 96 | Matched imitation | .4878 | 1.17% | 19.14% | 68.65 | 275 |
| 192 | Matched imitation | .4895 | .78% | 10.16% | 81.25 | 709 |

Widening the decoder changes the unchanged best-of-four error by +.00281
[−.00362,.00965], violations +2.22 [−5.03,9.31], and RDKit validity
−4.69 pp [−10.94,1.56]. Wider matched imitation is materially worse
in violations (+12.59 [5.19,20.37]) and validity (−8.98 pp
[−14.84,−3.52]). Wider preference has no meaningful conditioning
gain versus the original width: −.00082 [−.00813,.00626]. Within
width 192, preference improves the degraded extra-imitation baseline
(−15.99 [−21.25,−10.90] violations and +10.16 pp [5.47,14.84]
validity); against unchanged, −.82 [−5.91,3.90] violations and +.78 pp
[−4.69,5.86] validity. Of 384 experimental examples 289 yielded verified
pairs, mean gain .04233; best validation step 200. All final arms
decoded 256 graphs, four distinct typed graphs per query and no exact
typed recovery. Total wall-clock 33.08 minutes. The wider decoder alone,
like the wider field alone, does not solve the fidelity problem.

### Independent training-seed confirmation: 4,096 molecules

Seed 28711 uses the original data partition and held-out query/draw seeds,
but a separately initialized and trained model. This tests repeatability
across training seeds, not an independent scaffold cohort.

| Field feasibility | Decoder | Mean relative L2 | Best-of-4 | Raw support | RDKit valid | Violations | Training (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | Unchanged | .5316 | .4938 | 2.73% | 26.56% | 66.54 | 244 |
| Off | Preference | .5240 | .4863 | 1.56% | 27.34% | 67.45 | 694 |
| Off | Matched imitation | .5246 | .4866 | 1.56% | 16.41% | 78.69 | 253 |
| On | Unchanged | .5281 | .4929 | 1.17% | 26.56% | 66.70 | 256 |
| On | Preference | .5243 | .4866 | 1.95% | 23.83% | 69.38 | 623 |
| On | Matched imitation | .5224 | .4862 | 1.17% | 14.45% | 75.03 | 265 |

All 256 raw draws per final arm decoded, with four distinct typed graphs
per query and no exact typed recovery. Verified pairs 285/384 and 291/384
with mean gain .04781 and .04361; both selected validation-best step zero.
The run completed in 30.64 minutes. The result repeats the advantage
over matched imitation: f=0 −11.24 [−15.63,−6.66] violations and
+10.94 pp [5.86,16.02] validity; f=1 −5.65 [−10.20,−.88] violations
and +9.38 pp [3.91,14.84] validity. Best errors differ by only −.0003
[−.0057,.0050] and +.0005 [−.0054,.0063].

Relative to unchanged, preference improves best error by −.0076
[−.0135,−.0019] and −.0063 [−.0115,−.0011], about 1–1.5%, but
violations change +.92 [−3.13,5.02] and +2.68 [−1.66,7.01]. RDKit
validity changes +.78 pp [−4.30,6.25] and −2.73 pp [−9.38,3.52].
Again the larger structural gain is relative to extra imitation, not
unchanged. The unchanged decoder with feasibility learning on/off changes
best error −.0010 [−.0066,.0047], violations +.16 [−6.56,6.81],
raw support −1.56 pp [−3.12,−.39], validity 0 pp [−7.03,7.42].

## Final conclusions after the four-hour extension

All planned extension runs completed successfully: the 16,384-molecule
rung, the 4,096+12,288 artificial rung, two isolated capacity pilots,
and the independent 4,096-molecule training seed. Across the original
and extension windows there are 48 factorial arm evaluations and eight
capacity pilot evaluations (including anchor controls); all primary
per-draw metrics are finite. Aggregate tables preserve a separate rung
and seed identifier; the capacity comparisons are kept apart.

1. **Verified preferences are useful but not a universal improvement.**
   Relative to matched extra imitation, the molecular structural advantage
   recurs across all three scales and the new seed. Relative to the
   unchanged adapted decoder it is far weaker: the best molecular
   conditioning gain is roughly 2% at 16K (and validity +2.83 pp).
   None meets the predefined 5% best-error or 5 pp validity margins
   against unchanged. At the doubled artificial size the 5.3% best
   error improvement relative to unchanged is the first promising
   result, but the interval spans smaller gains and there is no new
   independent artificial seed. The stage is expensive, and the
   validation-best model frequently occurs before preference updates.
2. **Interleaved field feasibility learning is not justified by the
   current objective.** The artificial case worsens across both dataset
   sizes, with the doubled unchanged comparison still 12% worse best
   error and 32% more violations. Molecular results remain mixed and
   below practical margins; neither the larger cohort nor new seed
   resolves this. Keep the feasibility estimator and its decoder repair
   distinct from this problematic field-training loss.
3. **Increasing width is not the solution at the tested size.** Doubling
   either field width or decoder width (without widening the other)
   does not improve held-out conditioning meaningfully at 4K. These
   are exploratory fixed-update capacity pilots, not a claim that
   capacity can never help. The widened models consume more training
   compute and may need a different optimization schedule.
4. **A more useful next experiment is to improve the learning signal,
   not blindly double again.** Compare the selected checkpoint against
   the unchanged decoder, weight preferences jointly by observed
   conditioning and feasibility, compare local rather than global
   feasibility credit assignment, and use a wall-clock-matched control.
   A 32K molecular and 8K-pristine artificial rung were not launched:
   extrapolating from the completed 16K and 4K-pristine runtimes shows
   neither could finish by 18:50. There is no defensible scaling-law
   exponent from these non-independent size/budget changes.

No default switches were changed by this experiment. The data support
keeping feasibility learning and decoder preferences separately selectable
for ablation, rather than equating their use with a guaranteed gain.

- [Factorial arm metrics, including seed 28711](experimental_learning_factorial_arms.csv)
- [All factorial paired contrasts](experimental_learning_factorial_contrasts.csv)
- [Isolated capacity metrics](experimental_learning_capacity_arms.csv)
- [Isolated capacity paired contrasts](experimental_learning_capacity_contrasts.csv)
