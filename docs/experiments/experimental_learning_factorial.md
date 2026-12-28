# Experimental learning: larger matched factorial study

Status at 12:39 UTC, 28 December 2026: the first molecular rung is complete; the doubled molecular rung and first artificial rung have completed their feasibility-off baseline, and the artificial feasibility-off decoder comparisons have also finished. This is an interim scientific record, not a final conclusion. See the [sequential scaling protocol](experimental_learning_scaling_protocol.md).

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

**Interim decision:** the additional conditioning benefit is not established, and there is mixed evidence on structural validity and support. The next molecular rung starts with 8,192 training graphs, 128 test queries, 3,200 anchor updates, 2,400 flow updates, 600 adaptation updates and 400 preference updates on 768 examples. The original first-rung seed has been preserved; its automatically initiated second seed was interrupted at preparation to prioritize doubling.

## Artificial rung 0: 2,048 pristine + 6,144 degraded graphs (partial)

| Field feasibility | Decoder | Mean grammar error | Best-of-4 error | Raw support | Exact grammar | Mean violations | Training time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | No preference | 45.05 | 33.58 | 17.6% | 2.0% | 41.69 | 270 |
| Off | Preference | 47.07 | 35.71 | 16.2% | 1.7% | 48.39 | 1609 |
| Off | Matched imitation | 46.32 | 34.70 | 16.7% | 1.5% | 42.89 | 287 |

On 102 unseen condition queries, preference training without field feasibility learning increased violations relative to the unchanged decoder by 6.70 [2.55, 10.54] and to matched imitation by 5.49 [2.44, 8.62]. Its best-of-four grammar error increased by 2.13 [-0.21, 4.31] and 1.01 [-1.09, 3.08], respectively. The training found 269/384 verified pairs with mean gain 1.325, but validation selected step zero. Thus verified improvement at collection time did not transfer reliably to raw held-out graphs. The anchor diagnostic (32 queries, two draws) found that field feasibility learning increased best-of-two error by 10.59 [4.31, 16.56], with violations changing by -1.86 [-8.86, 4.75]. The complete feasibility-on decoder arms are still pending, so these are not full factorial conclusions.

## Molecular rung 1: 8,192 graphs (partial)

The feasibility-off adapted decoder has completed evaluation on 128 scaffold-held-out queries: mean relative L2 .5301, best-of-four .4884, support 3.3%, RDKit validity 20.1%, mean violations 60.10. The other decoder arms and feasibility-on branches are still being trained. This partial row alone cannot establish the effect of either experimental learning component or a scaling trend.

## Reproduction

Use the `experimental_learning_factorial` and `experimental_learning_summary` modules under `notebooks/src/nodefield_notebooks`, with a distinct output location per rung. The [scaling protocol](experimental_learning_scaling_protocol.md) specifies larger runtimes, held-out cohorts, and practical decision margins. The result tables above are from completed arms only.
