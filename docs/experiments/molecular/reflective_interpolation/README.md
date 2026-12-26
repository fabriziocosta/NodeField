# Reflection on interpolated molecular conditions

## Why this test is useful

For a real training molecule the measured descriptor already has a known,
exact reference graph. A corrected synthetic graph is usually a less exact
target than that original example. The extra learning loop may instead prove
more useful for a requested condition that has **no known exact realization**.
This study deliberately creates such requests by interpolating raw NSPPK
vectors of nearby molecules with equal node and edge counts. A fractional
descriptor is a design target, not a claim that any graph has exactly that
descriptor.

## Protocol

- Starting checkpoint: molecular-memory run `20261225T013706-48e207`,
  SHA-256 `5d4ab7eee75c04f2e80ed77937364f563f657b45fd006d573288ab7a2d3bdd54`;
  13,722 training molecules, 10–18 heavy atoms, exact projected sum mode.
- A deterministic sample of 1,536 training molecules supplies real replay
  and 384 distinct training-side endpoint pairs. Endpoint pairs have equal
  exact counts, cosine between .55 and .97, and interpolation weight
  selected from .25, .50, .75. No validation/test endpoint is used to collect
  teachers or update weights.
- 48 validation and 72 test pairs come from separate original scaffold
  partitions. They are not exact reconstruction targets.
- Primary comparison: frozen baseline, ordinary real-only 200-update
  continuation, and two on-policy rounds × 100 updates with 50% real replay,
  two initial draws, up to 12 additional local graph scores per training
  query, and 2.5% minimum relative score gain. All have the same fitted
  representation, planner, decoder and Boolean feasibility estimator. Both
  continued arms use the same learning rate (1e-4), batch size (32), and
  update count. Validation is recorded, not used to restore weights in this
  fixed-schedule experiment.
- Supplemental validation grid: a single stronger teacher cache from the
  starting checkpoint, three initial draws and 24 local graph scores per
  training query, then matched 160-update real-only, mixed replay, stronger
  verification threshold, paired preference and decoder-aligned variants.
  Choose one reflective and one real-only arm by highest **validation**
  four-draw all-request cosine (tie: first hard-valid cosine), before
  evaluating test requests with two fixed seeds.
- Evaluate actual generated graphs at one and four matched draws. Distinguish
  hard chemical validity from acceptance by the learned Boolean feasibility
  gate. A failed request receives zero cosine in all-request metrics; report
  valid-only relative L2 and cosine separately. Pair bootstrap resamples
  distinct conditions and aggregates repeated seeds within condition.

Training costs are one-time costs; the continued proposer has the same
inference architecture. Teacher-search gains alone do not prove
generalization. The experiment concerns **descriptor fidelity and acceptance**
of the fractional conditions, not synthesizability or recovery of a hidden
molecule.

## Reproduce

Run from the repository root in py312. Set `CHECKPOINT` to the trusted pinned
model and `OUT` to a local artifact directory (weights and caches are not
committed). Use the same arguments and seed (610, default) in each command.

```bash
python -m nodefield.experiments.molecular.reflective_arc_study "$CHECKPOINT" "$OUT" --prepare-only --teacher-queries 384 --test-queries 72
python -m nodefield.experiments.molecular.reflective_arc_study "$CHECKPOINT" "$OUT" --reuse-inputs --variant real
python -m nodefield.experiments.molecular.reflective_arc_study "$CHECKPOINT" "$OUT" --reuse-inputs --variant reflect
python -m nodefield.experiments.molecular.reflective_arc_study "$CHECKPOINT" "$OUT" --reuse-inputs --variant teacher-cache --teacher-draws 3 --search-budget 24
python -m nodefield.experiments.molecular.reflective_arc_study "$CHECKPOINT" "$OUT" --reuse-inputs --variant grid --steps 160 --teacher-draws 3 --search-budget 24 --grid-workers 3 --threads 6
```

The primary and supplemental tables and rendered examples are shown in
[Notebook 07](../../../../notebooks/archive/07_experimental_learning.ipynb).

## Fixed two-round result

The inner teacher really did improve its measured discrepancy on the
training-side fractional requests, but this did not translate into a
better student after two rounds.

| Round | Decoded / 384 | Accepted teachers | Mean relative squared descriptor error before → after | Real validation loss before → after |
|---|---:|---:|---:|---:|
| 1 | 383 | 221 | .2842 → .2520 | .4754 → .4845 |
| 2 | 382 | 228 | .2916 → .2595 | .4845 → .4852 |

In total, 449/765 decoded first realizations yielded a verified lesson,
7,071 teacher graph evaluations and 64,922 raw attempts. Teacher collection
cost about 510 seconds on this Mac in the concurrent study. Both continued
models completed 200 optimizer steps.

Independent 72-query held-out test, one seed, learned Boolean gate enabled:

| Model | Draws | Accepted | All-request cosine ↑ | Accepted-only cosine ↑ | Accepted-only relative L2 ↓ |
|---|---:|---:|---:|---:|---:|
| Unchanged | 1 | 30/72 | .3594 | .8627 | .5348 |
| Real-only | 1 | 27/72 | .3262 | .8699 | .5229 |
| Reflective | 1 | 29/72 | .3489 | .8663 | .5371 |
| Unchanged | 4 | 50/72 | .6039 | .8697 | .5239 |
| Real-only | 4 | 47/72 | .5704 | .8738 | .5166 |
| Reflective | 4 | 40/72 | .4844 | .8718 | .5265 |

Four-draw reflective minus unchanged all-request cosine was −.1196
(query bootstrap 95% interval −.2053 to −.0366); versus matched real-only,
−.0860 (−.1752 to +.0010). Conditional fidelity among accepted graphs
did not markedly change; coverage fell. This fixed 50%-pseudo, two-round
continuation should **not** replace the baseline. The stronger one-round
validation grid below tests whether more selective/lighter training
ameliorates the problem.

## Stronger teacher and validation-selected single round

The stronger training-only cache accepted 278/384 starts, mean squared
relative discrepancy .2870 → .2397, using 7,406 actual graph evaluations
and 59,446 raw attempts (464s). Ten matched 160-step student/control
variants were compared **only on validation**. The highest four-draw
all-request validation cosine in the reflective arms was the mixed
75%-real/25%-teacher variant (.43745), versus .43731 for the unchanged
baseline and .36579 for the selected continued-real control. Neither
preference nor decoder alignment exceeded that validation result.

On the independent 72 fractional requests × two fixed seeds, four-draw
quality is:

| Model | Gated accepted / 144 | Gated all-request cosine ↑ | Hard-valid-only returned / 144 | Ungated all-request cosine ↑ | Ungated relative L2 ↓ |
|---|---:|---:|---:|---:|---:|
| Unchanged | 101 | .6096 | 144 | .8701 | .5151 |
| Real-only, selected | 101 | .6096 | 144 | .8743 | .5099 |
| Reflective, selected | 96 | .5799 | 144 | .8732 | .5100 |

The reflective ungated four-draw cosine improved slightly over unchanged
(+.00307, 95% paired-query interval +.00002 to +.00613), but not over
matched real-only (−.00107, −.00418 to +.00201). With the learned
feasibility gate, coverage/fidelity did not improve: all-request cosine
−.02969 vs unchanged (−.11429 to +.05372), and −.02967 vs real-only
(−.11865 to +.05946). Initial one-draw gated returns were 64, 56 and 54
out of 144 respectively. Thus the selected lighter recipe reduces the
damage seen in the two-round run, but does not establish a self-learning
benefit beyond ordinary continuation.

A prespecified optional 50:50 portfolio of two original plus two reflected
draws uses the **same four-decode budget**. Its gated all-request cosine
difference is +.00098 versus the original four draws (95% interval
−.05382 to +.05731), and +.000999 versus real-only (−.08559 to +.08528).
Ungated cosine improves slightly over the unchanged model (+.00348,
+.00159 to +.00549), but not the real-only control (−.00066,
−.00337 to +.00207). This is a portfolio diversity diagnostic, not a
student-only advantage. Reproduce with
`--reuse-inputs --variant portfolio` after validation selection.

The raw per-query results for all three primary arms, both training
histories, the stronger teacher cache summary, all grid validation
evaluations and selection, the matched test and portfolio are retained as
compressed JSON in this folder. The notebook renders the first
prespecified test examples and aggregate comparisons. The consistent
lesson is to treat learning from corrections as optional until independent
actual-graph generalization is demonstrated.
