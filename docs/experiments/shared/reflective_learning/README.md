# Learning from verified reflection

[Notebook 07](../../../../notebooks/archive/07_experimental_learning.ipynb) | [Architecture and white paper](../../../04_experimental_learning.md)

The experiment distinguishes **search improvement** from **learned improvement**. An offline teacher proposes and corrects a graph for a training-side condition, checks the realized graph, and uses only strictly improved verified graphs as additional node-set training targets. The student sees the original condition throughout; the fitted representation, condition readout, graph head, solver, and request planner remain fixed. Real replay remains in every mixed optimizer update.

The principal controls are the original checkpoint and a continued-supervision model with the same optimizer update and total batch budgets. A first-draw synthetic control uses the same accepted query cohort when both its original and improved graphs are feasible, but trains on the unrefined graph. This comparison tests whether any benefit comes from better teacher labels or merely synthetic regularization and extra training.

## Fixed data and training

| Domain | Original fitted checkpoint | Real replay | Teacher requests | Validation | Test |
|---|---|---:|---:|---:|---:|
| Artificial | `artificial/20261224T234143-2e6314` | 3,072 | 384 | 32 distinct classes | all 51 held-out classes |
| Molecular | `molecular-memory/20261225T013706-48e207` | 3,072 | 512 | 32 scaffold-validation molecules | all 100 scaffold-held-out molecules |

- The artificial checkpoint was fitted on 10,000 labelled graphs across 154 training classes; 51 validation classes and 51 test classes are disjoint. Replay draws fresh labelled instances only from its original training classes, and teacher condition requests are balanced across those classes.
- The molecular checkpoint was fitted on 13,722 ZINC molecules with 10–18 heavy atoms. Teacher and replay are sampled from its exact original training partition; scaffold-based validation and held-out partitions remain separate. The canonical molecular graph identity check ignores stereochemistry, consistent with the fitted representation.
- Both original checkpoint hashes are recorded in the detailed study reports. No feature transform, inventory estimator, feasibility model or graph head is refit. [Actual saved checkpoint verification](frozen_weights.json) confirms bitwise equality of the graph head, head transform and condition readout for every tested continuation; both second-round restored backbones are exactly equal to their first-round starting student.
- The base student receives 75% real examples and 25% verified generated examples per 64-graph update; control receives 100% real. Both run 200 optimizer updates starting from identical fitted weights, learning rate `1e-4`, with restoration based on the same separate real validation objective (including the starting checkpoint).
- The original teacher uses three draws for artificial requests or four for molecular requests, then at most 12 scored generic local edits with fixed node/edge counts. All teacher selection uses the existing graph scorer. The initial hard-valid molecule can supply a discrepancy even if the learned Boolean feasibility filter rejects it; an accepted target must pass that filter and improve the discrepancy.
- No artificial grammar error guides the generic teacher's search or acceptance. A separately labelled optional independent-verifier arm restricts the *same* teacher cache to those training graphs for which the exact grammar checker also confirms improvement. This evaluates the value of external verification, not domain-free guidance.

## Validation-only alternatives

The same verified generated graph cache is used to avoid confounding a student ablation with a new search. Cached pairs are checked again under the fixed scorer and filters; the acceptance set can only become smaller. The starting model, training sample, real replay, update budget and validation draw seeds are fixed.

| Student | Difference from base reflection |
|---|---|
| `reflective_light` | 90% real replay, half learning rate |
| `reflective_quality` | Teacher relative gain >15%, final teacher discrepancy at or below the median of previously accepted pairs; 80% real replay, half learning rate |
| `reflective_preference` | Paired hinge preference on jointly matched latent node sets, weight .25/margin .05, half learning rate |
| `reflective_last` | No validation restoration |
| `reflective_aligned` | Eight latent decoder-alignment steps on the verified teacher graph, .02 step rate, .5 anchor, .1 bounded RMS displacement, half learning rate |
| `reflective_matched` | Retain only accepted graph pairs with both initial and refined graphs feasible, when this is a smaller cohort |
| `initial_only` | On that same both-feasible cohort, train on each unrefined first graph rather than the improved graph |
| `grammar_verified` (artificial only) | Exact grammar improvement required as a second *training-side* verification gate; half learning rate |

One generic reflective student is selected per domain using the **actual graph** on the fixed independent validation panel (four draws, seed 7431). Selection maximizes all-request molecular cosine or minimizes exact artificial grammar error after candidate selection. The non-reflective controls are not eligible as the reflective candidate, but the best model including controls is also reported. The grammar-verifier arms are separate from generic selection. No held-out result is used to choose the student, stopping parameters or teacher.

### Stronger observer ablation

A fresh 384-request artificial teacher pair uses the same original checkpoint, the same seeded three generator draws, a budget of 24 scored local moves, generic node relabeling with fixed N/E, and the same 200-step student schedule. In one arm (`reflective_relabel`) the fitted learned readout alone guides candidate selection; in the other (`grammar_objective`) the independently evaluated exact grammar error is the explicit search and acceptance objective. Thus this pair isolates the observer used for the stronger teacher. A high-budget oracle-assisted `grammar_objective_high` arm uses 96 scored moves on one balanced training request per original class (154 instead of 384 total requests); teacher cost and coverage are different, so it is an exploratory stronger-teacher upper bound, not a matched search-cost comparison. The teacher-only [budget sweep](../reflective_teacher_sweep/) on 48 shared training classes provides a separate per-condition measurement of the effect of score and search budget.

### Alternative molecular correction targets and support objective

The residual-transfer ablation retains the starting proposal's latent coordinates and adds a scaled difference between independently permutation-matched embeddings of the corrected and initial actual graphs. The two scales (`beta = 0.5 or 1`) use the *identical* verified teacher pairs, replay mix, updates and validation procedure as `reflective_quality`; only the target construction changes. Exact molecular additive projection is retained. This is an experiment-only function, not a change to the default public reflection API. See the [matched residual-validation report](../reflection_residual_transfer/).

The support-priority teacher (`reflective_support`) samples the first 384 original training queries in the same seeded cohort, three generator draws and 12 local scores, 90% real replay, learning rate `5e-5`, 200 optimizer updates. It evaluates a finite lexicographically ordered discrepancy `d/(1+d) + int(unsupported)`, where `d` is the ordinary nonnegative raw descriptor discrepancy. All support-accepted candidates outrank unsupported candidates, and within each group the exact descriptor ordering is unchanged. The Boolean feasibility gate is never relaxed. This allows a support-accepted repair to teach the generator even if the original unsupported graph was closer in raw NSPPK. Raw descriptor fidelity and support coverage are measured separately, and no held-out reference graph enters the objective.

### Fresh second molecular round

The first validation-selected reflective student generates fresh teacher candidates from the same training-only conditions with a new seed and updated weights. Its second-round corrections are independently checked again, rather than reusing the original teacher cache. The matched real-only continuation starts from the first real-only student and gets the same second 200-update budget. First- and second-round models are retained and compared at the same untouched held-out generation budget.

## Held-out and accounting

Each tested model sees precisely the same condition rows with eight draws at each of two prespecified seeds, 7467 and 7468. The first decoded graph is measured before optional support filtering, and the final graph is selected using the fitted condition score from the feasible portfolio. Molecular hard-chemical validity and learned Boolean acceptance are reported separately. A molecular ungated diagnostic uses exactly the same draws and never substitutes for the gated returned graph. Artificial grammar error is independent of the generic learned reverse map.

Failed decodes remain in all-request denominators (zero molecular cosine; explicit artificial grammar penalty); valid-only relative L2 is shown together with coverage. Paired confidence intervals use resampling by held-out **condition**, not by the dependent draw seeds. Exact molecular reconstruction is non-stereochemical canonical identity, not descriptor equality.

The compressed reports preserve actual graph records, query identities, selected checkpoints, settings, training steps, teacher acceptance and cost, validation metrics, and held-out per-query observations. Search improvement on its own is not evidence of learning.

## Measured results

### The teacher can be substantially better than its starting proposal

| Artificial teacher (all paired requests) | Paired / accepted | Learned feedback before → after | Independent exact grammar error before → after | Improved / worse grammar |
|---|---:|---:|---:|---:|
| Learned, fixed inventory, 12 scores | 384 / 378 | 1.224 → 0.667 | 61.844 → 61.388 | 161 / 166 |
| Learned, generic relabel, 24 scores | 384 / 383 | 1.224 → 0.455 | 61.844 → 67.760 | 124 / 247 |
| Exact grammar objective, same relabel moves, 24 scores | 384 / 361 | 1.224 → 1.042 | 61.844 → 47.870 | 361 / 0 |
| Exact grammar objective, relabel, 96 scores (154-class subset) | 154 / 153 | 1.303 → 0.969 | 62.870 → 41.597 | 153 / 0 |

The stronger learned search reduces its own discrepancy by 63% but **increases** independent grammar error by 9.6%. The matched exact-objective teacher reduces independent error by 22.6%; the larger-budget upper bound by 33.8%, but none of these teachers achieves exact structural membership. This isolates a lossy observer's optimization problem. The independent [48 training-class teacher sweep](../reflective_teacher_sweep/) corroborates it: learned relabel96 reduces predicted error 1.420→0.244 while true grammar error worsens 62.56→73.50. In contrast, independently evaluated exact relabel96 reaches 41.58 on those same 48 requests.

The molecular base teacher has a different situation: exact raw NSPPK is available. On 322 accepted pairs (509 first decodes / 512 training requests) actual relative L2 drops from 0.5702 to 0.5121 and cosine rises from 0.8448 to 0.8646. The optional support-first teacher verifies 280 of 383 paired first decodes (384 requests), increases support-accepted actual graphs from 104 to 285 across all pairs, and reduces mean actual L2 from 0.5671 to 0.5352. Its accepted graphs include 37 whose actual L2 worsens, as the explicit lexicographic objective prioritizes feasibility; 5 accepted graphs exactly recover the training-side molecular identity.

The teacher benefit is not the student effect. In artificial validation, the selected generic mixed model (56.594 final grammar error) was numerically behind continued real-only supervision (56.094), although above the original checkpoint (60.188). The independent grammar-objective teachers themselves gave much stronger edits, but their students' validation errors were 59.719 (24 scores) and 58.594 (96 scores).

In molecular validation, a half-strength residual transfer (17/32 support-accepted, all-request cosine 0.4558) was chosen over the directly distilled high-quality student (16/32, 0.4270), support-first student (15/32, 0.3994), original model (14/32, 0.3722) and continued real-only model (13/32, 0.3481). The half-residual and high-quality direct student used exactly the same 84 verified targets, real replay, 200 updates, and restored step150. Their ungated final cosine values were 0.8576 and 0.8601, respectively: the validation preference arose from coverage, not universally better descriptor fidelity. A full residual shift did not help (14/32, 0.3712).

### Artificial held-out structural test (final)

Every arm gets 102 requests (51 previously unseen parameter classes, two draw seeds), eight proposals per request: 6,528 actual decoded proposals in total. All outputs decoded and were connected, and **none** is an exact class match for this wide-model checkpoint. Smaller errors are better.

| Model | First-draw grammar error | Selected 8-draw grammar error |
|---|---:|---:|
| Original | 60.520 | 56.833 |
| Real-only continuation | 60.088 | 58.598 |
| **Validation-selected generic reflection** | 60.853 | 59.127 |
| Unrefined synthetic control (matched accepted pairs) | 61.245 | 59.647 |
| Independent grammar gate, no grammar-guided search | 61.108 | 59.402 |
| Learned observer, relabel24 | 59.618 | 60.255 |
| Exact observer objective, same relabel24 | 59.578 | 60.294 |
| Exact observer objective, relabel96 subset | 60.637 | 58.373 |

The paired change in final error for the selected generic reflective student relative to the original model was +2.294 (95% query-bootstrap interval −1.226 to +5.941), and relative to matched real-only +0.529 (−3.442 to +4.559). The larger-budget exact-observer student's final improvement over its 24-budget counterpart was −1.922 (−5.284 to +1.392). Even though the stronger teachers made much better actual edits, **no reflection variant is established as improving held-out structural generation** on this fitted artificial checkpoint. This is a failure of the transfer mechanism or representation, not simply a lack of edit budget.

### Molecular scaffold-held-out test (final)

Each tested model receives 200 requests (100 scaffold-held-out molecules, two fixed seeds) and eight generated proposals per request. Across the seven prespecified model comparisons, 11,200 proposals were attempted, 11,107 hard-valid molecules decoded, and 3,242 proposals passed the original learned Boolean feasibility gate. The same hard-valid portfolios supply the ungated diagnostic. All returned molecules were novel relative to the original training set; none is an exact non-stereochemical match to its held-out reference.

| Model | First hard-valid | First accepted | Initial all-request cosine | Final accepted | Final all-request cosine | Final valid-only L2 | Ungated final cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 198/200 | 56/200 | .82791 | 133/200 | .56775 | .54052 | .85067 |
| Real-only continuation | 198/200 | 64/200 | .83041 | 133/200 | .56725 | .54221 | .85367 |
| **Validation-selected half residual** | 197/200 | 57/200 | .82437 | 120/200 | .51050 | .54689 | .85182 |
| High-quality direct reflection | 198/200 | 63/200 | .82780 | 119/200 | .50585 | .55044 | .85066 |
| Support-first reflection | 199/200 | 56/200 | .83304 | 118/200 | .50121 | .55177 | .85068 |
| Real-only second round | 198/200 | 64/200 | .83041 | 133/200 | .56725 | .54221 | .85367 |
| Reflective second round | 198/200 | 63/200 | .82780 | 119/200 | .50585 | .55044 | .85066 |

- The selected half-residual student's final all-request cosine difference against original was −.05725 (95% query-bootstrap interval −.12293 to +.01376), and against continued real-only −.05675 (−.12329 to +.00998). On paired-valid final graphs its L2 was actually higher than original by +.01173 (+.00100 to +.02356). Ungated final cosine differences were +.00116 (−.00193 to +.00424) versus original and −.00185 (−.00437 to +.00060) versus real-only.
- Half residual versus the identical-quality-teacher direct student gave final gated cosine +.00465 (−.04787 to +.06169) and ungated cosine +.00116 (−.00099 to +.00339); thus the validation gain is not an established benefit of residual transfer.
- Support-first teacher verification improves actual support coverage on its training proposals, but this does not transfer to the student. Its first-draw cosine improvement versus original +.00513 (−.00132 to +.01513) is uncertain; final all-request cosine versus real-only is −.06604 (−.13605 to +.00257). Ungated final cosine also decreases against real-only by −.00300 (−.00569 to −.00037).
- The fresh second reflective round accepted 80/509 decoded teacher proposals under the high-quality threshold, and both students completed another 200 optimizer updates. Both real-only and reflective continuations restored their original round-one weights at best step zero. Exact state equality is confirmed in [frozen_weights.json](frozen_weights.json); all repeated held-out graph and metric rows are identical to the first-round versions. Thus a second refresh does not improve the model here, rather than evidence that more rounds necessarily help.

### Overall finding

The feedback loop works as a **teacher**: it discovers improvements to actual generated graphs. Yet none of the controlled student continuations has demonstrated reliable held-out improvement on these two pinned checkpoints. Exact observer corrections in the artificial case reduce teacher error strongly but do not transfer through the frozen node representation/head. In the molecular case, the validation-selected student has worse held-out Boolean acceptance even though ungated fidelity is essentially unchanged. A support-first objective also does not rescue it.

Do not enable reflective fine-tuning by default or claim the teacher's search gains as a generative-model improvement. This motivates better calibration of learned observers on generated graphs, more reliable validation of downstream feasibility, and research into correction transport/decoder-aware learning rather than simply repeating approximate pseudo-labels. Separate tests on [fractional molecular conditions](../../molecular/reflective_interpolation/) and the [larger fitted generator](../../molecular/reflective_latest_molecular/) provide complementary evidence.

### Raw records and compact tables

- [Artificial paired study](artificial.json.gz) and [molecular paired study](molecular.json.gz): all recorded train/validation/test metrics, actual graph records, checkpoint hashes and settings.
- [Quality summary](quality_summary.csv), [teacher metrics](teacher_summary.csv), [training and restoration](training_summary.csv), [query-bootstrap paired differences](paired_heldout.csv).
- [Frozen tensor and repeated-round checks](frozen_weights.json).
- The initial development rows collected before the ungated diagnostic was added have blank ungated values; all molecular held-out rows have this diagnostic.



## Reproduction

From the repository root (install the pinned research environment and use py312):

```bash
RUN_ROOT=.artifacts/runs
REPORT=.artifacts/reflective_reproduction
MODELS="$REPORT/models"
mkdir -p "$REPORT"

python -m nodefield.experiments.shared.reflective_learning artificial \
  --run-root "$RUN_ROOT" --report "$REPORT/artificial.json.gz" --save-dir "$MODELS" \
  --teacher 384 --replay 3072 --validation 32 --teacher-draws 3 \
  --search-budget 12 --steps 200 --batch-size 64 --validation-draws 4 \
  --draws 8 --development-only --device cpu --threads 3
python -m nodefield.experiments.shared.reflective_learning artificial \
  --run-root "$RUN_ROOT" --report "$REPORT/artificial.json.gz" --save-dir "$MODELS" \
  --tune --include-last --verify-grammar --include-alignment --threads 3
python -m nodefield.experiments.shared.reflective_learning artificial \
  --run-root "$RUN_ROOT" --report "$REPORT/artificial.json.gz" --save-dir "$MODELS" \
  --observer-ablation --search-budget 24 --teacher-workers 4 --threads 3
python -m nodefield.experiments.shared.reflective_learning artificial \
  --run-root "$RUN_ROOT" --report "$REPORT/artificial.json.gz" --save-dir "$MODELS" \
  --observer-high --search-budget 96 --teacher-workers 4 --threads 3
python -m nodefield.experiments.shared.reflective_learning artificial \
  --run-root "$RUN_ROOT" --report "$REPORT/artificial.json.gz" --save-dir "$MODELS" \
  --finish --test-seeds 7467 7468 --evaluation-workers 4 --threads 3

python -m nodefield.experiments.shared.reflective_learning molecular \
  --run-root "$RUN_ROOT" --report "$REPORT/molecular.json.gz" --save-dir "$MODELS" \
  --teacher 512 --replay 3072 --validation 32 --teacher-draws 4 \
  --search-budget 12 --steps 200 --batch-size 64 --validation-draws 4 \
  --draws 8 --development-only --device cpu --threads 3
python -m nodefield.experiments.shared.reflective_learning molecular \
  --run-root "$RUN_ROOT" --report "$REPORT/molecular.json.gz" --save-dir "$MODELS" \
  --tune --include-last --include-alignment --threads 3
python -m nodefield.experiments.shared.reflective_learning molecular \
  --run-root "$RUN_ROOT" --report "$REPORT/molecular.json.gz" --save-dir "$MODELS" \
  --second-round --teacher-workers 4 --threads 3
python -m nodefield.experiments.shared.reflective_learning molecular \
  --run-root "$RUN_ROOT" --report "$REPORT/molecular.json.gz" --save-dir "$MODELS" \
  --support-objective --teacher 384 --teacher-workers 4 --threads 3
python -m nodefield.experiments.shared.reflection_residual_transfer \
  --checkpoint "$RUN_ROOT/molecular-memory/20261225T013706-48e207" \
  --source-report "$REPORT/molecular.json.gz" \
  --teacher-cache "$MODELS/molecular/verified_teacher.pkl" \
  --output "$REPORT/residual_validation.json.gz" --save-dir "$MODELS" --threads 3
python -m nodefield.experiments.shared.reflective_learning molecular \
  --run-root "$RUN_ROOT" --report "$REPORT/molecular.json.gz" --save-dir "$MODELS" \
  --merge-validation "$REPORT/residual_validation.json.gz"
python -m nodefield.experiments.shared.reflective_learning molecular \
  --run-root "$RUN_ROOT" --report "$REPORT/molecular.json.gz" --save-dir "$MODELS" \
  --finish --test-seeds 7467 7468 --evaluation-workers 4 --threads 3
```

A different fitted run can be supplied with `--model-path`. Supply `--csv` if the original ZINC file has moved. The development checkpoint and teacher cache are local artifacts; do not load pickle files from untrusted sources. Notebook 07 opens with the saved results even without these local trained weights; an optional toggle reruns the study.
